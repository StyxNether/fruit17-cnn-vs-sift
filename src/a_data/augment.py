"""A-4：两组增强算子 + 增强训练集 → data/augmented/（角色 A）。

策略（docs/00 第 6.2 节，冻结；参数是本文件顶部常量，随增强训练集一起冻结）：
  geo     随机裁剪：短边正方形，边长 = round(s × min(w, h))，s ~ U(CROP_SCALE_RANGE)，
          左上角在合法位置里均匀取，但裁剪框必须包含前景质心（前景 = 灰度低于 FG_GRAY_MAX 的像素；
          果实居中的图这个约束几乎不起作用，只防果实偏离中心时整框落在留白上）
          → 水平翻转（概率 FLIP_PROB）
          → 小角度旋转：θ ~ U(±ROTATE_DEG_MAX) 度，绕图像中心，边界 BORDER_REFLECT_101。
          不做缩放，按裁剪后的像素尺寸落盘。
  appear  亮度 × b → 对比度 × c（以该图灰度均值为中心）→ 饱和度：与灰度图按 s 混合（1 = 原样）
          → 色相整体偏移 h 度（环绕处理）→ 随机擦除一块矩形（随机常数灰度填充，三通道同值）。
          全部 float32 计算，裁到 [0, 255] 后转 uint8。
  both    appear(geo(原图))：先几何、后色彩。

增强对象：只对主划分 split_v1.csv 里 split == train 的原图（每类 40 张，共 200 张），每张生成 k = 1..K。

随机源：每张原图的每个 k、每个阶段各有一个独立的 np.random.default_rng，由
np.random.SeedSequence(entropy=AUG_SEED, spawn_key=(STAGE_ID[阶段], crc32(relpath), k)) 派生。
阶段只有 geo 和 appear 两个，所以 both 的几何抽样与 geo 策略相同、色彩抽样与 appear 策略相同；
同一个 (relpath, k) 在不同策略里取到相同的随机数。可复现性取决于这些常量与各库的实现：
numpy 的 Generator（抽样）、OpenCV（翻转 / 旋转 / 色彩转换）、Pillow（JPEG 编码）；
本机为 numpy 2.5.1 / opencv 5.1.0 / Pillow 12.3.0，换版本后需重新确认逐字节一致。

产出：
  data/augmented/{geo|appear|both}/<类别>/<原图名>_{k}.jpg   JPEG，质量 JPEG_QUALITY
  data/augmented/{策略}_v1.csv                               列 relpath,label,split；只列生成的增强图
      （每份 200 × K = 800 行，全部 split=train）；relpath 相对数据根
      （<项目目录名>/data/augmented/{策略}/<类别>/<文件>），行按 relpath 升序

冻结：目标已存在时拒绝覆盖，除非 --force（含义同 make_splits：已依赖旧增强集的指标都要重跑；
正式改参数应升版本号并在 docs/04 登记）。--force 会重新生成所选策略，并删掉该策略目录下本次
没有生成的旧 .jpg（训练集变了之后留下的），保证目录与清单一一对应。

运行（项目根目录）：python -m src.a_data.augment [--strategy {geo,appear,both,all}] [--force]

为什么在原图分辨率上做增强、并按裁剪后的像素尺寸落盘（不先缩到 224，也不在增强后再缩放）：

- 增强图和原图走的是同一条下游路径。原图只经历过数据集自带的那一次 JPEG 编码；增强图落盘时
  只经历一次 JPEG 编码（质量 JPEG_QUALITY，色度子采样 4:2:2，与绝大多数原图相同）；训练时两者再
  经过同一套 load_image（短边缩放到 224 → 中心裁剪）。如果先把图缩到 224 再增强，或者增强后再缩放
  一次，增强图就比原图多一次重采样，两条路线看到的「原图 / 增强图」在清晰度上不再同质。
- geo 的随机裁剪取的是短边正方形。正方形的短边就是整条边，load_image 的「短边缩放到 224」
  恰好把整张增强图缩成 224×224，随后的中心裁剪一个像素都不切——随机裁剪引入的位置偏移因此
  原样保留到训练输入里。若裁剪成长方形（例如 224 × 更宽），load_image 的中心裁剪会把左右两侧
  切掉，随机偏移就被抹掉了。
"""

import argparse
import io
import math
import sys
import zlib
from collections.abc import Iterable, Sequence
from pathlib import Path, PurePosixPath
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image

from ..interfaces._common import LABELS, Sample, data_root
from . import loader
from .make_splits import TRAIN_PER_CLASS, Row, write_rows

AUG_SEED = 2026                     # 增强种子（docs/00 第 7 节，冻结）
K = 4                               # 每张训练原图生成的增强图张数，k = 1..4（训练集 200 → 1000）
CROP_SCALE_RANGE = (0.80, 1.00)     # 随机裁剪：边长 = round(s × 短边)，s ~ U(该区间)
FG_GRAY_MAX = 235                   # 前景判定：灰度低于该值算前景（白底不算）；裁剪框必须包含前景质心
FLIP_PROB = 0.5                     # 水平翻转概率
ROTATE_DEG_MAX = 10.0               # 旋转角 θ ~ U(-ROTATE_DEG_MAX, +ROTATE_DEG_MAX)，单位度
ROTATE_BORDER = "reflect"           # 旋转的边界处理：镜像填充（白底图上等于白色，其它背景不出白角）
BRIGHTNESS_RANGE = (0.8, 1.2)       # 亮度乘子 b ~ U(该区间)
CONTRAST_RANGE = (0.8, 1.2)         # 对比度乘子 c ~ U(该区间)，以该图灰度均值为中心
SATURATION_RANGE = (0.8, 1.2)       # 饱和度：与灰度图按 s ~ U(该区间) 混合，1 = 原样
HUE_DEG_MAX = 5.0                   # 色相整体偏移 h ~ U(-HUE_DEG_MAX, +HUE_DEG_MAX)，单位度，环绕
ERASE_AREA_RANGE = (0.02, 0.15)     # 随机擦除：矩形面积占全图的比例 a ~ U(该区间)
ERASE_ASPECT_RANGE = (1 / 3, 3)     # 随机擦除：矩形宽高比 r ~ U(该区间)
JPEG_QUALITY = 95                   # 增强图落盘的 JPEG 质量
JPEG_SUBSAMPLING = 1                # JPEG 色度子采样：1 = 4:2:2，与绝大多数原图相同（Pillow 默认是 4:2:0 = 2）
STAGE_ID = {"geo": 1, "appear": 2}  # 随机源派生用的阶段编号

STRATEGIES = ("geo", "appear", "both")                      # 有增强图的策略
_BORDERS = {"reflect": cv2.BORDER_REFLECT_101}              # 名字 → OpenCV 边界标志
ROTATE_BORDER_MODE = _BORDERS[ROTATE_BORDER]


class GeoParams(NamedTuple):
    side: int         # 裁剪边长（像素），落盘尺寸就是 side × side
    x0: int           # 裁剪左上角
    y0: int
    flip: bool        # 是否水平翻转
    angle: float      # 旋转角度（度，逆时针为正）


class AppearParams(NamedTuple):
    brightness: float
    contrast: float
    saturation: float
    hue: float        # 度
    erase_area: float  # 擦除矩形的面积占比（取整前）
    erase_ratio: float  # 擦除矩形的宽高比（取整前）
    erase_x0: int
    erase_y0: int
    erase_w: int
    erase_h: int
    erase_value: int   # 填充灰度 0–255，三通道同值


# ---------------------------------------------------------------- 随机源


def make_rng(stage: str, relpath: str, k: int) -> np.random.Generator:
    """由 (AUG_SEED, 阶段, crc32(relpath), k) 派生该阶段的随机源。"""
    if stage not in STAGE_ID:
        raise ValueError(f"stage 必须是 {tuple(STAGE_ID)} 之一，收到 {stage!r}")
    seq = np.random.SeedSequence(
        entropy=AUG_SEED,
        spawn_key=(STAGE_ID[stage], zlib.crc32(relpath.encode("utf-8")), k),
    )
    return np.random.default_rng(seq)


def augment_one(image: np.ndarray, strategy: str, relpath: str, k: int) -> np.ndarray:
    """按策略生成原图 (relpath) 的第 k 张增强图（纯函数，不读写文件）。"""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy 必须是 {STRATEGIES} 之一，收到 {strategy!r}")
    out = image
    if strategy in ("geo", "both"):
        out = geo(out, make_rng("geo", relpath, k))
    if strategy in ("appear", "both"):
        out = appear(out, make_rng("appear", relpath, k))
    return out


# ---------------------------------------------------------------- geo：随机裁剪 → 水平翻转 → 小角度旋转


def foreground_center(image: np.ndarray) -> tuple[int, int]:
    """前景质心 (cx, cy)：灰度低于 FG_GRAY_MAX 的像素的坐标均值（四舍五入到整数像素）。

    整图都算前景（草地、木桌等背景）或都算背景时，没有可用的质心，退回几何中心——
    此时对裁剪位置的约束等价于不限制。
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    mask = gray < FG_GRAY_MAX
    count = int(mask.sum())
    height, width = gray.shape
    if count == 0 or count == mask.size:
        return (width - 1) // 2, (height - 1) // 2
    ys, xs = np.nonzero(mask)
    return int(round(float(xs.mean()))), int(round(float(ys.mean())))


def _position_range(extent: int, side: int, centroid: int | None) -> tuple[int, int]:
    """裁剪左上角在某个轴上的取值范围，返回给 rng.integers 用的 (lo, hi + 1)。

    不给质心：整个合法范围 [0, extent - side]。给了质心：只取让框内有质心的位置，即
    [max(0, centroid - side + 1), min(extent - side, centroid)]——因为 0 <= centroid < extent 且 side <= extent，
    这个区间不会为空。
    """
    lo, hi = 0, max(0, extent - side)
    if centroid is not None:
        lo, hi = max(lo, centroid - side + 1), min(hi, centroid)
    return lo, hi + 1


def sample_geo(rng: np.random.Generator, height: int, width: int, center: tuple[int, int] | None = None) -> GeoParams:
    """抽 geo 阶段的全部随机数（顺序固定：裁剪比例 → 左上角 → 翻转 → 角度）。

    center = 前景质心 (cx, cy)；给了就要求裁剪框内有它。随机数的调用次数与顺序不随 center 改变，
    所以同一个 (relpath, k) 在 geo 与 both 两个策略里抽到的随机数仍然相同。
    """
    short = min(height, width)
    scale = float(rng.uniform(*CROP_SCALE_RANGE))
    side = min(max(1, int(round(scale * short))), short)
    x0 = int(rng.integers(*_position_range(width, side, center[0] if center else None)))
    y0 = int(rng.integers(*_position_range(height, side, center[1] if center else None)))
    flip = bool(rng.random() < FLIP_PROB)
    angle = float(rng.uniform(-ROTATE_DEG_MAX, ROTATE_DEG_MAX))
    return GeoParams(side=side, x0=x0, y0=y0, flip=flip, angle=angle)


def rotate_about_center(image: np.ndarray, angle_deg: float) -> np.ndarray:
    """绕图像中心（中心像素）旋转 angle_deg 度，输出尺寸不变，越界部分按 ROTATE_BORDER 填充。"""
    h, w = image.shape[:2]
    center = ((w - 1) / 2.0, (h - 1) / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=ROTATE_BORDER_MODE)


def apply_geo(image: np.ndarray, params: GeoParams) -> np.ndarray:
    """按已抽好的参数做几何增强：裁剪 → 翻转 → 旋转。输出是 side × side 的正方形。"""
    _check_image(image)
    h, w = image.shape[:2]
    side, x0, y0 = params.side, params.x0, params.y0
    if not (0 < side <= min(h, w) and 0 <= x0 <= w - side and 0 <= y0 <= h - side):
        raise ValueError(f"裁剪参数越界 {params}，图像 {w}×{h}")
    out = np.ascontiguousarray(image[y0 : y0 + side, x0 : x0 + side])
    if params.flip:
        out = cv2.flip(out, 1)
    return rotate_about_center(out, params.angle)


def geo(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """几何增强（纯函数）：输入 uint8 RGB HWC，输出 uint8 RGB HWC 正方形，边长 = 裁剪边长。

    裁剪框必须包含输入图的前景质心（见 foreground_center）。"""
    h, w = image.shape[:2]
    return apply_geo(image, sample_geo(rng, h, w, foreground_center(image)))


# ---------------------------------------------------------------- appear：色彩抖动 → 随机擦除


def sample_appear(rng: np.random.Generator, height: int, width: int) -> AppearParams:
    """抽 appear 阶段的全部随机数（顺序固定：亮度 → 对比度 → 饱和度 → 色相 → 擦除面积、长宽比、位置、灰度）。"""
    brightness = float(rng.uniform(*BRIGHTNESS_RANGE))
    contrast = float(rng.uniform(*CONTRAST_RANGE))
    saturation = float(rng.uniform(*SATURATION_RANGE))
    hue = float(rng.uniform(-HUE_DEG_MAX, HUE_DEG_MAX))
    erase_area = float(rng.uniform(*ERASE_AREA_RANGE))
    area = erase_area * height * width
    ratio = float(rng.uniform(*ERASE_ASPECT_RANGE))
    erase_w = min(max(1, int(round(math.sqrt(area * ratio)))), width)
    erase_h = min(max(1, int(round(math.sqrt(area / ratio)))), height)
    x0 = int(rng.integers(0, width - erase_w + 1))
    y0 = int(rng.integers(0, height - erase_h + 1))
    value = int(rng.integers(0, 256))
    return AppearParams(
        brightness=brightness,
        contrast=contrast,
        saturation=saturation,
        hue=hue,
        erase_area=erase_area,
        erase_ratio=ratio,
        erase_x0=x0,
        erase_y0=y0,
        erase_w=erase_w,
        erase_h=erase_h,
        erase_value=value,
    )


def _to_gray(x: np.ndarray) -> np.ndarray:
    """RGB float32 → 灰度 float32（BT.601 权重）。"""
    return cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)


def shift_hue(x: np.ndarray, hue_deg: float) -> np.ndarray:
    """色相整体偏移 hue_deg 度，环绕处理。OpenCV 的 float HSV：H ∈ [0, 360)，S ∈ [0, 1]，V 与输入同量程。"""
    hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
    hsv[:, :, 0] = (hsv[:, :, 0] + hue_deg) % 360.0
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def erase(image: np.ndarray, params: AppearParams) -> np.ndarray:
    """把一块矩形填成常数灰度（三通道同值）；矩形超出边界的部分已在抽样时截掉。"""
    out = image.copy()
    x0, y0, w, h = params.erase_x0, params.erase_y0, params.erase_w, params.erase_h
    out[y0 : y0 + h, x0 : x0 + w] = params.erase_value
    return out


def apply_appear(image: np.ndarray, params: AppearParams) -> np.ndarray:
    """按已抽好的参数做外观增强（float32 计算，裁到 [0, 255] 后转 uint8，最后擦除）。"""
    _check_image(image)
    h, w = image.shape[:2]
    fits = (
        params.erase_w >= 1 and params.erase_h >= 1
        and params.erase_x0 + params.erase_w <= w and params.erase_y0 + params.erase_h <= h
    )
    if not fits:
        raise ValueError(f"擦除参数越界，图像 {w}×{h}")
    x = image.astype(np.float32)
    x = x * params.brightness                                          # 1 亮度
    mean = float(_to_gray(x).mean())                                   # 2 对比度：以该图灰度均值为中心
    x = mean + params.contrast * (x - mean)
    gray = _to_gray(x)[:, :, None]                                     # 3 饱和度：与灰度图混合
    x = gray + params.saturation * (x - gray)
    # 对比度 / 饱和度会把暗像素推成负值，而 OpenCV 的 float HSV 对负值没有定义：转 HSV 前先托底到 0。
    # 上界不在这里裁，越界的亮值留到最后统一裁到 255。
    x = np.maximum(x, 0.0)
    x = shift_hue(x, params.hue)                                       # 4 色相
    out = np.clip(np.rint(x), 0, 255).astype(np.uint8)
    return erase(out, params)                                          # 5 随机擦除


def appear(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """外观增强（纯函数）：输入 uint8 RGB HWC，输出同尺寸 uint8 RGB HWC。"""
    h, w = image.shape[:2]
    return apply_appear(image, sample_appear(rng, h, w))


def _check_image(image: np.ndarray) -> None:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"期望 uint8 RGB HWC 图像，收到 dtype={image.dtype} shape={image.shape}")


# ---------------------------------------------------------------- 读写与布局


def read_rgb(path: Path) -> np.ndarray:
    """读一张原图 → uint8 RGB HWC（与 load_image 的读法一致，但不缩放、不裁剪）。"""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def encode_jpeg(image: np.ndarray, quality: int = JPEG_QUALITY) -> bytes:
    """RGB HWC uint8 → JPEG 字节。用 Pillow 编码：按 RGB 写入，不存在 BGR 顺序的歧义。"""
    _check_image(image)
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(image), "RGB").save(
        buf, format="JPEG", quality=quality, subsampling=JPEG_SUBSAMPLING
    )
    return buf.getvalue()


def write_jpeg(path: Path, image: np.ndarray, quality: int = JPEG_QUALITY) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_jpeg(image, quality))


def aug_filename(filename: str, k: int) -> str:
    """原图名 → 增强图名：0.jpg, k=1 → 0_1.jpg。"""
    return f"{PurePosixPath(filename).stem}_{k}.jpg"


def aug_relpath(project_name: str, strategy: str, cls: str, filename: str, k: int) -> str:
    """增强图相对数据根的路径：<项目目录名>/data/augmented/{策略}/<类别>/<文件>（正斜杠）。"""
    return f"{project_name}/{loader.AUG_SUBDIR}/{strategy}/{cls}/{aug_filename(filename, k)}"


def target_exists(aug_dir: Path, strategy: str) -> bool:
    """该策略是否已有产物：清单已存在，或图片目录下已有 .jpg。"""
    manifest = aug_dir / f"{strategy}_{loader.AUG_MANIFEST_VERSION}.csv"
    image_dir = aug_dir / strategy
    return manifest.exists() or (image_dir.is_dir() and any(image_dir.rglob("*.jpg")))


def generate(
    train: Sequence[Sample],
    strategies: Iterable[str] = STRATEGIES,
    image_root: Path | None = None,
    aug_dir: Path | None = None,
    project_name: str | None = None,
    force: bool = False,
    verbose: bool = True,
) -> dict[str, list[Row]]:
    """对 train 的每张原图按每个策略生成 k = 1..K 张增强图并落盘，最后写各策略的清单。

    返回 {策略: 清单行}（已按 relpath 升序）。省略的路径在调用时取默认值
    （数据根、<项目根>/data/augmented、项目目录名）；自测可以全部显式传入临时目录。
    """
    strategies = tuple(strategies)
    bad = [s for s in strategies if s not in STRATEGIES]
    if bad:
        raise ValueError(f"strategy 必须是 {STRATEGIES} 之一，收到 {bad}")
    if len(set(strategies)) != len(strategies):
        raise ValueError(f"strategies 有重复：{strategies}")
    image_root = data_root() if image_root is None else Path(image_root)
    aug_dir = loader.augmented_dir() if aug_dir is None else Path(aug_dir)
    project_name = loader.PROJECT_ROOT.name if project_name is None else project_name

    if not force:
        existing = [s for s in strategies if target_exists(aug_dir, s)]
        if existing:
            names = "、".join(f"data/augmented/{s}" for s in existing)
            raise FileExistsError(
                f"拒绝覆盖：增强集随清单一起冻结，{'、'.join(existing)} 已有产物（{names}）。"
                "确需重新生成请加 --force（已依赖旧增强集的指标都要重跑；正式改参数应升版本号并在 docs/04 登记）"
            )

    manifests: dict[str, list[Row]] = {s: [] for s in strategies}
    written: dict[str, set[Path]] = {s: set() for s in strategies}
    train = sorted(train, key=lambda s: s.relpath)
    for index, sample in enumerate(train, start=1):
        cls = LABELS[sample.label]
        filename = PurePosixPath(sample.relpath).name
        image = read_rgb(loader.resolve_image_path(sample.relpath, image_root))
        for strategy in strategies:
            for k in range(1, K + 1):
                out = augment_one(image, strategy, sample.relpath, k)
                path = aug_dir / strategy / cls / aug_filename(filename, k)
                write_jpeg(path, out)
                written[strategy].add(path)
                manifests[strategy].append(
                    Row(aug_relpath(project_name, strategy, cls, filename, k), sample.label, "train")
                )
        if verbose and (index % 20 == 0 or index == len(train)):
            print(f"[augment] {index}/{len(train)} 张原图")
    for strategy in strategies:
        manifests[strategy].sort(key=lambda row: row.relpath)
        write_rows(aug_dir / f"{strategy}_{loader.AUG_MANIFEST_VERSION}.csv", manifests[strategy])
        if force:
            stale = _remove_stale(aug_dir / strategy, written[strategy])
            if stale and verbose:
                print(f"[augment] {strategy}：清理了 {stale} 张不在本次清单里的旧增强图")
    return manifests


def _remove_stale(image_dir: Path, keep: set[Path]) -> int:
    """--force 专用：删掉策略目录下本次没有生成的 .jpg（比如训练集变了之后留下的旧图），返回删除张数。"""
    stale = 0
    if image_dir.is_dir():
        for path in image_dir.rglob("*.jpg"):
            if path.is_file() and path not in keep:
                path.unlink()
                stale += 1
    return stale


def _check_train(train: Sequence[Sample]) -> list[str]:
    """落盘前的自检：只按主划分每类 TRAIN_PER_CLASS 张训练原图生成。"""
    counts = {label: 0 for label in range(len(LABELS))}
    for sample in train:
        counts[sample.label] = counts.get(sample.label, 0) + 1
    return [
        f"{name} 训练原图 {counts[label]} 张，应为 {TRAIN_PER_CLASS}"
        for label, name in enumerate(LABELS)
        if counts[label] != TRAIN_PER_CLASS
    ]


def main(argv: list[str] | None = None) -> int:
    """读主划分训练集 → 生成增强图与清单。算子都在上面的纯函数里。"""
    parser = argparse.ArgumentParser(
        prog="python -m src.a_data.augment",
        description="生成增强训练集：只对主划分 split_v1.csv 的训练原图生成，每张 K 张",
    )
    parser.add_argument(
        "--strategy", choices=("geo", "appear", "both", "all"), default="all",
        help="生成哪些策略（默认 all = geo、appear、both 三份都生成）",
    )
    parser.add_argument(
        "--force", action="store_true", help="目标已存在时仍覆盖（默认拒绝：增强集随清单一起冻结）"
    )
    args = parser.parse_args(argv)
    strategies = list(STRATEGIES) if args.strategy == "all" else [args.strategy]

    try:
        train = loader.load_split("train")  # 只增强主划分的训练原图；验证集与测试集永远不增强
        problems = _check_train(train)
        if problems:
            raise ValueError("主划分训练集与增强口径不符：\n  " + "\n  ".join(problems))
        manifests = generate(train, strategies, force=args.force)
    except (OSError, ValueError) as exc:
        print(f"[augment] 失败：{exc}", file=sys.stderr)
        return 1

    print(f"[augment] 训练原图 {len(train)} 张，每张 {K} 张增强图")
    for strategy, rows in manifests.items():
        print(f"[augment] 已写出 data/augmented/{strategy}/ 与 {strategy}_v1.csv（{len(rows)} 行，全部 train）")
    if args.force:
        print("[augment] 注意：--force 已覆盖已有的增强集，依赖旧增强集的指标需要重跑")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
