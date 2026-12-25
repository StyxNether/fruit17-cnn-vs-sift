"""A-1 / A-2：数据审计 + 重复与近似重复图检测（角色 A）。

产出：
  data/audit/audit_v1.md        审计报告：逐类张数、尺寸分布、通道、坏图、重复图与去重决定
  data/audit/duplicates_v1.csv  检测到的重复 / 近似重复图对，列 relpath_a,relpath_b,type,score

判定口径（阈值写死在下面的常量里，随报告一起冻结）：
  exact  文件字节的 SHA-256 完全相同
  near   在唯一图（每个 SHA-256 取 relpath 顺序上的第一份）之间判定。候选是全部唯一图对——同类别、
         跨类别都在内，不做哈希预筛；每对测两个方向：正向（A 对 B）、镜像（A 对左右翻转后的 B），
         A 取唯一图序号较小的一张。每张唯一图的 SIFT 特征（遮掉底部水印条）只在原图和翻转图上各算一次
         并缓存。单个方向的判定分三步：
           1. 匹配：Lowe 比值测试
           2. 变换：RANSAC 相似变换（每次估计前重置随机种子），缩放 / 旋转超范围的丢掉
           3. 像素核验：把 B 变换到 A 的坐标系，在两图前景内部的重叠区比较——
              第一档 near_t1：匹配点、相关系数、强度归一化平均绝对差都过线，且重叠区盖住 A 前景的
                            20% 以上（同一张照片的不同裁剪 / 缩放 / 压缩 / 镜像）
              第二档 near_t2：门槛放宽，且重叠区盖住 A 或 B 任一方前景的 80% 以上（修图衍生版本）
  score  exact 记 0；near 记对齐后强度归一化的平均绝对差（0-255，越小越像）
  去重   按连通分量分组，每组保留「文件名最小」的一张（文件名字典序；同名时按 relpath 升序），
         其余从划分清单剔除；原始文件不删除

为什么不用感知哈希直接判：本数据集里有大量构图相近的图片（白底、水果居中的棚拍图，以及用同一批
抠图素材拼出的合成图），dHash / pHash 既会把「构图相同、水果不同」的图判成很近的近似对（误判），
也会漏掉「同一张照片的不同裁剪 / 镜像 / 修图版本」（漏判）。两个方向的数字见报告 5.2 节；
dHash / pHash 只作为证据，不参与候选筛选。

人工复核留痕：规则定不了的边界图对由 A 逐对看图定夺，结论写在 MANUAL_REVIEW 里，随报告 5.5 节输出。

运行（项目根目录）：python -m src.a_data.audit
"""

import csv
import hashlib
import io
import os
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image

from ..interfaces._common import LABELS, PROJECT_ROOT, data_root

RAW_SUBDIR = "fruits"     # 原始数据目录（相对数据根）：<数据根>/fruits/<类别>/<文件>.jpg
HASH_SIZE = 8           # dHash / pHash 都是 8x8 = 64 位；只用于报告 5.2 节的证据，不做候选筛选
PHASH_SIZE = 32         # pHash 的 DCT 输入尺寸
HASH_REF_DIST = 10      # 5.2 节的证据阈值：统计近似重复图对里哈希距离超过它的对数（旧脚本的候选阈值）
RATIO = 0.75            # Lowe 比值测试
MIN_GOOD_T1 = 8         # 第一档的最少匹配点
MIN_GOOD_T2 = 6         # 第二档的最少匹配点与最少内点
RANSAC_THRESH = 5.0     # RANSAC 重投影阈值（像素）
RANSAC_SEED = 2026      # 每次估计变换前 cv2.setRNGSeed(RANSAC_SEED)，保证可重复
STABILITY_SEEDS = (1, 2, 3)  # 5.5 节：换这三个随机种子重估，统计结论变化的图对数
SCALE_RANGE = (0.3, 3.3)  # 相似变换的缩放范围
MAX_ROTATION_DEG = 30.0   # 相似变换的旋转上限
WATERMARK_BOTTOM = 0.90   # 底部水印条：图像高度的这个比例以下不参与匹配与比较
FG_GRAY_MAX = 235         # 灰度低于该值算前景（白底不算）
FG_ERODE_RATIO = 0.03     # 前景掩膜腐蚀比例（去掉轮廓带，只留纹理）
OVERLAP_MIN = 0.20        # 第一档：重叠区占 A 前景的最小比例
CONTAIN_MIN = 0.80        # 第二档：包含度（重叠区占 A 或 B 前景的最小比例）
CORR_MIN_T1 = 0.90        # 第一档：重叠区相关系数下限
NMAD_MAX_T1 = 10.0        # 第一档：强度归一化后的平均绝对差上限
CORR_MIN_T2 = 0.80        # 第二档：相关系数下限
NMAD_MAX_T2 = 15.0        # 第二档：平均绝对差上限
LOW_KEYPOINTS = 20        # 关键点少于这个数的唯一图在报告里单列（SIFT 证据薄弱）
BASELINE_PAIRS = 300      # 对照组：随机图对数量
BASELINE_SEED = 2026      # 对照组抽样种子（np.random.default_rng）
TRAIN_PER_CLASS = 40      # 主划分口径（docs/00 第 10 节第 7 项），仅用于报告里估算测试集规模
VAL_PER_CLASS = 30
# docs/03 交接单的起点数据，仅用于对照
EXPECTED_COUNTS = {"apple": 288, "banana": 275, "grape": 216, "orange": 276, "pear": 251}
# 5.5 节的人工复核留痕（2026-12-26，A 逐对看图）：自动规则定不了的边界图对的结论。只随报告输出，不参与判定。
MANUAL_REVIEW = (
    "第二档的 6 个图对逐对看过，都是同一张照片的重排版 / 镜像重修版 / 内嵌同一张照片的信息图。",
    "擦边未过的 3 个图对看过，是同一批抠图素材拼成的不同构图，不是同一张图，保留："
    "orange/101 ↔ orange/105、orange/105 ↔ orange/240、orange/192 ↔ orange/240。",
    "关键点少于 20 的 11 张唯一图逐张看过，互不重复；apple/16 与 pear/145 是同一套模板下的不同水果，分属两个类别。",
)
MATCH_WORKERS = min(8, os.cpu_count() or 1)  # 匹配阶段的线程数（knnMatch 释放 GIL；只影响速度，不影响结果）
MATCH_CHUNK = 256       # 匹配阶段每个任务处理的图对数（只影响速度，不影响结果）

VERDICTS = ("near_t1", "near_t2", "rejected", "few_matches", "no_transform", "bad_transform", "small_overlap")
TIERS = {"near_t1": "第一档", "near_t2": "第二档"}

_SIFT = cv2.SIFT_create()
_TLS = threading.local()  # BFMatcher 按线程各建一个：匹配器对象带内部状态，不在多个线程间共用


@dataclass(slots=True)
class Features:
    """一张唯一图的缓存：灰度图、SIFT 特征（原图与左右翻转图各一份）、前景内部掩膜。"""

    gray: np.ndarray  # 原图灰度
    gray_flip: np.ndarray  # 左右翻转后的灰度
    keypoints: tuple  # 原图关键点
    descriptors: np.ndarray | None  # 原图描述子（没有关键点时为 None）
    keypoints_flip: tuple  # 翻转图关键点
    descriptors_flip: np.ndarray | None  # 翻转图描述子
    front: np.ndarray  # 前景内部掩膜（已去掉水印行），本图坐标系
    area: int  # 前景内部面积（像素数），本图坐标系

    @property
    def n_keypoints(self) -> int:
        return 0 if self.descriptors is None else len(self.descriptors)


class Judgement(NamedTuple):
    """一个图对、一个方向的判定结果。"""

    verdict: str
    good: int = 0  # 比值测试后的匹配点
    inliers: int = 0  # RANSAC 内点
    scale: float = 0.0  # 相似变换的缩放
    angle: float = 0.0  # 相似变换的旋转（度，绝对值）
    corr: float = 0.0  # 重叠区相关系数
    nmad: float = 0.0  # 强度归一化后的平均绝对差
    overlap_a: float = 0.0  # 重叠区 / A 前景
    overlap_b: float = 0.0  # 重叠区 / B 前景（已换算到 B 坐标系）
    matrix: np.ndarray | None = None  # 相似变换矩阵（A 坐标 → B 坐标），未估计时为 None


class NearPair(NamedTuple):
    """一条通过记录：唯一图对 (a, b) 在某个方向上判为 near。a、b 是唯一图序号。"""

    a: int
    b: int
    verdict: str  # near_t1 / near_t2
    flip: bool  # True = 镜像方向（A 对翻转后的 B）
    good: int
    inliers: int
    scale: float
    angle: float
    corr: float
    nmad: float
    overlap_a: float
    overlap_b: float

    @property
    def score(self) -> float:
        """duplicates_v1.csv 的 score：对齐后的强度归一化平均绝对差。"""
        return round(float(self.nmad), 2)


class Detection(NamedTuple):
    """全量图对的检测结果。"""

    verdicts: Counter  # (结论, 是否镜像) -> 方向数
    near: list[NearPair]  # 通过的 (图对, 方向)，按唯一图序号排序
    pixel_checked: list  # 进入像素核验的 (a, b, 镜像, 匹配点, 结论)，供 5.5 节复核
    baseline: list  # 对照组：每对图对的 (正向结论, 镜像结论)


class Stability(NamedTuple):
    """5.5 节的稳定性复核结果。"""

    checked: int  # 复核的 (图对, 方向) 数
    changed: list  # 结论有变化的 (a, b, 镜像, 主结论, 各复核种子的结论)
    same_matrix: int  # 复核种子下变换矩阵与主种子逐元素相同的 (图对, 方向) 数


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pack_bits(bits: np.ndarray) -> int:
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bit)
    return value


def _dhash(gray: np.ndarray) -> int:
    """差值哈希：缩到 9x8，比较相邻列，得到 64 位。"""
    small = cv2.resize(gray, (HASH_SIZE + 1, HASH_SIZE), interpolation=cv2.INTER_AREA)
    return _pack_bits(small[:, :-1] > small[:, 1:])


def _phash(gray: np.ndarray) -> int:
    """感知哈希：缩到 32x32 做 DCT，取左上 8x8 低频，按中位数二值化，得到 64 位。"""
    small = cv2.resize(gray, (PHASH_SIZE, PHASH_SIZE), interpolation=cv2.INTER_AREA)
    coeff = cv2.dct(small.astype(np.float32))[:HASH_SIZE, :HASH_SIZE]
    median = float(np.median(coeff.flatten()[1:]))
    return _pack_bits(coeff > median)


def _hash_distance_matrix(records: list[dict], reps: list[int]) -> np.ndarray:
    """唯一图两两之间的感知哈希距离（dHash 与 pHash 距离取小），n x n。"""
    d = np.array([records[idx]["dhash"] for idx in reps], dtype=np.uint64)
    p = np.array([records[idx]["phash"] for idx in reps], dtype=np.uint64)
    return np.minimum(np.bitwise_count(d[:, None] ^ d[None, :]), np.bitwise_count(p[:, None] ^ p[None, :]))


def _scrub(text: str, root: Path) -> str:
    """把异常信息里的数据根绝对路径换成占位符，避免本机路径进报告。"""
    for needle in {str(root), root.as_posix()}:
        if needle:
            text = text.replace(needle, "<数据根>")
    return text


def scan_raw(root: Path) -> tuple[list[dict], list[dict], list[str]]:
    """扫描原始数据。返回 (可用图记录, 坏图记录, 非 .jpg 文件名)。记录按 relpath 升序。"""
    good: list[dict] = []
    bad: list[dict] = []
    others: list[str] = []
    for label, name in enumerate(LABELS):
        cls_dir = root / RAW_SUBDIR / name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"找不到类别目录：{cls_dir}")
        for path in sorted(cls_dir.iterdir()):
            if not path.is_file():
                continue
            rel = f"{RAW_SUBDIR}/{name}/{path.name}"
            if path.suffix.lower() != ".jpg":
                others.append(rel)
                continue
            try:
                with Image.open(path) as im:
                    im.load()
                    mode = im.mode
                    width, height = im.size
                    gray = np.asarray(im.convert("L"), dtype=np.uint8)
            except Exception as exc:  # noqa: BLE001 - 坏图只记录原因，不中断审计
                bad.append({"relpath": rel, "label": label, "reason": _scrub(f"{type(exc).__name__}: {exc}", root)})
                continue
            good.append(
                {
                    "relpath": rel,
                    "label": label,
                    "class": name,
                    "mode": mode,
                    "width": width,
                    "height": height,
                    "size": path.stat().st_size,
                    "sha256": _sha256(path),
                    "dhash": _dhash(gray),
                    "phash": _phash(gray),
                }
            )
    good.sort(key=lambda rec: rec["relpath"])
    return good, bad, others


def unique_representatives(records: list[dict]) -> list[int]:
    """每个 SHA-256 取 relpath 顺序上的第一份，返回这些代表记录的下标（记录下标升序）。"""
    reps: list[int] = []
    seen: set[str] = set()
    for idx, rec in enumerate(records):
        if rec["sha256"] not in seen:
            seen.add(rec["sha256"])
            reps.append(idx)
    return reps


def _load_gray(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def _interior(gray: np.ndarray) -> np.ndarray:
    """前景内部掩膜：非白底区域再腐蚀掉轮廓带，只留纹理。"""
    fg = (gray < FG_GRAY_MAX).astype(np.uint8) * 255
    k = max(5, int(round(min(gray.shape) * FG_ERODE_RATIO)) | 1)
    return cv2.erode(fg, np.ones((k, k), np.uint8)) > 0


def _sift(gray: np.ndarray) -> tuple[tuple, np.ndarray | None]:
    """遮掉底部水印条后提 SIFT。"""
    h, _ = gray.shape
    mask = np.full(gray.shape, 255, np.uint8)
    mask[int(h * WATERMARK_BOTTOM) :, :] = 0
    return _SIFT.detectAndCompute(gray, mask)


def build_features(grays: list[np.ndarray]) -> list[Features]:
    """每张唯一图的灰度图 → 特征缓存：原图与左右翻转图各提一次 SIFT，另算前景内部掩膜。"""
    feats: list[Features] = []
    for gray in grays:
        keypoints, descriptors = _sift(gray)
        gray_flip = np.ascontiguousarray(gray[:, ::-1])
        keypoints_flip, descriptors_flip = _sift(gray_flip)
        front = _interior(gray)
        front[int(gray.shape[0] * WATERMARK_BOTTOM) :, :] = False
        feats.append(Features(gray, gray_flip, keypoints, descriptors, keypoints_flip, descriptors_flip, front, int(front.sum())))
    return feats


def _matcher() -> cv2.BFMatcher:
    """当前线程的 BFMatcher。"""
    matcher = getattr(_TLS, "matcher", None)
    if matcher is None:
        matcher = _TLS.matcher = cv2.BFMatcher(cv2.NORM_L2)
    return matcher


def _ratio_matches(des_a: np.ndarray | None, des_b: np.ndarray | None) -> list[tuple[int, int]]:
    """BFMatcher（L2）+ Lowe 比值测试，返回 (A 侧描述子序号, B 侧描述子序号) 列表。"""
    if des_a is None or des_b is None or len(des_a) < 2 or len(des_b) < 2:
        return []
    pairs = [(m.queryIdx, m.trainIdx) for m, n in _matcher().knnMatch(des_a, des_b, k=2) if m.distance < RATIO * n.distance]
    return pairs


def _transform_params(matrix: np.ndarray) -> tuple[float, float]:
    """相似变换的 (缩放, 旋转角度绝对值/度)。"""
    scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
    angle = abs(float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))))
    return scale, angle


def _transform_ok(scale: float, angle: float) -> bool:
    return SCALE_RANGE[0] <= scale <= SCALE_RANGE[1] and angle <= MAX_ROTATION_DEG


def _aligned_stats(
    gray_a: np.ndarray, gray_b: np.ndarray, matrix: np.ndarray, front_a: np.ndarray, area_a: int, area_b: int
) -> tuple[float, float, float, float] | None:
    """把 B 变换到 A 的坐标系，在两图前景内部的重叠区算 (相关系数, 强度归一化平均绝对差, overlap_a, overlap_b)。

    overlap_a = 重叠区 / A 的前景面积（都在 A 坐标系里数）。
    overlap_b = 重叠区 / B 的前景面积：矩阵把 A 坐标映射到 B 坐标、长度缩放 s = hypot(m00, m10)，
    A 坐标系里面积为 R 的区域在 B 坐标系里是 R·s²，所以 overlap_b = R·s² / B 前景面积（面积都在各自坐标系里数）。
    核验区域为空或没有起伏时返回 None（调用方记 small_overlap）。
    """
    h_a, w_a = gray_a.shape
    h_b, w_b = gray_b.shape
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    warped = cv2.warpAffine(gray_b, matrix, (w_a, h_a), flags=flags, borderValue=0)
    valid = cv2.warpAffine(np.full((h_b, w_b), 255, np.uint8), matrix, (w_a, h_a), flags=flags, borderValue=0) > 0
    mark = np.zeros((h_b, w_b), np.uint8)
    mark[int(h_b * WATERMARK_BOTTOM) :, :] = 255
    watermark = cv2.warpAffine(mark, matrix, (w_a, h_a), flags=flags, borderValue=0) > 0
    region = valid & front_a & _interior(warped) & ~watermark
    count = int(region.sum())
    if count == 0:
        return None
    x = gray_a[region].astype(np.float32)
    y = warped[region].astype(np.float32)
    sx, sy = float(x.std()), float(y.std())
    if sx < 1e-6 or sy < 1e-6:
        return None
    corr = float(((x - x.mean()) * (y - y.mean())).mean() / (sx * sy))
    y_norm = (y - y.mean()) / sy * sx + x.mean()
    scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
    return corr, float(np.abs(x - y_norm).mean()), count / max(1, area_a), count * scale * scale / max(1, area_b)


def judge_direction(
    feats: list[Features], i: int, j: int, flip: bool, matches: list[tuple[int, int]], seed: int = RANSAC_SEED
) -> Judgement:
    """唯一图 i 对 j 在一个方向上的判定（匹配已完成）。结论见 VERDICTS。

    只能在主线程调用：cv2.setRNGSeed 是线程相关的全局状态，RANSAC 与像素核验必须串行。
    """
    fa, fb = feats[i], feats[j]
    result = Judgement("few_matches", good=len(matches))
    if len(matches) < MIN_GOOD_T2:
        return result
    keypoints_b = fb.keypoints_flip if flip else fb.keypoints
    pts_a = np.float32([fa.keypoints[q].pt for q, _ in matches])
    pts_b = np.float32([keypoints_b[t].pt for _, t in matches])
    cv2.setRNGSeed(seed)
    matrix, inliers = cv2.estimateAffinePartial2D(pts_a, pts_b, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_THRESH)
    if matrix is None or inliers is None:
        return result._replace(verdict="no_transform")
    scale, angle = _transform_params(matrix)
    result = result._replace(inliers=int(inliers.sum()), scale=scale, angle=angle, matrix=matrix)
    if not _transform_ok(scale, angle):
        return result._replace(verdict="bad_transform")
    stats = _aligned_stats(fa.gray, fb.gray_flip if flip else fb.gray, matrix, fa.front, fa.area, fb.area)
    if stats is None:
        return result._replace(verdict="small_overlap")
    corr, nmad, overlap_a, overlap_b = stats
    result = result._replace(corr=corr, nmad=nmad, overlap_a=overlap_a, overlap_b=overlap_b)
    if result.good >= MIN_GOOD_T1 and corr >= CORR_MIN_T1 and nmad <= NMAD_MAX_T1 and overlap_a >= OVERLAP_MIN:
        return result._replace(verdict="near_t1")
    if (
        result.inliers >= MIN_GOOD_T2
        and corr >= CORR_MIN_T2
        and nmad <= NMAD_MAX_T2
        and max(overlap_a, overlap_b) >= CONTAIN_MIN
    ):
        return result._replace(verdict="near_t2")
    if overlap_a < OVERLAP_MIN:
        return result._replace(verdict="small_overlap")
    return result._replace(verdict="rejected")


def _to_near(i: int, j: int, flip: bool, result: Judgement) -> NearPair:
    """把一条通过的方向结论记成 NearPair。"""
    return NearPair(
        i, j, result.verdict, flip, result.good, result.inliers, result.scale, result.angle,
        result.corr, result.nmad, result.overlap_a, result.overlap_b,
    )


def detect_near_pairs(feats: list[Features]) -> Detection:
    """全部唯一图对（C(n, 2)）× 两个方向逐一判定，另跑对照组。

    匹配（knnMatch）放进线程池——它释放 GIL；判定（RANSAC + 像素核验）留在主线程按图对顺序串行。
    结果按图对顺序产生，与线程调度无关。
    """
    n = len(feats)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    chunks = [pairs[k : k + MATCH_CHUNK] for k in range(0, len(pairs), MATCH_CHUNK)]

    def match(chunk: list[tuple[int, int]]) -> list[tuple[int, int, list, list]]:
        return [
            (
                i,
                j,
                _ratio_matches(feats[i].descriptors, feats[j].descriptors),
                _ratio_matches(feats[i].descriptors, feats[j].descriptors_flip),
            )
            for i, j in chunk
        ]

    verdicts: Counter = Counter()
    near: list[NearPair] = []
    pixel_checked: list[tuple[int, int, bool, list[tuple[int, int]], Judgement]] = []
    with ThreadPoolExecutor(max_workers=MATCH_WORKERS) as pool:
        for chunk_result in pool.map(match, chunks):
            for i, j, forward, mirror in chunk_result:
                for flip, matches in ((False, forward), (True, mirror)):
                    result = judge_direction(feats, i, j, flip, matches)
                    verdicts[(result.verdict, flip)] += 1
                    if result.verdict not in ("few_matches", "no_transform", "bad_transform"):
                        pixel_checked.append((i, j, flip, matches, result))
                    if result.verdict in TIERS:
                        near.append(_to_near(i, j, flip, result))
    return Detection(verdicts, near, pixel_checked, run_baseline(feats))


def run_baseline(feats: list[Features]) -> list[tuple[Judgement, Judgement]]:
    """对照组：随机取 BASELINE_PAIRS 对唯一图对，走同一套判定（正向、镜像各一次）。"""
    rng = np.random.default_rng(BASELINE_SEED)
    baseline: list[tuple[Judgement, Judgement]] = []
    for _ in range(BASELINE_PAIRS):
        i, j = sorted(int(v) for v in rng.choice(len(feats), size=2, replace=False))
        forward = judge_direction(feats, i, j, False, _ratio_matches(feats[i].descriptors, feats[j].descriptors))
        mirror = judge_direction(feats, i, j, True, _ratio_matches(feats[i].descriptors, feats[j].descriptors_flip))
        baseline.append((forward, mirror))
    return baseline


def stability_check(feats: list[Features], pixel_checked: list) -> Stability:
    """5.5 节：对进入像素核验的每个图对、每个方向，保持匹配点不变，换 STABILITY_SEEDS 重估变换并重走判定。"""
    changed: list[tuple[int, int, bool, str, tuple[str, ...]]] = []
    same_matrix = 0
    for i, j, flip, matches, main in pixel_checked:
        alts = [judge_direction(feats, i, j, flip, matches, seed) for seed in STABILITY_SEEDS]
        if all(alt.matrix is not None and main.matrix is not None and np.array_equal(alt.matrix, main.matrix) for alt in alts):
            same_matrix += 1
        if any(alt.verdict != main.verdict for alt in alts):
            changed.append((i, j, flip, main.verdict, tuple(alt.verdict for alt in alts)))
    return Stability(len(pixel_checked), changed, same_matrix)


def best_near(near: list[NearPair]) -> dict[tuple[int, int], NearPair]:
    """每个唯一图对只留一条通过记录：第一档优先于第二档，同档取 score 较小者。"""
    best: dict[tuple[int, int], NearPair] = {}
    for item in near:
        rank = (item.verdict != "near_t1", item.score)
        key = (item.a, item.b)
        if key not in best or rank < (best[key].verdict != "near_t1", best[key].score):
            best[key] = item
    return best


def expand_pairs(records: list[dict], reps: list[int], near: dict[tuple[int, int], NearPair]) -> list[tuple[int, int, str, float]]:
    """把唯一图层面的近似对展开成文件层面的图对，并加上字节级重复图对。按 (relpath_a, relpath_b) 升序。"""
    copies: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        copies[rec["sha256"]].append(idx)
    pairs: list[tuple[int, int, str, float]] = []
    for members in copies.values():
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                pairs.append((members[x], members[y], "exact", 0.0))
    for (a, b), item in near.items():
        for i in copies[records[reps[a]]["sha256"]]:
            for j in copies[records[reps[b]]["sha256"]]:
                lo, hi = (i, j) if i < j else (j, i)
                pairs.append((lo, hi, "near", item.score))
    return sorted(set(pairs), key=lambda p: (records[p[0]]["relpath"], records[p[1]]["relpath"]))


def group_pairs(n: int, pairs: list[tuple[int, int, str, float]]) -> list[list[int]]:
    """并查集求连通分量，只返回成员数 >= 2 的组。"""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _, _ in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    groups: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        groups[find(idx)].append(idx)
    return sorted((sorted(g) for g in groups.values() if len(g) > 1), key=lambda g: g[0])


def pick_keep(records: list[dict], group: list[int]) -> int:
    """组内保留「文件名最小」的一张：文件名字典序，同名按 relpath 升序。"""
    return min(group, key=lambda idx: (Path(records[idx]["relpath"]).name, records[idx]["relpath"]))


def _assert_no_abs_paths(text: str) -> None:
    """产物里不允许出现本机绝对路径。"""
    for folder in (data_root(), PROJECT_ROOT):
        for needle in {str(folder.resolve()), folder.resolve().as_posix()}:
            if needle in text:
                raise RuntimeError(f"产物里出现了本机路径：{needle}")


def write_duplicates_csv(path: Path, records: list[dict], pairs: list[tuple[int, int, str, float]]) -> None:
    """写重复图清单：UTF-8、LF 换行；exact 的 score 记 0，near 记该唯一图对的 nmad（两位小数）。"""
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["relpath_a", "relpath_b", "type", "score"])
    for i, j, kind, score in pairs:
        writer.writerow([records[i]["relpath"], records[j]["relpath"], kind, f"{score:g}"])
    _assert_no_abs_paths(buf.getvalue())
    path.write_bytes(buf.getvalue().encode("utf-8"))


def _evidence(records: list[dict], reps: list[int], item: NearPair) -> str:
    """5.4 节里一条近似图对的证据。"""
    a, b = records[reps[item.a]]["relpath"], records[reps[item.b]]["relpath"]
    return (
        f"`{a}` ↔ `{b}`：{TIERS[item.verdict]}，{'镜像' if item.flip else '正向'}，"
        f"corr {item.corr:.3f}、nmad {item.nmad:.2f}、重叠 a/b {item.overlap_a:.3f}/{item.overlap_b:.3f}、"
        f"内点/匹配点 {item.inliers}/{item.good}"
    )


def _fmt_counter(counter: Counter) -> str:
    return "、".join(f"`{k}` {v}" for k, v in sorted(counter.items(), key=lambda kv: VERDICTS.index(kv[0]))) or "无"


def write_report(
    path: Path,
    records: list[dict],
    reps: list[int],
    bad: list[dict],
    others: list[str],
    feats: list[Features],
    det: Detection,
    stable: Stability,
    near: dict[tuple[int, int], NearPair],
    pairs: list[tuple[int, int, str, float]],
    groups: list[list[int]],
) -> None:
    n = len(records)
    n_unique = len(reps)
    by_class: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_class[rec["class"]].append(rec)
    unique_by_class = {name: len({rec["sha256"] for rec in by_class[name]}) for name in LABELS}
    excluded: dict[str, str] = {}  # 被剔除的 relpath -> 所在组保留的 relpath
    for group in groups:
        keep = pick_keep(records, group)
        for idx in group:
            if idx != keep:
                excluded[records[idx]["relpath"]] = records[keep]["relpath"]
    usable = {
        name: len(by_class[name]) - sum(1 for r in by_class[name] if r["relpath"] in excluded) for name in LABELS
    }
    cross_class_groups = [g for g in groups if len({records[i]["label"] for i in g}) > 1]
    non_rgb = [r for r in records if r["mode"] != "RGB"]
    n_exact = sum(1 for p in pairs if p[2] == "exact")
    n_near_files = sum(1 for p in pairs if p[2] == "near")
    kept_total = n - len(excluded)
    tier = Counter((item.verdict, item.flip) for item in near.values())
    test_est = {name: usable[name] - TRAIN_PER_CLASS - VAL_PER_CLASS for name in LABELS}
    n_classes = len(LABELS)
    handoff_test = sum(EXPECTED_COUNTS.values()) - n_classes * (TRAIN_PER_CLASS + VAL_PER_CLASS)

    # 候选与结论统计
    n_pairs = n_unique * (n_unique - 1) // 2
    same_pairs = sum(c * (c - 1) // 2 for c in unique_by_class.values())
    n_forward = sum(v for (_, flip), v in det.verdicts.items() if not flip)
    n_mirror = sum(v for (_, flip), v in det.verdicts.items() if flip)
    label_of = [records[idx]["label"] for idx in reps]
    cross_near = [item for item in det.near if label_of[item.a] != label_of[item.b]]
    base_pass = sum(1 for fwd, mir in det.baseline if fwd.verdict in TIERS or mir.verdict in TIERS)
    base_forward = Counter(fwd.verdict for fwd, _ in det.baseline)
    base_mirror = Counter(mir.verdict for _, mir in det.baseline)
    low_kp = [(records[idx]["relpath"], feats[k].n_keypoints) for k, idx in enumerate(reps) if feats[k].n_keypoints < LOW_KEYPOINTS]

    # 感知哈希证据
    dist = _hash_distance_matrix(records, reps)
    upper = np.triu_indices(n_unique, k=1)
    is_near = np.zeros((n_unique, n_unique), dtype=bool)
    for a, b in near:
        is_near[a, b] = is_near[b, a] = True
    all_d = dist[upper]
    other_d = all_d[~is_near[upper]]
    near_d = sorted(int(dist[a, b]) for a, b in near)
    n_close = int((all_d <= HASH_REF_DIST).sum())
    n_close_near = sum(1 for d in near_d if d <= HASH_REF_DIST)
    n_far = len(near_d) - n_close_near
    min_hash = int(other_d.min()) if other_d.size else 0

    # 像素核验的内点构成（内点不足的方向也走核验，但第二档要求内点 >= MIN_GOOD_T2）
    n_checked = len(det.pixel_checked)
    n_low_inlier = sum(1 for *_, result in det.pixel_checked if result.inliers < MIN_GOOD_T2)
    n_pass_low_inlier = sum(
        1 for *_, result in det.pixel_checked if result.inliers < MIN_GOOD_T2 and result.verdict in TIERS
    )

    lines: list[str] = []
    add = lines.append
    add("# 数据审计报告（v1）")
    add("")
    add("> 生成：`src/a_data/audit.py`（可重复运行，结果一致）。原始数据只读；本报告不含本机绝对路径。")
    add("> 判定阈值与排序约定固化在 `src/a_data/audit.py` 顶部常量里，随本报告一起冻结。")
    add("")
    add("## 1. 结论")
    add("")
    add(
        f"- 原始文件 **{n}** 个（`{RAW_SUBDIR}/<类别>/*.jpg`）；坏图 **{len(bad)}** 张；非 RGB **{len(non_rgb)}** 张；"
        f"非 .jpg 文件 **{len(others)}** 个。"
    )
    add(
        f"- 字节级唯一图片 **{n_unique}** 张（" + "、".join(f"{name} {unique_by_class[name]}" for name in LABELS)
        + f"）；`exact` 文件对 **{n_exact}** 对。"
    )
    add(
        f"- `near` 唯一图对 **{len(near)}** 对——第一档正向 **{tier[('near_t1', False)]}**、第一档镜像 **{tier[('near_t1', True)]}**、"
        f"第二档正向 **{tier[('near_t2', False)]}**、第二档镜像 **{tier[('near_t2', True)]}**（四个数按「图对 × 方向」计）；"
        f"文件层面 **{n_near_files}** 对。"
    )
    add(
        f"- 合计 **{len(groups)}** 组，剔除 **{len(excluded)}** 张；划分可用图片 **{kept_total}** 张"
        f"（各类 {min(usable.values())}–{max(usable.values())} 张，见第 2 节）。"
    )
    add(
        f"- 按主划分口径（每类训练 {TRAIN_PER_CLASS}、验证 {VAL_PER_CLASS}、其余测试）：训练 {n_classes * TRAIN_PER_CLASS} / "
        f"验证 {n_classes * VAL_PER_CLASS} / 测试 **{sum(test_est.values())}**"
        f"（{'、'.join(f'{name} {test_est[name]}' for name in LABELS)}）；实际以 `data/splits/split_v1.csv` 为准。"
        f"交接单按 {n} 个文件估算的「测试 {handoff_test}」不成立。"
    )
    if cross_class_groups:
        add(f"- 其中 **{len(cross_class_groups)}** 组跨类别（同一张照片出现在两个类别目录下），见 5.4 节。")
    add("- 剔除只作用于划分清单，**原始文件未删除**。")
    add("")
    add("## 2. 逐类张数")
    add("")
    add("| 类别 | 标签 | 文件数 | 字节级唯一 | 剔除 | 划分可用 | 与交接单起点数据 |")
    add("|---|---|---|---|---|---|---|")
    for label, name in enumerate(LABELS):
        total = len(by_class[name])
        expected = EXPECTED_COUNTS[name]
        same = "一致" if total == expected else f"不一致（交接单 {expected}）"
        add(f"| {name} | {label} | {total} | {unique_by_class[name]} | {total - usable[name]} | {usable[name]} | {same} |")
    add(f"| **合计** | — | **{n}** | **{n_unique}** | **{len(excluded)}** | **{kept_total}** | — |")
    add("")
    add("## 3. 尺寸分布")
    add("")
    add("| 类别 | 文件数 | 宽 min / max / 均值 | 高 min / max / 均值 | 短边 < 224（预处理会放大） | 平均文件大小 |")
    add("|---|---|---|---|---|---|")
    for name in LABELS:
        recs = by_class[name]
        ws = [r["width"] for r in recs]
        hs = [r["height"] for r in recs]
        small = sum(1 for r in recs if min(r["width"], r["height"]) < 224)
        size_kb = sum(r["size"] for r in recs) / len(recs) / 1024
        add(
            f"| {name} | {len(recs)} | {min(ws)} / {max(ws)} / {sum(ws) / len(ws):.1f} "
            f"| {min(hs)} / {max(hs)} / {sum(hs) / len(hs):.1f} | {small} | {size_kb:.1f} KB |"
        )
    ws = [r["width"] for r in records]
    hs = [r["height"] for r in records]
    add(
        f"| **全部** | **{n}** | {min(ws)} / {max(ws)} / {sum(ws) / len(ws):.1f} "
        f"| {min(hs)} / {max(hs)} / {sum(hs) / len(hs):.1f} "
        f"| {sum(1 for r in records if min(r['width'], r['height']) < 224)} "
        f"| {sum(r['size'] for r in records) / n / 1024:.1f} KB |"
    )
    add("")
    add("## 4. 通道与坏图")
    add("")
    if non_rgb:
        add(f"- 非 RGB 图片 {len(non_rgb)} 张：" + "、".join(f"`{r['relpath']}`（{r['mode']}）" for r in non_rgb[:20]))
    else:
        add("- 全部图片 `mode=RGB`。")
    if bad:
        add(f"- 坏图 {len(bad)} 张（解码失败）：")
        for rec in bad:
            add(f"  - `{rec['relpath']}`：{rec['reason']}")
    else:
        add("- 坏图 0 张（全部图片完整解码）。")
    if others:
        add(f"- 非 .jpg 文件 {len(others)} 个：" + "、".join(f"`{o}`" for o in others[:20]))
    else:
        add("- 类别目录下没有非 .jpg 文件。")
    add("")
    add("## 5. 重复与近似重复图")
    add("")
    add("### 5.1 判定口径")
    add("")
    add("- `exact`：文件字节的 SHA-256 完全相同。")
    add(
        f"- `near`：在唯一图（每个 SHA-256 取 relpath 顺序上的第一份，共 {n_unique} 张）之间判定。候选是**全部**唯一图对——"
        f"同类别与跨类别都在内，共 C({n_unique}, 2) = {n_pairs} 对，不做哈希预筛；每对测两个方向："
        "**正向**（A 对 B）与**镜像**（A 对左右翻转后的 B，翻转图的 SIFT 特征单独计算）；A 取唯一图序号较小的一张。"
    )
    add("- 单个方向的判定依次是：")
    add(
        f"  1. 匹配：SIFT 特征（遮掉底部 {round((1 - WATERMARK_BOTTOM) * 100)}% 水印条，即灰度行号 >= int(h × {WATERMARK_BOTTOM}) 的行；每张唯一图只算一次并缓存）+ "
        f"`BFMatcher(NORM_L2)` 的 Lowe 比值测试（{RATIO}）；匹配点 < {MIN_GOOD_T2} 记 `few_matches`。"
    )
    add(
        f"  2. 变换：`estimateAffinePartial2D`（RANSAC，重投影阈值 {RANSAC_THRESH:g} px），每次估计前 "
        f"`cv2.setRNGSeed({RANSAC_SEED})`；估不出记 `no_transform`；缩放不在 {SCALE_RANGE[0]}–{SCALE_RANGE[1]} "
        f"或旋转 > {MAX_ROTATION_DEG:g}° 记 `bad_transform`。"
    )
    add(
        f"  3. 像素核验：把 B 变换到 A 的坐标系，在两图前景内部的重叠区比较，得到相关系数 corr、强度归一化后的平均绝对差 nmad、"
        f"重叠区占 A 前景的比例 overlap_a 与占 B 前景的比例 overlap_b（重叠区面积按缩放的平方换算到 B 坐标系再除以 B 前景面积；"
        "两图的腐蚀核尺寸不同，这个比例可以略大于 1）；核验区域为空记 `small_overlap`。"
    )
    add(
        f"  4. 档位：**第一档 `near_t1`**——匹配点 >= {MIN_GOOD_T1}、corr >= {CORR_MIN_T1:g}、nmad <= {NMAD_MAX_T1:g}、"
        f"overlap_a >= {OVERLAP_MIN:.0%}，即同一张照片的不同裁剪 / 缩放 / 压缩 / 镜像；"
        f"**第二档 `near_t2`**——内点 >= {MIN_GOOD_T2}、corr >= {CORR_MIN_T2:g}、nmad <= {NMAD_MAX_T2:g}、"
        f"max(overlap_a, overlap_b) >= {CONTAIN_MIN:.0%}，即修图衍生版本（一张图的画面 >= {CONTAIN_MIN:.0%} 能在另一张里对上）。"
        f"第一档优先于第二档；两档都不过时，overlap_a < {OVERLAP_MIN:.0%} 记 `small_overlap`，否则记 `rejected`。"
    )
    add("- `score`：`exact` 记 0；`near` 记该唯一图对对齐后强度归一化的平均绝对差（0–255，越小越像）。")
    add("")
    add("### 5.2 为什么不用感知哈希直接判")
    add("")
    add("本数据集里有大量构图相近的图片（白底、水果居中的棚拍图，以及用同一批抠图素材拼出的合成图），感知哈希（dHash / pHash 距离取小者）在两个方向上都不可靠：")
    add("")
    add(
        f"- **误判**：构图相同、水果不同的图，哈希距离可以低到 {min_hash}。全部 {n_pairs} 对唯一图对里哈希距离 "
        f"<= {HASH_REF_DIST} 的有 {n_close} 对，其中只有 {n_close_near} 对通过 SIFT + 像素核验，其余 {n_close - n_close_near} 对是不同的图片。"
    )
    if near_d:
        add(
            f"- **漏判**：检出的 {len(near)} 对近似重复里，感知哈希距离最小 {near_d[0]}、中位 {near_d[len(near_d) // 2]}、"
            f"最大 {near_d[-1]}；其中 **{n_far}** 对的哈希距离 > {HASH_REF_DIST}，只靠哈希会漏掉。"
        )
    add("")
    add("### 5.3 核验统计")
    add("")
    add(
        f"候选唯一图对共 **{n_pairs}** 对（同类别 {same_pairs} 对、跨类别 {n_pairs - same_pairs} 对），"
        f"每个图对测正向与镜像两个方向，共 {n_pairs * 2} 个方向的结论："
    )
    add("")
    add("| 结论 | 正向 | 镜像 | 含义 |")
    add("|---|---|---|---|")
    meaning = {
        "near_t1": "通过（第一档）：同一张照片的不同裁剪 / 缩放 / 压缩 / 镜像",
        "near_t2": f"通过（第二档）：修图衍生版本，一张图的画面 >= {CONTAIN_MIN:.0%} 能在另一张里对上",
        "rejected": "估计出了变换，但像素核验没过两档的线：不同图",
        "few_matches": f"匹配点 < {MIN_GOOD_T2}，不估计变换",
        "no_transform": "RANSAC 没找到一致变换",
        "bad_transform": "变换的缩放 / 旋转超出合理范围",
        "small_overlap": f"核验区域为空；或两档都没过且重叠区占 A 前景 < {OVERLAP_MIN:.0%}",
    }
    for key in VERDICTS:
        add(f"| `{key}` | {det.verdicts.get((key, False), 0)} | {det.verdicts.get((key, True), 0)} | {meaning[key]} |")
    add(f"| **合计** | **{n_forward}** | **{n_mirror}** | — |")
    add("")
    add(
        f"- 进入像素核验的 {n_checked} 个方向里，内点 < {MIN_GOOD_T2} 的有 {n_low_inlier} 个，其中通过 {n_pass_low_inlier} 个"
        f"（第二档要求内点 >= {MIN_GOOD_T2}）；内点 >= {MIN_GOOD_T2} 的 {n_checked - n_low_inlier} 个里通过 "
        f"{len(det.near) - n_pass_low_inlier} 个。"
    )
    add(f"- 跨类别图对两个方向通过 **{len(cross_near)}** 对（应为 0：同一张照片不应出现在两个类别目录下）。")
    add(
        f"- 对照组：{len(det.baseline)} 对随机唯一图对（`np.random.default_rng({BASELINE_SEED})` 抽样），走同一套判定"
        f"（正向、镜像各测一次）：通过 **{base_pass}** 对；正向方向分布 {_fmt_counter(base_forward)}；"
        f"镜像方向分布 {_fmt_counter(base_mirror)}。"
    )
    if low_kp:
        add(
            f"- 关键点少于 {LOW_KEYPOINTS} 的唯一图 **{len(low_kp)}** 张（SIFT 证据薄弱，它们即使有重复版本也很难靠特征匹配发现）："
            + "、".join(f"`{rel}`（{k}）" for rel, k in low_kp)
        )
    else:
        add(f"- 关键点少于 {LOW_KEYPOINTS} 的唯一图 0 张。")
    add("")
    add("### 5.4 去重决定")
    add("")
    if not groups:
        add("未检出重复或近似重复图：无需剔除，`duplicates_v1.csv` 只有表头。")
    else:
        add("每组保留文件名最小的一张，其余从划分清单剔除（原始文件保留）。组内图对明细见 `data/audit/duplicates_v1.csv`。")
        if cross_class_groups:
            add("")
            add(
                f"**跨类别组 {len(cross_class_groups)} 个**（同一张照片出现在两个类别目录下）：按「文件名最小」保留后，"
                "被剔除的副本随之从另一个类别消失；数据集为老师给定，标签不动，此处只如实登记。"
            )
        add("")
        add("| 保留 | 剔除 | 组内图对数 | 类型 | 证据 | 最小 score |")
        add("|---|---|---|---|---|---|")
        member_group = {idx: gi for gi, g in enumerate(groups) for idx in g}
        pair_by_group: dict[int, list[tuple[int, int, str, float]]] = defaultdict(list)
        for pair in pairs:
            pair_by_group[member_group[pair[0]]].append(pair)
        near_by_group: dict[int, list[NearPair]] = defaultdict(list)
        for item in near.values():
            near_by_group[member_group[reps[item.a]]].append(item)
        for gi, group in enumerate(groups):
            keep = pick_keep(records, group)
            dropped_md = "<br>".join(f"`{records[idx]['relpath']}`" for idx in group if idx != keep)
            gpairs = pair_by_group[gi]
            kinds = "、".join(sorted({p[2] for p in gpairs}))
            min_score = min(p[3] for p in gpairs)
            evidences = near_by_group.get(gi, [])
            evidence = "<br>".join(_evidence(records, reps, item) for item in evidences) if evidences else "字节级相同"
            add(f"| `{records[keep]['relpath']}` | {dropped_md} | {len(gpairs)} | {kinds} | {evidence} | {min_score:g} |")
    add("")
    add("### 5.5 随机性控制与稳定性")
    add("")
    add(
        f"- 每次估计相似变换前先 `cv2.setRNGSeed({RANSAC_SEED})`；RANSAC 与像素核验全部在主线程按图对顺序串行执行"
        "（种子不作为参数传入，而是写进 OpenCV 的全局 / 线程状态，所以每次估计前都要重设，且不能并行），"
        "线程池只承担 `knnMatch`，不涉及随机数。"
    )
    add(
        f"- 复核：对进入像素核验的每个图对、每个方向（共 {stable.checked} 个方向），保持匹配点不变，"
        f"换种子 {list(STABILITY_SEEDS)} 各重估一次变换并重走判定。**复核 {stable.checked} 对，结论变化 {len(stable.changed)} 对。**"
    )
    for a, b, flip, main_verdict, alt_verdicts in stable.changed:
        add(
            f"  - `{records[reps[a]]['relpath']}` ↔ `{records[reps[b]]['relpath']}`（{'镜像' if flip else '正向'}）："
            f"主种子 `{main_verdict}`，复核种子 {' / '.join(alt_verdicts)}"
        )
    if stable.checked and stable.same_matrix == stable.checked:
        add(
            f"- 说明：{stable.checked} 个方向在三个复核种子下的变换矩阵都与主种子逐元素相同——"
            "`estimateAffinePartial2D(method=RANSAC)` 的随机抽样不受 `cv2.setRNGSeed` 影响（内部使用固定种子的随机数发生器）。"
            "换种子重估因此等价于原样重跑，本项只说明该估计本身可重复，不能证明「换一套随机抽样序列」时结论也不变。"
        )
    elif stable.checked:
        add(f"- 其中 {stable.same_matrix} 个方向在三个复核种子下的变换矩阵都与主种子逐元素相同。")
    add("")
    add("- **人工复核留痕（A，2026-12-26，逐对看图；只作记录，不参与判定）**：")
    for note in MANUAL_REVIEW:
        add(f"  - {note}")
    add("")
    add("## 6. 排序与命名约定")
    add("")
    add("- 所有 `relpath` 相对数据根（项目目录的上一级）、正斜杠。")
    add("- 「文件名最小」= 文件名字典序最小（`10.jpg` < `2.jpg`），同名时按 relpath 升序。")
    add("- 「relpath 升序」= 字符串字典序（与 Python `sorted()` 一致）。")
    add("- 重复 / 近似重复的连通分量按 relpath 升序编号；图对在 CSV 里按 (relpath_a, relpath_b) 升序。")
    add(
        "- 镜像对的记法：`relpath_b` 左右翻转后与 `relpath_a` 对上（即 A 对翻转后的 B 判为 `near`）。"
        "CSV 不区分方向，方向与档位见 5.4 节的证据。"
    )
    add("")
    text = "\n".join(lines)
    _assert_no_abs_paths(text)
    path.write_bytes(text.encode("utf-8"))


def main() -> int:
    started = time.perf_counter()
    root = data_root()
    records, bad, others = scan_raw(root)
    reps = unique_representatives(records)
    feats = build_features([_load_gray(root / records[idx]["relpath"]) for idx in reps])
    det = detect_near_pairs(feats)
    stable = stability_check(feats, det.pixel_checked)
    near = best_near(det.near)
    pairs = expand_pairs(records, reps, near)
    groups = group_pairs(len(records), pairs)
    out_dir = PROJECT_ROOT / "data" / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_duplicates_csv(out_dir / "duplicates_v1.csv", records, pairs)
    write_report(out_dir / "audit_v1.md", records, reps, bad, others, feats, det, stable, near, pairs, groups)
    excluded = sum(len(g) - 1 for g in groups)
    tier = Counter((item.verdict, item.flip) for item in near.values())
    print(f"[audit] 文件 {len(records)} 个，坏图 {len(bad)} 张，非 RGB {sum(1 for r in records if r['mode'] != 'RGB')} 张，非 .jpg {len(others)} 个")
    print(f"[audit] 字节级唯一 {len(reps)} 张；exact 文件对 {sum(1 for p in pairs if p[2] == 'exact')} 对")
    print(
        f"[audit] near 唯一图对 {len(near)} 对：第一档正向 {tier[('near_t1', False)]} / 镜像 {tier[('near_t1', True)]}，"
        f"第二档正向 {tier[('near_t2', False)]} / 镜像 {tier[('near_t2', True)]}；文件层面 {sum(1 for p in pairs if p[2] == 'near')} 对"
    )
    for key in VERDICTS:
        print(f"[audit]   {key}: 正向 {det.verdicts.get((key, False), 0)} / 镜像 {det.verdicts.get((key, True), 0)}")
    print(
        f"[audit] 对照组通过 {sum(1 for f, m in det.baseline if f.verdict in TIERS or m.verdict in TIERS)}/{len(det.baseline)}；"
        f"稳定性复核 {stable.checked} 对、结论变化 {len(stable.changed)} 对"
    )
    print(f"[audit] {len(groups)} 组，剔除 {excluded} 张，划分可用 {len(records) - excluded} 张")
    print(f"[audit] 已写出 data/audit/audit_v1.md 与 data/audit/duplicates_v1.csv；用时 {time.perf_counter() - started:.0f} 秒")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
