"""A-5：数据加载接口的真实实现（角色 A）。

四个函数的签名与 docstring 冻结（docs/01 第 2.1 节）；src/interfaces/data_api.py 只做模块级导入转发。

- load_split：读 data/splits/split_v1.csv 或 split_n{N}_v1.csv，只取 split 列等于入参的行
  （扫描清单里的 unused 行忽略）。
- load_image：PIL 打开 → 转 RGB → 短边缩放到 size → 中心裁剪 size×size → uint8 HWC。
  与阶段 0 的桩（src/interfaces/stubs.py 的 _resize_short_side_and_center_crop）算法完全相同，
  所以 B、C 用桩调试出的结果可以延续。不做归一化、无随机性。
- load_train：'none' 等价于 load_split('train', n_per_class)；其余返回主划分的训练原图加上该策略的
  增强图（读 data/augmented/{策略}_v1.csv），合并后按 relpath 升序。验证集与测试集永远不增强。

数据包（data/splits/、data/augmented/）就绪之前，这里的函数会抛 FileNotFoundError，
提示先生成对应的清单。
"""

from pathlib import Path

import numpy as np
from PIL import Image

from ..interfaces._common import (
    LABELS,
    PROJECT_ROOT,
    AugStrategy,
    Sample,
    SplitName,
    data_root,
)
from .make_splits import SCAN_NS, SPLITS, Row, read_rows, split_path

STRATEGIES = ("none", "geo", "appear", "both")   # load_train 的合法取值
AUG_STRATEGIES = ("geo", "appear", "both")       # 有增强图目录与清单的策略
AUG_SUBDIR = "data/augmented"                    # 增强图在项目目录下的位置
AUG_MANIFEST_VERSION = "v1"


def augmented_dir() -> Path:
    """增强图的输出根目录：<项目根>/data/augmented/{策略}/<类别>/。"""
    return PROJECT_ROOT / AUG_SUBDIR


def aug_manifest_path(strategy: str) -> Path:
    """增强清单 data/augmented/{策略}_v1.csv 的完整路径。"""
    if strategy not in AUG_STRATEGIES:
        raise ValueError(f"strategy 必须是 {AUG_STRATEGIES} 之一，收到 {strategy!r}")
    return augmented_dir() / f"{strategy}_{AUG_MANIFEST_VERSION}.csv"


def _rows_to_samples(rows: list[Row], part: str | None = None) -> list[Sample]:
    """清单行 → Sample 列表（part 非 None 时只取 split == part 的行），按 relpath 升序。"""
    return sorted(
        (Sample(row.relpath, row.label) for row in rows if part is None or row.split == part),
        key=lambda s: s.relpath,
    )


def resolve_image_path(relpath: str, root: Path | None = None) -> Path:
    """relpath（相对数据根）→ 绝对路径。解析后必须仍在数据根之下，否则 ValueError。"""
    base = data_root() if root is None else root
    path = (base / relpath).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError(f"relpath 必须位于数据根之内：{relpath!r}")
    return path


def _resize_short_side_and_center_crop(im: Image.Image, size: int) -> Image.Image:
    """短边缩放到 size（等比，BICUBIC）→ 中心裁剪 size×size。

    与 src/interfaces/stubs.py 的同名函数逐行相同（含「短边已等于 size 时不缩放」这一步）。
    """
    w, h = im.size
    if min(w, h) != size:
        scale = size / min(w, h)
        im = im.resize(
            (max(size, int(round(w * scale))), max(size, int(round(h * scale)))),
            Image.BICUBIC,
        )
    w, h = im.size
    if (w, h) != (size, size):
        left, top = (w - size) // 2, (h - size) // 2
        im = im.crop((left, top, left + size, top + size))
    return im


def label_names() -> list[str]:
    """固定顺序：['apple', 'banana', 'grape', 'orange', 'pear']"""
    return list(LABELS)


def load_split(split: SplitName, n_per_class: int | None = None) -> list[Sample]:
    """返回该划分的样本，顺序固定（按 relpath 排序）。不做任何增强。
    n_per_class=None → 用主划分 split_v1.csv；
    n_per_class ∈ {30, 40, 50} → 用对应的 split_n{N}_v1.csv（n30 / n40 的验证集与测试集与主划分逐行相同；
    n50 的验证集相同，测试集 = 主划分测试集去掉补入训练集的 50 张，见 docs/02 第 3.3 节）。"""
    if split not in SPLITS:
        raise ValueError(f"split 必须是 train/val/test，收到 {split!r}")
    if n_per_class is not None:
        valid = isinstance(n_per_class, (int, np.integer)) and not isinstance(n_per_class, bool)
        if not valid or int(n_per_class) not in SCAN_NS:
            raise ValueError(f"n_per_class 只支持 None 或 {SCAN_NS}，收到 {n_per_class!r}")
        n_per_class = int(n_per_class)
    path = split_path(n_per_class)
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到划分清单：data/splits/{path.name}（先运行 python -m src.a_data.make_splits）"
        )
    return _rows_to_samples(read_rows(path), split)


def load_image(relpath: str, size: int = 224) -> np.ndarray:
    """统一预处理，两条路线共用。返回 uint8、RGB、HWC、shape == (size, size, 3)。
    规则见 docs/01 第 3 节；不做归一化，不含任何随机性。"""
    if not isinstance(size, (int, np.integer)) or isinstance(size, bool) or size < 1:
        raise ValueError(f"size 必须是正整数，收到 {size!r}")
    size = int(size)
    path = resolve_image_path(relpath)
    if not path.is_file():
        raise FileNotFoundError(f"找不到图片：{relpath}")
    with Image.open(path) as im:
        out = _resize_short_side_and_center_crop(im.convert("RGB"), size)
        return np.asarray(out, dtype=np.uint8)


def load_train(strategy: AugStrategy, n_per_class: int | None = None) -> list[Sample]:
    """strategy='none' 等价于 load_split('train', n_per_class)；
    其余返回增强后的训练样本（增强图已落盘在 data/augmented/，返回其路径）。
    验证集与测试集永远不增强。"""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy 必须是 none/geo/appear/both，收到 {strategy!r}")
    if strategy == "none":
        return load_split("train", n_per_class)
    if n_per_class is not None:
        raise ValueError(
            f"strategy={strategy!r} 时 n_per_class 必须为 None（增强集只按主划分每类 40 张训练原图生成）"
        )
    originals = load_split("train")
    path = aug_manifest_path(strategy)
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到增强清单：data/augmented/{path.name}（先运行 python -m src.a_data.augment）"
        )
    rows = read_rows(path)
    augmented = _rows_to_samples(rows, "train")
    if len(augmented) != len(rows):
        others = sorted({row.split for row in rows if row.split != "train"})
        raise ValueError(f"{path.name} 里出现非训练行（split ∈ {others}）：验证集与测试集永远不增强")
    return sorted(originals + augmented, key=lambda s: s.relpath)
