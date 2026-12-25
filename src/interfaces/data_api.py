"""数据接口（角色 A 实现）。

冻结内容（docs/01 第 2.1 节）：Sample / SplitName / AugStrategy 与四个函数签名。
实现落点：本文件只放签名 + 桩 + 对真实实现的导入转发（签名不变）；真实函数写在 src/a_data/。

当前状态：阶段 0 —— 四个函数体转发到 stubs.py 的桩，B、C 可直接 import 调试。
A-5 完成后：本文件改为模块级导入转发 `from ..a_data.loader import ...`。
"""

import numpy as np

from ._common import AugStrategy, Sample, SplitName, data_root

__all__ = [
    "Sample",
    "SplitName",
    "AugStrategy",
    "data_root",
    "label_names",
    "load_split",
    "load_image",
    "load_train",
]


def label_names() -> list[str]:
    """固定顺序：['apple', 'banana', 'grape', 'orange', 'pear']"""
    from .stubs import label_names as _stub

    return _stub()


def load_split(split: SplitName, n_per_class: int | None = None) -> list[Sample]:
    """返回该划分的样本，顺序固定（按 relpath 排序）。不做任何增强。
    n_per_class=None → 用主划分 split_v1.csv；
    n_per_class ∈ {30, 40, 50} → 用对应的 split_n{N}_v1.csv（仅训练集样本数不同，验证/测试集不变）。"""
    from .stubs import load_split as _stub

    return _stub(split, n_per_class)


def load_image(relpath: str, size: int = 224) -> np.ndarray:
    """统一预处理，两条路线共用。返回 uint8、RGB、HWC、shape == (size, size, 3)。
    规则见 docs/01 第 3 节；不做归一化，不含任何随机性。"""
    from .stubs import load_image as _stub

    return _stub(relpath, size)


def load_train(strategy: AugStrategy, n_per_class: int | None = None) -> list[Sample]:
    """strategy='none' 等价于 load_split('train', n_per_class)；
    其余返回增强后的训练样本（增强图已落盘在 data/augmented/，返回其路径）。
    验证集与测试集永远不增强。"""
    from .stubs import load_train as _stub

    return _stub(strategy, n_per_class)
