"""数据接口（角色 A 实现）。

冻结内容（docs/01 第 2.1 节）：Sample / SplitName / AugStrategy 与四个函数签名。
实现落点：本文件只做模块级导入转发（签名不变）；真实函数在 src/a_data/loader.py。

当前状态：阶段 1（A-5）—— 四个函数已改为模块级导入转发到 src/a_data/loader.py 的真实实现，
B、C 从 data_api import 到的就是真实实现。阶段 0 的桩仍在 stubs.py，只用于 selfcheck 第 8 条的
同名签名比对与评测器联调。数据包（data/splits/、data/augmented/）就绪之前，真实实现会抛
FileNotFoundError 并提示先生成对应的清单。
"""

from ..a_data.loader import label_names, load_image, load_split, load_train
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
