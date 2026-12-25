"""模型交付接口（角色 B、C 实现）。

冻结内容（docs/01 第 2.2 节）：Classifier 协议，以及两条路线的类入口与构造函数
（src/b_cnn/model.py 的 CnnClassifier、src/c_siftsvm/model.py 的 SiftSvmClassifier，
构造函数均为 __init__(self, config: dict)）。本文件只有协议。
"""

from typing import Protocol, runtime_checkable

from .data_api import Sample


@runtime_checkable
class Classifier(Protocol):
    def fit(self, train: list[Sample], val: list[Sample], seed: int) -> None: ...

    def predict(self, samples: list[Sample]) -> list[int]: ...
