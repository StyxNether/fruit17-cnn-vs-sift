"""接口层共享的类型、冻结常量与路径解析。

为什么单独放一个模块：
- data_api.py 在 A-5 之后只做「导入转发」到 src/a_data/loader.py，而真实实现又需要
  Sample 等类型；类型放在这里可避免 interfaces 与 a_data 之间的循环导入。
- 桩（stubs.py）与真实实现引用同一批注解对象，selfcheck 第 8 条用
  inspect.signature 逐个同名比对时不会因注解来源不同而误判。

路径约定（docs/01 第 1 节）：DATA_ROOT 默认 = 项目目录的上一级（大作业/），
用 Path(__file__).resolve().parents[3] 定位，不依赖当前工作目录；
可用环境变量 FRUIT17_DATA_ROOT 覆盖（覆盖后 <DATA_ROOT>/fruits 与
<DATA_ROOT>/题目17_项目 的相对结构需保持不变；原始数据子目录见各模块的 RAW_SUBDIR）。
"""

import os
from pathlib import Path
from typing import Literal, NamedTuple

SplitName = Literal["train", "val", "test"]
AugStrategy = Literal["none", "geo", "appear", "both"]

# 标签映射（docs/00 第 6.1 节，冻结）：索引即标签
LABELS: tuple[str, ...] = ("apple", "banana", "grape", "orange", "pear")
LABEL_TO_INDEX: dict[str, int] = {name: i for i, name in enumerate(LABELS)}


class Sample(NamedTuple):
    relpath: str   # 相对 DATA_ROOT 的路径，正斜杠
    label: int     # 标签索引，见 docs/00 第 6.1 节


DATA_ROOT_ENV = "FRUIT17_DATA_ROOT"
OUT_ROOT_ENV = "FRUIT17_OUT_ROOT"

# 本文件位于 <项目根>/src/interfaces/：
#   parents[0]=interfaces  parents[1]=src  parents[2]=项目根  parents[3]=大作业
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[3]


def data_root() -> Path:
    """数据根：默认 = 项目目录的上一级；环境变量 FRUIT17_DATA_ROOT 可覆盖。"""
    override = os.environ.get(DATA_ROOT_ENV)
    return Path(override).expanduser() if override else DEFAULT_DATA_ROOT


def out_root() -> Path:
    """run_experiment 的输出根（其下为 results/、logs/、configs/）；桩与真实实现都遵守。

    默认 = 项目根；环境变量 FRUIT17_OUT_ROOT 可覆盖，**仅供自检**把产物写到临时目录，
    正式指标一律走默认路径。
    """
    override = os.environ.get(OUT_ROOT_ENV)
    return Path(override).expanduser() if override else PROJECT_ROOT
