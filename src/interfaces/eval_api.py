"""评测接口（角色 D 实现真实逻辑）。

冻结内容（docs/01 第 2.3 节）：三个函数签名。
实现落点：本文件只放签名 + 桩 + 对真实实现的导入转发（签名不变）；
run_experiment 与 build_model 的真实实现在 src/a_data/evaluator.py（A），
summarize 的真实实现在 src/d_eval/（D）。

当前状态：阶段 0 —— 三个函数体转发到 stubs.py 的桩（B、C 自测、A 自测评测器、D 调汇总脚本都用它）。
A-8 完成后：把 build_model / run_experiment 的函数体换成模块级导入转发
    from ..a_data.evaluator import build_model, run_experiment
D 就绪后：把 summarize 的函数体换成 from ..d_eval.<模块> import summarize
"""

from .model_api import Classifier

__all__ = ["Classifier", "build_model", "run_experiment", "summarize"]


def build_model(route: str, config: dict | None = None) -> Classifier:
    """route ∈ {'cnn', 'siftsvm'}；返回未训练的模型实例。
    config 为该次运行的配置字典（键见 docs/00 第 2.3 节），None 表示用路线默认值。"""
    from .stubs import build_model as _stub

    return _stub(route, config)


def run_experiment(
    route: str,
    aug: str,
    seed: int,
    tag: str = "",
    config_path: str | None = None,
) -> dict:
    """跑一组完整实验，一次调用产出两件：
      results/metrics/{route}_{aug}_s{seed}[_{tag}].json
      logs/{route}_{aug}_s{seed}[_{tag}].log
    （配置文件不在此产出，由调用方预写，见下。）
    返回指标字典。aug ∈ {'noaug', 'aug'}；tag 见 docs/00 第 2.2 节（主实验传空串）。
    正式实验必须传 config_path：文件须由调用方（B、C）在调用前写好并位于 configs/，
    且其 route/aug/seed/tag 与入参一致、aug/tag 组合符合 docs/01 第 2.4 节绑定、
    split_version 与 tag 对应（主实验与 geo/appear 填 v1，n30/n50 填同名），不一致直接报错；
    run_experiment 只校验、不回写 config；缺省自动生成仅用于桩冒烟。"""
    from .stubs import run_experiment as _stub

    return _stub(route, aug, seed, tag, config_path)


def summarize() -> None:
    """扫描 results/metrics/，产出：
      results/tables/compare_v1.csv / .md   （主实验 4 组 × 3 种子）
      results/tables/boundary_v1.csv / .md （样本量扫描）
      results/tables/ablation_v1.csv / .md （增强消融 geo / appear）
    指标文件里 is_stub == true 的一律跳过并在表里标注。"""
    from .stubs import summarize as _stub

    return _stub()
