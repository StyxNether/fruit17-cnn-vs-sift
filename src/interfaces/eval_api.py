"""评测接口（build_model / run_experiment 由角色 A 实现，summarize 由角色 D 实现）。

冻结内容（docs/01 第 2.3 节）：三个函数签名。
实现落点：本文件只放签名 + 桩 + 对真实实现的导入转发（签名不变）；
run_experiment 与 build_model 的真实实现在 src/a_data/evaluator.py（A），
summarize 的真实实现在 src/d_eval/（D）。

当前状态：阶段 1 —— build_model / run_experiment 已是模块级导入转发
    from ..a_data.evaluator import build_model, run_experiment（A-8，真实评测器；
    路线模型未交付时 build_model 抛 ImportError，不再回退到桩）。
  summarize 已由 D 的 src.d_eval 实现（2c 备料完成后）：本函数只做零参转发，
  签名保持不变，见 docs/01 第 2.3 节。
"""

from ..a_data.evaluator import build_model, run_experiment
from .model_api import Classifier

__all__ = ["Classifier", "build_model", "run_experiment", "summarize"]


def summarize() -> None:
    """扫描 results/metrics/，产出：
      results/tables/compare_v1.csv / .md   （主实验 4 组 × 3 种子）
      results/tables/boundary_v1.csv / .md （样本量扫描）
      results/tables/ablation_v1.csv / .md （增强消融 geo / appear）
    指标文件里 is_stub == true 的一律跳过并在表里标注。"""
    from ..d_eval.summarize import summarize as _summarize

    return _summarize()
