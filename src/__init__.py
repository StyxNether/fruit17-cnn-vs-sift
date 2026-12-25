"""题目17 项目代码包。

约定：以项目根目录（本文件所在目录的上一级）为工作目录运行，
例如 `python -m src.a_data.selfcheck`。

线程数（docs/00 第 7 节：固定 4）：numpy 的 BLAS 线程池在 numpy 被导入时读取环境变量，
所以在这里（任何 src.* 模块被导入时、早于 numpy）给 OMP / MKL / OPENBLAS / NUMEXPR 设默认值 4；
已经显式设置的环境变量不覆盖。torch 与 OpenCV 的线程数由评测器在运行时设置（src/a_data/evaluator.py）。
"""

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "4")

del _name
