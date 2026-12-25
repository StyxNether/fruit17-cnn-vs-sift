"""阶段 0 的桩（docs/01 第 4 节）。

规则：
1. 桩带 is_stub = True；桩产出的指标文件含 "is_stub": true。
2. 本文件提供与 data_api.py / eval_api.py 同名、参数名与默认值完全相同的函数
   （load_split / load_image / load_train / label_names / build_model /
   run_experiment / summarize）。
3. selfcheck 第 8 条用 inspect.signature 逐个同名比对。
4. summarize() 跳过所有 is_stub: true 的指标文件——桩结果永远不会进对比表。

桩的 load_image 是独立实现，仅供开发期调试；正式数据一律走 data_api.load_image。
"""

import importlib
import json
import warnings
from datetime import datetime
from importlib import metadata
from pathlib import Path

import numpy as np
from PIL import Image

from ._common import (
    DATA_ROOT_ENV,
    LABELS,
    PROJECT_ROOT,
    AugStrategy,
    Sample,
    SplitName,
    data_root,
    out_root,
)
from .model_api import Classifier

is_stub = True

RAW_SUBDIR = "fruits"
STUB_N = 4            # 每个划分每类返回的原图张数（B、C 可改，或用 StubData(n=...)）
STUB_FIXED_LABEL = 0  # StubModel.predict 的固定标签
ROUTES = ("cnn", "siftsvm")
AUGS = ("noaug", "aug")
TAGS = ("", "geo", "appear", "n30", "n50")
SCAN_NS = (30, 40, 50)


def _resize_short_side_and_center_crop(im: Image.Image, size: int) -> Image.Image:
    """读图后的统一形状：短边缩放到 size（等比）→ 中心裁剪 size×size。"""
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


class StubData:
    """三个划分各返回前 N 张原图（N 可配）。

    没有真实划分时的替代品：每类按 relpath 升序取互不重叠的三段——
    train = 前 N 张、val = 接着的 N 张、test = 再接着的 N 张（每类每划分 N 张）。
    """

    is_stub = True

    def __init__(self, n: int = STUB_N) -> None:
        if n < 1:
            raise ValueError(f"n 必须 ≥ 1，收到 {n!r}")
        self.n = n
        self._files: dict[str, list[str]] | None = None

    def _index(self) -> dict[str, list[str]]:
        if self._files is None:
            root = data_root() / RAW_SUBDIR
            if not root.is_dir():
                raise FileNotFoundError(
                    f"找不到原始数据目录：{root}（可用环境变量 {DATA_ROOT_ENV} 覆盖数据根）"
                )
            self._files = {
                name: sorted(f"{RAW_SUBDIR}/{name}/{p.name}" for p in (root / name).glob("*.jpg"))
                for name in LABELS
            }
        return self._files

    def load_split(self, split: SplitName, n_per_class: int | None = None) -> list[Sample]:
        if split not in ("train", "val", "test"):
            raise ValueError(f"split 必须是 train/val/test，收到 {split!r}")
        if n_per_class is not None and n_per_class not in SCAN_NS:
            raise ValueError(f"n_per_class 只支持 None 或 {SCAN_NS}，收到 {n_per_class!r}")
        # 桩没有扫描清单：n_per_class 只做取值校验，不影响返回内容
        offset = {"train": 0, "val": 1, "test": 2}[split] * self.n
        samples: list[Sample] = []
        for label, name in enumerate(LABELS):
            for rel in self._index()[name][offset : offset + self.n]:
                samples.append(Sample(rel, label))
        samples.sort(key=lambda s: s.relpath)
        return samples

    def load_train(self, strategy: AugStrategy, n_per_class: int | None = None) -> list[Sample]:
        if strategy not in ("none", "geo", "appear", "both"):
            raise ValueError(f"strategy 必须是 none/geo/appear/both，收到 {strategy!r}")
        if strategy != "none":
            warnings.warn(
                f"桩不生成增强图：strategy={strategy!r} 时仍返回未增强的训练原图",
                stacklevel=2,
            )
        return self.load_split("train", n_per_class)

    def load_image(self, relpath: str, size: int = 224) -> np.ndarray:
        path = data_root() / relpath
        if not path.is_file():
            raise FileNotFoundError(f"找不到图片：{path}")
        with Image.open(path) as im:
            im = _resize_short_side_and_center_crop(im.convert("RGB"), size)
            return np.array(im, dtype=np.uint8)


class StubModel:
    """fit 空实现；predict 返回固定标签。"""

    is_stub = True

    def __init__(self, config: dict | None = None, fixed_label: int = STUB_FIXED_LABEL) -> None:
        self.config = dict(config or {})
        self.fixed_label = fixed_label

    def fit(self, train: list[Sample], val: list[Sample], seed: int) -> None:
        return None

    def predict(self, samples: list[Sample]) -> list[int]:
        return [self.fixed_label] * len(samples)


_DEFAULT_DATA = StubData()


def set_stub_n(n: int) -> None:
    """调整桩每个划分每类返回的原图张数（默认 STUB_N）。"""
    if n < 1:
        raise ValueError(f"n 必须 ≥ 1，收到 {n!r}")
    _DEFAULT_DATA.n = n


def label_names() -> list[str]:
    """固定顺序：['apple', 'banana', 'grape', 'orange', 'pear']"""
    return list(LABELS)


def load_split(split: SplitName, n_per_class: int | None = None) -> list[Sample]:
    """返回该划分的样本，顺序固定（按 relpath 排序）。不做任何增强。
    n_per_class=None → 用主划分 split_v1.csv；
    n_per_class ∈ {30, 40, 50} → 用对应的 split_n{N}_v1.csv（n30 / n40 的验证集与测试集与主划分逐行相同；
    n50 的验证集相同，测试集 = 主划分测试集去掉补入训练集的 50 张，见 docs/02 第 3.3 节）。
    桩没有扫描清单：n_per_class 只做取值校验，不影响返回内容。"""
    return _DEFAULT_DATA.load_split(split, n_per_class)


def load_image(relpath: str, size: int = 224) -> np.ndarray:
    """统一预处理，两条路线共用。返回 uint8、RGB、HWC、shape == (size, size, 3)。
    规则见 docs/01 第 3 节；不做归一化，不含任何随机性。"""
    return _DEFAULT_DATA.load_image(relpath, size)


def load_train(strategy: AugStrategy, n_per_class: int | None = None) -> list[Sample]:
    """strategy='none' 等价于 load_split('train', n_per_class)；
    其余返回增强后的训练样本（增强图已落盘在 data/augmented/，返回其路径）。
    验证集与测试集永远不增强。"""
    return _DEFAULT_DATA.load_train(strategy, n_per_class)


def build_model(route: str, config: dict | None = None) -> Classifier:
    """route ∈ {'cnn', 'siftsvm'}；返回未训练的模型实例。
    config 为该次运行的配置字典（键见 docs/00 第 2.3 节），None 表示用路线默认值。"""
    if route not in ROUTES:
        raise ValueError(f"route 必须是 {ROUTES} 之一，收到 {route!r}")
    return StubModel(config)


def _dist_version(*names: str) -> str:
    for name in names:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return "missing"


def _module_version(name: str) -> str:
    try:
        return importlib.import_module(name).__version__
    except Exception:  # noqa: BLE001 - 环境串只做记录，缺库不应让桩崩掉
        return "missing"


def _env_string() -> str:
    # cv2 / numpy 取模块自报版本：本机同时装了多个 opencv 发行版，发行版元数据与实际 import 的不一致
    return (
        f"torch={_dist_version('torch')};cv2={_module_version('cv2')};"
        f"numpy={np.__version__};sklearn={_dist_version('scikit-learn')}"
    )


def _default_config_yaml(route: str, aug: str, seed: int, tag: str) -> str:
    split_version = tag if tag in ("n30", "n50") else "v1"
    return (
        "# 桩冒烟自动生成的缺省配置（正式实验的配置由调用方预写）\n"
        f"route: {route}\n"
        f"aug: {aug}\n"
        f"seed: {seed}\n"
        f'tag: "{tag}"\n'
        f"split_version: {split_version}\n"
    )


def _config_relpath(config_path: str) -> str:
    path = Path(config_path)
    if not path.is_absolute():
        return path.as_posix()
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def run_experiment(
    route: str,
    aug: str,
    seed: int,
    tag: str = "",
    config_path: str | None = None,
) -> dict:
    """桩：产出字段齐全、数值全 0、is_stub=true 的指标文件与一行日志，返回指标字典。"""
    if route not in ROUTES:
        raise ValueError(f"route 必须是 {ROUTES} 之一，收到 {route!r}")
    if aug not in AUGS:
        raise ValueError(f"aug 必须是 {AUGS} 之一，收到 {aug!r}")
    if tag not in TAGS:
        raise ValueError(f"tag 必须是 {TAGS} 之一，收到 {tag!r}")

    name = f"{route}_{aug}_s{seed}" + (f"_{tag}" if tag else "")
    root = out_root()
    if config_path is None:
        # 缺省自动生成仅用于桩冒烟（docs/01 第 2.3 节）
        config_rel = f"configs/{name}.yaml"
        cfg = root / config_rel
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(_default_config_yaml(route, aug, seed, tag), encoding="utf-8", newline="\n")
    else:
        if not Path(config_path).is_file():
            raise FileNotFoundError(f"config_path 不存在：{config_path}")
        config_rel = _config_relpath(config_path)

    metrics = {
        "schema_version": 2,
        "route": route,
        "aug": aug,
        "tag": tag,
        "seed": seed,
        "split_version": tag if tag in ("n30", "n50") else "v1",
        "config": config_rel,
        "env": _env_string(),
        "is_stub": True,
        "n_train": 0,
        "n_val": 0,
        "n_test": 0,
        "train_acc": 0.0,
        "val_acc": 0.0,
        "test_acc": 0.0,
        "train_time_s": 0.0,
        "infer_ms_per_img": 0.0,
        "peak_rss_mb": 0.0,
        "params": 0,
        "epochs": 0,
        "hardware": "cpu",
        "threads": 4,
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    metrics_path = root / "results" / "metrics" / f"{name}.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    log_path = root / "logs" / f"{name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(f"[stub] {metrics['timestamp']} {name} is_stub=true metrics={metrics_path.name}\n")
    return metrics


# docs/01 第 4 节表格里的名字，与 run_experiment 是同一个桩
stub_run_experiment = run_experiment


def summarize() -> None:
    """桩：不产出任何表——桩指标 is_stub=true 一律跳过。"""
    print("[stub] summarize(): is_stub=true 的指标全部跳过，不产出 compare_v1 / boundary_v1 / ablation_v1")


for _fn in (label_names, load_split, load_image, load_train, build_model, run_experiment, summarize):
    _fn.is_stub = True
