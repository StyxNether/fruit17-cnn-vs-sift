"""A-8：统一评测器（角色 A）—— 全组正式指标文件的唯一入口。

对外只有两个函数（签名冻结，见 docs/01 第 2.3 节；src/interfaces/eval_api.py 做导入转发）：
  build_model(route, config=None)    按 route 分派到 B、C 交付的模型类，config 原样传入；
                                      缺交付时明确报错（ImportError），不回退到桩
  run_experiment(route, aug, seed, tag, config_path)
                                      一次调用产出两件：
                                        results/metrics/{route}_{aug}_s{seed}[_{tag}].json
                                          （23 个字段，见 docs/02 第 1 节）
                                        logs/{route}_{aug}_s{seed}[_{tag}].log（只追加）

一次 run_experiment 的流程：
  1. 校验入参与 aug/tag 组合（全部 ValueError）；固定线程数（torch、cv2 均为 THREADS）
  2. config：传了 config_path 就只校验、不回写（文件须在 <out_root>/configs/ 下，五个必需键与入参
     一致）；没传则先确认这条路线当前的模型是桩（不是桩直接 ValueError），是桩才自动生成缺省配置
     ——仅用于桩冒烟
  3. 取训练 / 验证 / 测试三个样本列表（来源见 docs/01 第 2.4 节；n50 的测试集取 n50 清单）
  4. 重复 REPEATS 次，每次新建模型：fit 计时 → predict(test) 计时；模型用完即释放（不保留引用）；
     第 1 次另算（不计时）验证集准确率、训练原图准确率；`aug` 组才另算训练拟合集准确率（只进日志）
  5. 耗时与内存取 3 次中位数，准确率取第 1 次；3 次 test_acc 极差 > REPRO_TOL 只告警
     （REPRO_FAIL），指标文件与日志照常写
  6. 写指标文件与日志；运行期间 stdout / stderr 换成 tee，模型打印与评测器的警告同时进控制台与日志；
     fit / predict 抛异常则日志记 [eval] ERROR 与 traceback，不写指标文件，异常继续抛出

第 1–3 步是预检：任何一步失败都直接抛出，不建日志、不写指标（桩冒烟自动生成的缺省配置除外）。

口径细节见 docs/02 第 2 节；随机源见 docs/00 第 7 节。输出根可用环境变量 FRUIT17_OUT_ROOT 重定向
（仅供自检，见 src/interfaces/_common.py）。日志与指标文件里只写相对 out_root 的路径，不写本机绝对路径。

运行（项目根目录，写成一行）：
  python -c "from src.interfaces.eval_api import run_experiment;
             run_experiment('cnn', 'noaug', 101, config_path='configs/cnn_noaug_s101.yaml')"
"""

import contextlib
import copy
import dataclasses
import importlib
import json
import numbers
import os
import random
import re
import statistics
import sys
import threading
import time
import traceback
from datetime import datetime
from fractions import Fraction
from importlib import metadata
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil
import yaml

from ..interfaces import data_api
from ..interfaces._common import PROJECT_ROOT, data_root, out_root
from ..interfaces.model_api import Classifier

ROUTES = ("cnn", "siftsvm")
AUGS = ("noaug", "aug")
TAGS = ("", "geo", "appear", "n30", "n50")
SEEDS = (101, 202, 303)
SCAN_SEED = 101
THREADS = 4
SCHEMA_VERSION = 2
RSS_INTERVAL_S = 0.1
REPRO_TOL = Fraction(1, 100)   # 3 次 test_acc 的极差超过它即判不可复现（精确的有理数 0.01）
REPEATS = 3
CONFIG_KEYS = ("route", "aug", "seed", "tag", "split_version")
MODEL_CLASSES = {
    "cnn": ("src.b_cnn.model", "CnnClassifier"),
    "siftsvm": ("src.c_siftsvm.model", "SiftSvmClassifier"),
}

# 以下是实现细节，不属于冻结项
_SCAN_TAGS = ("n30", "n50")
_MAIN_SPLIT_VERSION = "v1"
_HARDWARE = "cpu"
_LEGAL_COMBOS = frozenset(
    {
        ("noaug", ""),
        ("aug", ""),
        ("aug", "geo"),
        ("aug", "appear"),
        ("noaug", "n30"),
        ("noaug", "n50"),
    }
)
_LEGAL_COMBOS_TEXT = (
    'noaug+""、aug+""、aug+geo、aug+appear、noaug+n30、noaug+n50'
    "（扫描实验 n30 / n50 的 seed 固定为 101）"
)
_DEFAULT_CONFIG_NOTE = "# 桩冒烟自动生成的缺省配置（正式实验的配置由调用方预写）"
# 异常文本脱敏用：盘符绝对路径（含 repr 的 E:\\... 双反斜杠形式）与 UNC 路径 → 统一换掉
_WIN_ABS_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/][^\s\"'<>|，。；：）)]*")
_UNC_ABS_RE = re.compile(r"(?<![\\])\\\\[^\\/\s\"'<>,;|]+[\\/][^\\/\s\"'<>,;|]+[^\s\"'<>|]*")


# ---------------------------------------------------------------------------------------
# build_model：按 route 分派
# ---------------------------------------------------------------------------------------
def build_model(route: str, config: dict | None = None) -> Classifier:
    """route ∈ {'cnn', 'siftsvm'}；返回未训练的模型实例。
    config 为该次运行的配置字典（键见 docs/00 第 2.3 节），None 表示用路线默认值。
    config 原样传入构造函数（None 也照传，由路线模型类按路线默认值处理）。"""
    if route not in ROUTES:
        raise ValueError(f"route 必须是 {ROUTES} 之一，收到 {route!r}")
    module_name, class_name = MODEL_CLASSES[route]
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name or (exc.name and module_name.startswith(exc.name + ".")):
            raise ImportError(
                f"路线 {route} 的模型尚未交付（缺 模块 {module_name}）；评测器不回退到桩"
            ) from exc
        raise ImportError(
            f"路线 {route} 的模型模块 {module_name} 依赖缺失（{exc.name}）；评测器不回退到桩"
        ) from exc
    except ImportError as exc:
        raise ImportError(
            f"路线 {route} 的模型模块 {module_name} 导入失败（{exc}）；评测器不回退到桩"
        ) from exc
    cls = getattr(module, class_name, None)
    if cls is None:
        raise ImportError(
            f"路线 {route} 的模型尚未交付（缺 类 {module_name}.{class_name}）；评测器不回退到桩"
        )
    return cls(config)


# ---------------------------------------------------------------------------------------
# 入参与组合校验
# ---------------------------------------------------------------------------------------
def _validate_args(route: str, aug: str, tag: str, seed: int) -> None:
    if route not in ROUTES:
        raise ValueError(f"route 必须是 {ROUTES} 之一，收到 {route!r}")
    if aug not in AUGS:
        raise ValueError(f"aug 必须是 {AUGS} 之一，收到 {aug!r}；合法的 aug+tag 组合：{_LEGAL_COMBOS_TEXT}")
    if tag not in TAGS:
        raise ValueError(
            f"tag 必须是 {TAGS} 之一（主实验传空串），收到 {tag!r}；"
            f"合法的 aug+tag 组合：{_LEGAL_COMBOS_TEXT}"
        )
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or int(seed) not in SEEDS:
        raise ValueError(f"seed 必须是 {SEEDS} 之一的整数，收到 {seed!r}")
    if tag in _SCAN_TAGS and int(seed) != SCAN_SEED:
        raise ValueError(f"扫描实验（tag={tag}）的 seed 必须为 {SCAN_SEED}，收到 {seed!r}")
    if (aug, tag) not in _LEGAL_COMBOS:
        raise ValueError(
            f"aug 与 tag 的组合不合法：aug={aug!r} tag={tag!r}；合法组合：{_LEGAL_COMBOS_TEXT}"
        )


# ---------------------------------------------------------------------------------------
# 线程与随机源（docs/00 第 7 节）
# ---------------------------------------------------------------------------------------
def _import_torch():
    """延迟导入 torch：评测器自身不依赖它，取不到时 env 记 missing、种子少设一路，其余照常。"""
    try:
        return importlib.import_module("torch")
    except Exception:  # noqa: BLE001 - 缺 torch 只影响 env 串与种子，不让评测器崩掉
        return None


def _setup_threads():
    torch_mod = _import_torch()
    if torch_mod is not None:
        torch_mod.set_num_threads(THREADS)
        try:
            torch_mod.set_num_interop_threads(1)
        except RuntimeError:
            # 并行工作已开始后（例如同一进程里上一次 run_experiment 之后）再设会抛，属预期
            pass
    cv2.setNumThreads(THREADS)
    return torch_mod


def _seed_all(seed: int, torch_mod) -> None:
    """每次调用 fit 之前把全部随机源设成同一个 seed；不用时间戳、进程号。"""
    random.seed(seed)
    np.random.seed(seed)
    if torch_mod is not None:
        torch_mod.manual_seed(seed)
    cv2.setRNGSeed(seed)


def _dist_version(name: str) -> str:
    try:
        return metadata.version(name)
    except Exception:  # noqa: BLE001 - 环境串只做记录，取不到记 missing
        return "missing"


def _env_string(torch_mod) -> str:
    torch_version = "missing" if torch_mod is None else _dist_version("torch")
    return (
        f"torch={torch_version};cv2={getattr(cv2, '__version__', 'missing')};"
        f"numpy={np.__version__};sklearn={_dist_version('scikit-learn')}"
    )


# ---------------------------------------------------------------------------------------
# config：只校验、不回写；缺省自动生成仅用于桩冒烟
# ---------------------------------------------------------------------------------------
def _default_config_yaml(route: str, aug: str, seed: int, tag: str, split_version: str) -> str:
    """桩冒烟用的缺省配置：一行注释 + 五个必需键（与 stubs._default_config_yaml 同格式，此处自己写）。"""
    return (
        f"{_DEFAULT_CONFIG_NOTE}\n"
        f"route: {route}\n"
        f"aug: {aug}\n"
        f"seed: {seed}\n"
        f'tag: "{tag}"\n'
        f"split_version: {split_version}\n"
    )


def _write_default_config(
    root: Path, name: str, route: str, aug: str, seed: int, tag: str, split_version: str
) -> tuple[str, dict]:
    """自动生成 <out_root>/configs/{name}.yaml（仅桩冒烟），返回 (相对路径, 解析出的 dict)。"""
    config_rel = f"configs/{name}.yaml"
    path = root / config_rel
    if path.exists():
        # 同名文件若不是桩冒烟自动生成的（例如调用方手写的正式配置），绝不覆盖
        try:
            existing = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            existing = ""
        if not existing.startswith(_DEFAULT_CONFIG_NOTE):
            raise ValueError(
                f"未传 config_path 时只会自动生成桩冒烟用的缺省配置，但 {config_rel} 已存在且不是自动生成的；"
                f"正式实验请把它作为 config_path 传入（run_experiment 只校验、不回写）"
            )
    text = _default_config_yaml(route, aug, seed, tag, split_version)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return config_rel, yaml.safe_load(text)


def _resolve_config(config_path, root: Path) -> tuple[Path, str]:
    """config 文件必须存在，且（解析后）位于 <out_root>/configs/ 之下。

    返回 (绝对路径, 相对 out_root 的正斜杠路径)。
    """
    if not isinstance(config_path, (str, os.PathLike)):
        raise ValueError(
            f"config_path 必须是 configs/ 下 YAML 文件的路径（str），或 None；收到 {type(config_path).__name__}"
        )
    path = Path(config_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"config_path 不存在：{config_path}")
    resolved = path.resolve()
    root_resolved = root.resolve()
    configs_dir = (root / "configs").resolve()
    if not resolved.is_relative_to(configs_dir):
        raise ValueError(f"config_path 必须位于 <out_root>/configs/ 之下，收到：{path}")
    try:
        config_rel = resolved.relative_to(root_resolved).as_posix()
    except ValueError:
        # configs/ 本身是链接且指向输出根之外：指标里仍记它在 configs/ 下的名字
        config_rel = f"configs/{path.name}"
    return resolved, config_rel


def _read_config(path: Path, config_rel: str) -> dict:
    try:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ValueError(f"config {config_rel} 不是合法 YAML：{exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(
            f"config {config_rel} 顶层必须是字典（键值对），读出来是 {type(data).__name__}：{data!r}"
        )
    return data


def _check_config(
    cfg: dict,
    config_rel: str,
    route: str,
    aug: str,
    seed: int,
    tag: str,
    split_version: str,
) -> None:
    missing = [key for key in CONFIG_KEYS if key not in cfg]
    if missing:
        raise ValueError(f"config {config_rel} 缺少必需键 {missing}（五个必需键：{list(CONFIG_KEYS)}）")
    expected = (("route", route), ("aug", aug), ("tag", tag), ("split_version", split_version))
    for key, wanted in expected:  # route / aug / tag / split_version 按 str 比
        if str(cfg[key]) != wanted:
            raise ValueError(f"config {config_rel} 的 {key}={cfg[key]!r} 与入参不一致（应为 {wanted!r}）")
    raw_seed = cfg["seed"]  # seed 必须是整数（不能是小数、字符串、布尔值）且等于入参
    if isinstance(raw_seed, bool) or not isinstance(raw_seed, numbers.Integral):
        raise ValueError(
            f"config {config_rel} 的 seed={raw_seed!r} 必须是整数（不能是小数、字符串或布尔值）"
        )
    if int(raw_seed) != seed:
        raise ValueError(f"config {config_rel} 的 seed={cfg['seed']!r} 与入参 seed={seed} 不一致")


def _probe_is_stub(route: str, config: dict | None) -> bool:
    """只有 config_path 为空（桩冒烟）时才用：先确认这条路线当前的模型确实是桩；模型对象随即丢弃。

    config_path 已给出时不探测——正式运行的 is_stub 取实际重复运行用到的模型对象（不为此多造一个模型）。
    """
    return bool(getattr(build_model(route, config), "is_stub", False))


# ---------------------------------------------------------------------------------------
# 数据来源（docs/01 第 2.4 节）
# ---------------------------------------------------------------------------------------
def _load_datasets(aug: str, tag: str, n: int | None) -> tuple[list, list, list, list]:
    """返回 (train, val, test, train_orig)。n 为扫描档位的每类张数（n30 / n50），主实验为 None。"""
    if aug == "noaug":
        train = data_api.load_train("none") if n is None else data_api.load_train("none", n_per_class=n)
    elif tag == "":
        train = data_api.load_train("both")
    else:
        train = data_api.load_train(tag)  # geo / appear
    if n is None:
        val, test = data_api.load_split("val"), data_api.load_split("test")
    else:
        # n50 的测试集比主划分少 50 张：扫描档位必须取扫描清单里的验证 / 测试集，否则训练 / 测试重叠
        val, test = data_api.load_split("val", n), data_api.load_split("test", n)
    train_orig = data_api.load_split("train", n)  # 训练原图：train_acc 的口径
    for label, samples in (
        ("train", train),
        ("val", val),
        ("test", test),
        ("train（训练原图）", train_orig),
    ):
        if not samples:
            raise ValueError(
                f"{label} 样本列表为空，无法评测（aug={aug!r} tag={tag!r} n_per_class={n!r}）"
            )
    return train, val, test, train_orig


# ---------------------------------------------------------------------------------------
# 预测结果与准确率
# ---------------------------------------------------------------------------------------
def _as_labels(preds: Any, expected: int, where: str) -> list[int]:
    """predict 的返回值必须是定长序列：长度等于样本数、每个元素可转成 int（标签索引）。"""
    try:
        got = len(preds)
    except TypeError:
        raise ValueError(
            f"{where} 返回的预测必须是长度等于样本数的序列（list[int]），收到 {type(preds).__name__}"
        ) from None
    if got != expected:
        raise ValueError(f"{where} 返回的预测数量 {got} 与样本数 {expected} 不一致")
    labels: list[int] = []
    for index, pred in enumerate(preds):
        if isinstance(pred, numbers.Real) and not isinstance(pred, numbers.Integral):
            if not float(pred).is_integer():
                raise ValueError(f"{where} 返回的第 {index} 个预测不是整数标签：{pred!r}")
        try:
            labels.append(int(pred))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{where} 返回的第 {index} 个预测无法转成 int：{pred!r}") from exc
    return labels


def _count_correct(labels: list[int], samples) -> int:
    return sum(1 for label, sample in zip(labels, samples) if label == sample.label)


def _accuracy_spread(corrects: list[int], n: int) -> Fraction:
    """3 次 test_acc 的极差 max − min，用「预测正确的张数 / 测试张数」的精确有理数表示。

    直接拿浮点准确率相减会有 0.92 − 0.91 = 0.01000…09 > 0.01 的误判，恰好等于阈值的差异会被错判为超标。
    """
    return Fraction(max(corrects), n) - Fraction(min(corrects), n)


def _predict_untimed(model, samples, where: str) -> tuple[int, float]:
    """不计时的一次 predict：返回 (预测正确的张数, 准确率)。"""
    labels = _as_labels(model.predict(list(samples)), len(samples), where)
    correct = _count_correct(labels, samples)
    return correct, correct / len(samples)


def _read_meta(model) -> tuple[Any, Any]:
    """params / epochs 取自第 1 次重复的模型对象的属性；模型没暴露就是 None（JSON 里为 null）。

    docs/01 第 2.2 节：两者都必须是 int（numpy 的整数类型转成 int 落盘）。不是整数就在第 1 次重复后
    立刻报错，免得跑完 3 次训练才在写 JSON 时失败。
    """
    values = []
    for key in ("params", "epochs"):
        value = getattr(model, key, None)
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, numbers.Integral):
                raise TypeError(
                    f"模型对象的 {key} 必须是 int（或不提供），收到 {type(value).__name__}：{value!r}"
                )
            value = int(value)
        values.append(value)
    return values[0], values[1]


# ---------------------------------------------------------------------------------------
# 内存采样与计时
# ---------------------------------------------------------------------------------------
class _RssSampler(threading.Thread):
    """后台按固定间隔采样本进程 RSS 的线程，只记峰值（字节）。

    start() 先同步采一次再起线程；stop() 置停止事件、等线程退出后再采一次——
    首尾各一次，很短的阶段（例如桩模型的 fit / predict）也不会漏采。
    """

    def __init__(self, interval: float = RSS_INTERVAL_S) -> None:
        super().__init__(name="fruit17-rss-sampler", daemon=True)
        self._interval = interval
        self._stop_event = threading.Event()
        self._launched = False
        self._process: psutil.Process | None = None
        self.peak_bytes = 0

    def _sample(self) -> None:
        assert self._process is not None
        rss = self._process.memory_info().rss
        if rss > self.peak_bytes:
            self.peak_bytes = rss

    def start(self) -> None:
        self._process = psutil.Process()
        self._sample()  # 启动时采一次
        super().start()
        self._launched = True

    def run(self) -> None:
        while not self._stop_event.wait(self._interval):
            try:
                self._sample()
            except psutil.Error:
                continue  # 单次采样失败不影响后续采样

    def stop(self) -> int:
        self._stop_event.set()
        if self._launched:
            self.join()
        if self._process is not None:
            self._sample()  # 停止时再采一次
        return self.peak_bytes


def _time_fit(model, train: list, val: list, seed: int, torch_mod) -> tuple[float, int]:
    """fit 的 wall-clock（秒）与训练阶段的 RSS 峰值（字节）。模型构造在外面，不计时。"""
    _seed_all(seed, torch_mod)
    sampler = _RssSampler()
    try:
        sampler.start()
        t0 = time.perf_counter()
        model.fit(train, val, seed)
        t1 = time.perf_counter()
    finally:
        peak = sampler.stop()  # 采样线程必须停掉
    return t1 - t0, peak


def _time_predict(model, samples: list) -> tuple[float, int, Any]:
    """predict 的 wall-clock（秒，含特征提取）、推理阶段的 RSS 峰值（字节）与原始返回值。"""
    sampler = _RssSampler()
    try:
        sampler.start()
        t0 = time.perf_counter()
        preds = model.predict(samples)
        t1 = time.perf_counter()
    finally:
        peak = sampler.stop()  # 采样线程必须停掉
    return t1 - t0, peak, preds


@dataclasses.dataclass
class _Repeat:
    train_time_s: float
    infer_ms_per_img: float
    peak_train_mb: float
    peak_infer_mb: float
    test_correct: int
    test_acc: float
    val_acc: float | None = None
    train_acc_orig: float | None = None
    train_acc_fitset: float | None = None


# ---------------------------------------------------------------------------------------
# 日志
# ---------------------------------------------------------------------------------------
class _Tee:
    """同时写日志文件与控制台的流替身（配合 contextlib.redirect_stdout / redirect_stderr）。

    顺序固定为先写日志、再写控制台：日志写失败照常抛出；控制台写失败只忽略——保证日志必须写成功。
    控制台编码（如 gbk / cp1252）编不了某些字符时，把编不了的字符换成 ? 再写一次，整行不至于丢失。
    """

    def __init__(self, console, log) -> None:
        self._console = console
        self._log = log

    def _write_console(self, s: str) -> None:
        try:
            self._console.write(s)
            return
        except UnicodeEncodeError:
            pass
        except Exception:  # noqa: BLE001 - 控制台写失败只忽略
            return
        try:
            encoding = self._console.encoding or "utf-8"
            self._console.write(s.encode(encoding, "replace").decode(encoding, "replace"))
        except Exception:  # noqa: BLE001 - 重写仍失败也只忽略
            pass

    def write(self, s: str) -> int:
        self._log.write(s)
        self._log.flush()
        self._write_console(s)
        return len(s)

    def flush(self) -> None:
        self._log.flush()
        try:
            self._console.flush()
        except Exception:  # noqa: BLE001 - 控制台刷新失败只忽略
            pass

    def isatty(self) -> bool:
        try:
            return bool(self._console.isatty())
        except Exception:  # noqa: BLE001
            return False

    def fileno(self) -> int:
        return self._console.fileno()

    @property
    def encoding(self) -> str:
        return getattr(self._console, "encoding", None) or "utf-8"

    @property
    def errors(self) -> str:
        return getattr(self._console, "errors", None) or "replace"

    @property
    def writable(self) -> bool:
        return True

    @property
    def closed(self) -> bool:
        return False


class _LogStream:
    """日志句柄的薄封装：记住是否停在一行的开头，让 [eval] 行总是另起一行。

    模型经 tee 写进日志的输出可能停在半行（进度条式、不以换行结尾的 print），
    不处理的话下一条 [eval] 行会粘在它后面。
    """

    def __init__(self, handle, at_line_start: bool = True) -> None:
        self._handle = handle
        self.at_line_start = at_line_start

    def write(self, s: str) -> None:
        self._handle.write(s)
        if s:
            self.at_line_start = s.endswith("\n")

    def flush(self) -> None:
        self._handle.flush()


def _ends_mid_line(path: Path) -> bool:
    """已有日志的最后一个字节不是换行（例如上一次运行被硬中断）：这次写入要先补一个换行。"""
    try:
        size = path.stat().st_size
    except OSError:
        return False
    if size == 0:
        return False
    with path.open("rb") as f:
        f.seek(-1, os.SEEK_END)
        return f.read(1) != b"\n"


def _log(log: _LogStream, text: str) -> None:
    """往日志写 [eval] 结构化行（多行文本逐行加前缀）并立刻 flush。"""
    if not log.at_line_start:
        log.write("\n")
    for line in text.rstrip("\n").split("\n"):
        log.write("[eval]" + (f" {line}" if line else "") + "\n")
    log.flush()


def _scrub_paths(text: str) -> str:
    """把异常文本与 traceback 里的本机绝对路径换掉——日志是产物，不写本机路径。

    1. 已知的三个根（项目根、输出根、数据根）→ <project> / <out_root> / <data_root>
       （大小写、斜杠方向不敏感）
    2. traceback 里其余的 `File "..."` 绝对路径 → 只保留最后两级，前缀 <ext>
    3. 其余盘符绝对路径（含 repr 的 E:\\\\... 双反斜杠形式）与 UNC 路径（\\\\server\\share\\...）→ <abs_path>
       （路径里带空格时只能清到第一个空白前，残留片段不再是绝对路径）
    """
    known_roots = ((PROJECT_ROOT, "<project>"), (out_root(), "<out_root>"), (data_root(), "<data_root>"))
    for base, placeholder in known_roots:
        pattern = re.escape(str(base)).replace(re.escape(os.sep), "[\\\\/]")
        if pattern:
            text = re.sub(pattern, placeholder, text, flags=re.IGNORECASE)

    def _shorten(match: re.Match) -> str:
        parts = re.split(r"[\\/]", match.group(1))
        return "<ext>/" + "/".join(parts[-2:])

    text = re.sub(r'(?<=File ")((?:[A-Za-z]:)?[\\/][^"]*)(?=")', _shorten, text)
    text = _WIN_ABS_RE.sub("<abs_path>", text)
    return _UNC_ABS_RE.sub("<abs_path>", text)


def _write_json(path: Path, payload: dict) -> None:
    """UTF-8、LF、缩进 2、末尾换行；先写临时文件再替换，避免留下写了一半的指标文件。"""
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def _run_repeats(
    route: str,
    cfg: dict,
    train: list,
    val: list,
    test: list,
    train_orig: list,
    seed: int,
    torch_mod,
    log: _LogStream,
    want_fitset: bool,
) -> tuple[list, list, Any, Any]:
    """重复 REPEATS 次：每次新建模型，fit 计时 → predict(test) 计时；第 1 次另算不计时的准确率。

    want_fitset=True（aug 组）时第 1 次另算「传给 fit 的全部训练样本」上的准确率（只进日志）；noaug 组不算。
    每次重复的模型用完即释放（不保留引用，只记下 is_stub 标志），下一轮的 RSS 峰值不会被上一轮的模型垫高。
    返回 (每次重复的记录, 每次重复模型的 is_stub 标志, params, epochs)；params / epochs 取自第 1 次重复的模型。
    """
    repeats: list[_Repeat] = []
    stub_flags: list[bool] = []
    params = epochs = None
    for index in range(REPEATS):
        model = build_model(route, copy.deepcopy(cfg))  # 每次新建模型；构造不计时
        try:
            # 传给 fit 的是列表副本：模型若原地打乱，下一次重复仍从固定顺序开始
            train_time_s, peak_train = _time_fit(model, list(train), list(val), seed, torch_mod)
            infer_s, peak_infer, raw_preds = _time_predict(model, list(test))
            preds = _as_labels(raw_preds, len(test), "predict(test)")
            test_correct = _count_correct(preds, test)
            test_acc = test_correct / len(test)
            peak_train_mb, peak_infer_mb = peak_train / 2**20, peak_infer / 2**20
            infer_ms_per_img = infer_s / len(test) * 1000
            line = (
                f"repeat {index + 1}/{REPEATS} train_time_s={train_time_s} "
                f"infer_ms_per_img={infer_ms_per_img} peak_train_mb={peak_train_mb} "
                f"peak_infer_mb={peak_infer_mb} test_acc={test_acc}"
            )
            extra: dict[str, float] = {}
            if index == 0:
                # 只有第 1 次重复算这些，都不计时；fitset 只对 aug 组算（docs/02 第 1 节）
                _, val_acc = _predict_untimed(model, val, "predict(val)")
                _, train_acc_orig = _predict_untimed(model, train_orig, "predict(train_orig)")
                extra = {"val_acc": val_acc, "train_acc_orig": train_acc_orig}
                line += f" val_acc={val_acc} train_acc_orig={train_acc_orig}"
                if want_fitset:
                    _, train_acc_fitset = _predict_untimed(model, train, "predict(train_fitset)")
                    extra["train_acc_fitset"] = train_acc_fitset
                    line += f" train_acc_fitset={train_acc_fitset}"
                params, epochs = _read_meta(model)
            _log(log, line)
            repeats.append(
                _Repeat(
                    train_time_s=train_time_s,
                    infer_ms_per_img=infer_ms_per_img,
                    peak_train_mb=peak_train_mb,
                    peak_infer_mb=peak_infer_mb,
                    test_correct=test_correct,
                    test_acc=test_acc,
                    **extra,
                )
            )
            stub_flags.append(bool(getattr(model, "is_stub", False)))
        finally:
            del model  # 用完即释放：不保留旧模型，免得上一次的内存计入下一轮的 RSS 峰值
    return repeats, stub_flags, params, epochs


# ---------------------------------------------------------------------------------------
# run_experiment
# ---------------------------------------------------------------------------------------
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
    run_experiment 只校验、不回写 config；缺省自动生成仅用于桩冒烟——
    config_path 为空且模型不是桩（is_stub 不为 True）时直接报错。
    3 次 test_acc 的差异 > 0.01 时不抛异常：指标文件与日志照常写出，
    日志记一行 REPRO_FAIL 并向 stderr 警告；是否可复现由 D 在 G3 判定。"""
    _validate_args(route, aug, tag, seed)
    seed = int(seed)
    torch_mod = _setup_threads()
    scan = tag in _SCAN_TAGS
    n: int | None = int(tag[1:]) if scan else None
    split_version = tag if scan else _MAIN_SPLIT_VERSION
    name = f"{route}_{aug}_s{seed}" + (f"_{tag}" if tag else "")
    root = out_root()

    # ---- 预检（失败直接抛出，不建日志、不写指标）----
    if config_path is None:
        # 缺省自动生成仅用于桩冒烟：先确认这条路线当前的模型确实是桩
        is_stub_hint: bool | None = _probe_is_stub(route, None)
        if not is_stub_hint:
            raise ValueError(
                f"未传 config_path，但路线 {route} 当前的模型不是桩：正式实验必须由调用方预写 "
                f"configs/{name}.yaml 并作为 config_path 传入（run_experiment 只校验、不回写）；"
                f"缺省自动生成仅用于桩冒烟"
            )
        config_rel, cfg = _write_default_config(root, name, route, aug, seed, tag, split_version)
    else:
        config_file, config_rel = _resolve_config(config_path, root)
        cfg = _read_config(config_file, config_rel)
        _check_config(cfg, config_rel, route, aug, seed, tag, split_version)
        is_stub_hint = None  # 不再额外构造探针模型：is_stub 取实际重复运行用到的模型对象
    train, val, test, train_orig = _load_datasets(aug, tag, n)

    # ---- 运行（日志只追加）----
    metrics_rel = f"results/metrics/{name}.json"
    log_rel = f"logs/{name}.log"
    metrics_path, log_path = root / metrics_rel, root / log_rel
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = _env_string(torch_mod)

    with log_path.open("a", encoding="utf-8", newline="\n", errors="backslashreplace") as handle:
        log = _LogStream(handle, at_line_start=not _ends_mid_line(log_path))
        started = datetime.now().astimezone()
        clock_start = time.perf_counter()
        _log(
            log,
            f'{started.isoformat(timespec="seconds")} START name={name} route={route} aug={aug} '
            f'tag="{tag}" seed={seed} split_version={split_version} config={config_rel} '
            f"is_stub={'pending' if is_stub_hint is None else str(is_stub_hint).lower()}",
        )
        _log(log, f"n_train={len(train)} n_val={len(val)} n_test={len(test)}")
        _log(log, f"env={env} threads={THREADS}")
        status = "error"
        try:
            # 整个运行期间（START 之后到 END）把 stdout / stderr 换成 tee：
            # 模型的打印与评测器自己的警告都同时进控制台与日志
            with (
                contextlib.redirect_stdout(_Tee(sys.stdout, log)),
                contextlib.redirect_stderr(_Tee(sys.stderr, log)),
            ):
                repeats, stub_flags, params, epochs = _run_repeats(
                    route, cfg, train, val, test, train_orig, seed, torch_mod, log,
                    want_fitset=(aug == "aug"),
                )
                is_stub = any(stub_flags)

                first = repeats[0]
                train_time_s = statistics.median([r.train_time_s for r in repeats])
                infer_ms_per_img = statistics.median([r.infer_ms_per_img for r in repeats])
                peak_rss_mb = statistics.median([max(r.peak_train_mb, r.peak_infer_mb) for r in repeats])
                _log(
                    log,
                    f"median train_time_s={train_time_s} infer_ms_per_img={infer_ms_per_img} "
                    f"peak_rss_mb={peak_rss_mb} is_stub={str(is_stub).lower()}",
                )

                # 可复现性：3 次 test_acc 的极差 > REPRO_TOL 只告警（stderr + 日志），不中断
                spread = _accuracy_spread([r.test_correct for r in repeats], len(test))
                verdict = "REPRO_FAIL" if spread > REPRO_TOL else "REPRO_OK"
                test_accs = [r.test_acc for r in repeats]
                _log(
                    log,
                    f"{verdict} spread={float(spread)} "
                    f"test_acc=[{', '.join(repr(a) for a in test_accs)}]",
                )
                if verdict == "REPRO_FAIL":
                    print(
                        f"[eval] WARNING 3 次 test_acc 的极差 {float(spread)} 超过 {float(REPRO_TOL)}"
                        f"（判不可复现）；指标文件照常写出：{metrics_rel}",
                        file=sys.stderr,
                    )

                _log(log, f"params={params} epochs={epochs}")
                metrics = {
                    "schema_version": SCHEMA_VERSION,
                    "route": route,
                    "aug": aug,
                    "tag": tag,
                    "seed": seed,
                    "split_version": split_version,
                    "config": config_rel,
                    "env": env,
                    "is_stub": is_stub,
                    "n_train": len(train),
                    "n_val": len(val),
                    "n_test": len(test),
                    "train_acc": first.train_acc_orig,
                    "val_acc": first.val_acc,
                    "test_acc": first.test_acc,
                    "train_time_s": train_time_s,
                    "infer_ms_per_img": infer_ms_per_img,
                    "peak_rss_mb": peak_rss_mb,
                    "params": params,
                    "epochs": epochs,
                    "hardware": _HARDWARE,
                    "threads": THREADS,
                    "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
                }
                _write_json(metrics_path, metrics)
                status = "ok"
                _log(log, f"metrics={metrics_rel} log={log_rel}")
                return metrics
        except BaseException as exc:
            _log(log, f"ERROR {type(exc).__name__}: {_scrub_paths(str(exc))}")
            _log(log, _scrub_paths(traceback.format_exc()))
            raise
        finally:
            ended = datetime.now().astimezone()
            _log(
                log,
                f'{ended.isoformat(timespec="seconds")} END status={status} '
                f"total_time_s={time.perf_counter() - clock_start}",
            )
