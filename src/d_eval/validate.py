"""角色 D 的指标文件校验（G3 的静态部分 + 22 个指标完整性）。

用法（在项目根目录、用 D 自己的环境运行）：

    python -m src.d_eval.validate
    python -m src.d_eval.validate --allow-incomplete   # 备料期：只验已有指标是否自洽

正式收口时用不带参数的第一条命令：要求 22 个正式指标全部齐全、没有错误。
本模块只读，不写任何业务文件。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import numbers
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from .schema import (
    ACCURACY_FIELDS,
    HARDWARE,
    NONNEGATIVE_TIME_MEMORY_FIELDS,
    REQUIRED_FIELDS,
    SCHEMA_VERSION,
    SPECS,
    SPECS_BY_NAME,
    THREADS,
    MetricSpec,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_KEYS = ("torch", "cv2", "numpy", "sklearn")
REPRO_TOL = 0.01


@dataclass(frozen=True)
class Issue:
    level: str  # error | warning
    code: str
    where: str
    message: str


@dataclass
class ValidationReport:
    project_root: Path
    require_complete: bool = True
    expected: int = len(SPECS)
    official: dict[str, dict[str, Any]] = field(default_factory=dict)
    stubs: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def complete(self) -> bool:
        return len(self.official) == self.expected and not self.missing


def _add(
    issues: list[Issue], level: str, code: str, where: str, message: str
) -> None:
    issues.append(Issue(level=level, code=code, where=where, message=message))


def _is_int(value: Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _close(a: Any, b: Any, *, rel_tol: float = 1e-9, abs_tol: float = 1e-9) -> bool:
    """比较两个数值；日志里读出来的是字符串，也允许转 float 后比较。"""

    try:
        left = float(a)
        right = float(b)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(left) and math.isfinite(right)):
        return False
    return math.isclose(left, right, rel_tol=rel_tol, abs_tol=abs_tol)


# ---------------------------------------------------------------------------------------
# 预期样本数：从冻结清单读出，避免把 200/150/96 等数字散落在校验代码里
# ---------------------------------------------------------------------------------------


def _read_counts(
    path: Path, *, label: str, required_parts: tuple[str, ...] = ("train", "val", "test")
) -> tuple[Counter[str] | None, list[Issue]]:
    issues: list[Issue] = []
    if not path.is_file():
        _add(issues, "error", "SPLIT_MISSING", label, f"找不到冻结清单：{path}")
        return None, issues
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = set(reader.fieldnames or [])
            needed = {"relpath", "label", "split"}
            if not needed.issubset(fields):
                _add(
                    issues,
                    "error",
                    "SPLIT_COLUMNS",
                    label,
                    f"缺列 {sorted(needed - fields)}，实际表头 {reader.fieldnames}",
                )
                return None, issues
            counts = Counter(row["split"] for row in reader)
    except (OSError, UnicodeError, csv.Error) as exc:
        _add(issues, "error", "SPLIT_UNREADABLE", label, str(exc))
        return None, issues
    if not counts:
        _add(issues, "error", "SPLIT_EMPTY", label, "清单没有任何数据行")
        return None, issues
    missing_parts = [part for part in required_parts if counts.get(part, 0) <= 0]
    if missing_parts:
        _add(issues, "error", "SPLIT_PARTS", label, f"缺划分：{missing_parts}；实际 {dict(counts)}")
    return counts, issues


def _read_aug_counts(
    path: Path, *, label: str
) -> tuple[int | None, list[Issue]]:
    issues: list[Issue] = []
    counts, issues = _read_counts(path, label=label, required_parts=("train",))
    if counts is None:
        return None, issues
    if counts.get("train", 0) <= 0:
        _add(issues, "error", "AUG_TRAIN_EMPTY", label, "增强清单没有 train 行")
        return None, issues
    non_train = {k: v for k, v in counts.items() if k != "train"}
    if non_train:
        _add(
            issues,
            "error",
            "AUG_NON_TRAIN",
            label,
            f"增强清单只应有 train 行，实际还有 {non_train}",
        )
    return int(counts["train"]), issues


def expected_sample_counts(
    project_root: str | Path,
) -> tuple[dict[str, tuple[int, int, int]], list[Issue]]:
    """按 data/splits 与 data/augmented/{both,geo,appear}_v1.csv 推算每个指标应有的样本数。

    返回 ``{指标名: (n_train, n_val, n_test)}`` 与清单读取产生的 issues。
    n40 不单独产出指标；它引用主实验 noaug_s101，因此不在本表里。
    """

    root = Path(project_root)
    issues: list[Issue] = []
    split_counts: dict[str, Counter[str] | None] = {}
    for version in ("v1", "n30", "n50"):
        filename = "split_v1.csv" if version == "v1" else f"split_{version}_v1.csv"
        label = f"data/splits/{filename}"
        counts, sub = _read_counts(root / label, label=label)
        issues.extend(sub)
        split_counts[version] = counts

    aug_counts: dict[str, int | None] = {}
    for strategy in ("both", "geo", "appear"):
        label = f"data/augmented/{strategy}_v1.csv"
        count, sub = _read_aug_counts(root / label, label=label)
        issues.extend(sub)
        aug_counts[strategy] = count

    if any(v is None for v in split_counts.values()) or any(
        v is None for v in aug_counts.values()
    ):
        return {}, issues

    main = split_counts["v1"]
    assert main is not None
    main_train, main_val, main_test = (
        int(main["train"]),
        int(main["val"]),
        int(main["test"]),
    )
    expected: dict[str, tuple[int, int, int]] = {}
    for spec in SPECS:
        if spec.family == "scan":
            counts = split_counts[spec.tag]
            assert counts is not None
            expected[spec.name] = (
                int(counts["train"]),
                int(counts["val"]),
                int(counts["test"]),
            )
            continue
        if spec.aug == "aug":
            strategy = spec.tag if spec.tag in ("geo", "appear") else "both"
            augmented = aug_counts[strategy]
            assert augmented is not None
            expected[spec.name] = (main_train + augmented, main_val, main_test)
        else:
            expected[spec.name] = (main_train, main_val, main_test)
    return expected, issues


# ---------------------------------------------------------------------------------------
# 单个指标的字段 / config / 日志校验
# ---------------------------------------------------------------------------------------


def _parse_env(value: Any) -> tuple[dict[str, str] | None, str | None]:
    if not isinstance(value, str) or not value.strip():
        return None, "env 必须是非空字符串"
    parsed: dict[str, str] = {}
    for item in value.split(";"):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            return None, f"env 片段不是 key=value：{item!r}"
        key, raw = item.split("=", 1)
        key = key.strip()
        if not key or key in parsed:
            return None, f"env 键为空或重复：{key!r}"
        parsed[key] = raw.strip()
    missing = [k for k in ENV_KEYS if k not in parsed or not parsed[k]]
    if missing:
        return None, f"env 缺字段 {missing}：{value!r}"
    bad = {k: parsed[k] for k in ENV_KEYS if parsed[k].lower() == "missing"}
    if bad:
        return None, f"env 中记录了 missing：{bad}"
    return parsed, None


def _check_fields(
    spec: MetricSpec,
    metric: dict[str, Any],
    expected_counts: dict[str, tuple[int, int, int]],
) -> list[Issue]:
    where = f"results/metrics/{spec.filename}"
    issues: list[Issue] = []

    def err(code: str, message: str) -> None:
        _add(issues, "error", code, where, message)

    def warn(code: str, message: str) -> None:
        _add(issues, "warning", code, where, message)

    missing_fields = [key for key in REQUIRED_FIELDS if key not in metric]
    if missing_fields:
        err("SCHEMA_MISSING_FIELD", f"缺必填字段 {missing_fields}")
    extra_fields = sorted(set(metric) - set(REQUIRED_FIELDS))
    if extra_fields:
        warn("SCHEMA_EXTRA_FIELD", f"出现 schema 之外的字段 {extra_fields}")

    if "schema_version" in metric and (
        not _is_int(metric.get("schema_version")) or int(metric["schema_version"]) != SCHEMA_VERSION
    ):
        err("SCHEMA_VERSION", f"schema_version={metric.get('schema_version')!r}，应为 {SCHEMA_VERSION}")

    for key, want in (
        ("route", spec.route),
        ("aug", spec.aug),
        ("tag", spec.tag),
        ("split_version", spec.split_version),
    ):
        if key in metric and metric.get(key) != want:
            err("FIELD_MISMATCH", f"{key}={metric.get(key)!r}，按文件名应为 {want!r}")
    if "seed" in metric:
        if not _is_int(metric.get("seed")) or int(metric["seed"]) != spec.seed:
            err("FIELD_MISMATCH", f"seed={metric.get('seed')!r}，按文件名应为 {spec.seed}")
    if metric.get("is_stub") is not False:
        err("NOT_OFFICIAL", f"is_stub={metric.get('is_stub')!r}，正式指标必须为 false")
    if metric.get("hardware") != HARDWARE:
        err("HARDWARE", f"hardware={metric.get('hardware')!r}，应为 {HARDWARE!r}")
    if not _is_int(metric.get("threads")) or int(metric.get("threads", -1)) != THREADS:
        err("THREADS", f"threads={metric.get('threads')!r}，应为 {THREADS}")

    expected_n = expected_counts.get(spec.name)
    for key, wanted in zip(("n_train", "n_val", "n_test"), (expected_n or ())):
        actual = metric.get(key)
        if not _is_int(actual) or int(actual) != int(wanted):
            err("SAMPLE_COUNT", f"{key}={actual!r}，按冻结清单应为 {wanted}")
    if expected_n is None:
        # 清单读取失败时 already 有 error，不把没有预期值误报成通过。
        err("SAMPLE_COUNT_UNKNOWN", "无法从 data/splits、data/augmented 推得预期样本数")

    for key in ACCURACY_FIELDS:
        value = metric.get(key)
        if not _is_number(value) or not 0.0 <= float(value) <= 1.0:
            err("ACCURACY_RANGE", f"{key}={value!r} 不是 [0,1] 内的有限数值")
    for key in NONNEGATIVE_TIME_MEMORY_FIELDS:
        value = metric.get(key)
        if not _is_number(value) or float(value) < 0.0:
            err("NONNEGATIVE_FIELD", f"{key}={value!r} 应为非负有限数值")

    for key in ("params", "epochs"):
        value = metric.get(key)
        if value is None:
            warn("META_NULL", f"{key}=null（docs/01 要求路线模型暴露 int；请确认）")
        elif not _is_int(value) or int(value) < 0:
            err("META_TYPE", f"{key}={value!r} 应为非负 int 或 null")
    if spec.route == "siftsvm" and _is_int(metric.get("epochs")) and int(metric["epochs"]) != 0:
        err("SIFTSVM_EPOCHS", f"siftsvm 的 epochs 应为 0，实际 {metric['epochs']!r}")

    timestamp = metric.get("timestamp")
    if not isinstance(timestamp, str):
        err("TIMESTAMP", f"timestamp={timestamp!r} 不是 ISO 8601 字符串")
    else:
        try:
            parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                warn("TIMESTAMP_NAIVE", f"timestamp={timestamp!r} 没有时区")
        except ValueError:
            err("TIMESTAMP", f"timestamp={timestamp!r} 不能按 ISO 8601 解析")

    # config 路径与快照形状
    config_value = metric.get("config")
    expected_config = spec.config_relpath
    if not isinstance(config_value, str) or config_value != expected_config:
        err("CONFIG_PATH", f"config={config_value!r}，按命名应为 {expected_config!r}")
    # 真实的 config 读取/比对在 _check_config（需要 root）。
    return issues


def _check_config(
    root: Path, spec: MetricSpec, metric: dict[str, Any]
) -> list[Issue]:
    where = f"configs/{spec.name}.yaml"
    issues: list[Issue] = []

    def err(code: str, message: str) -> None:
        _add(issues, "error", code, where, message)

    config_value = metric.get("config")
    if config_value != spec.config_relpath:
        # 已在 _check_fields 报过，config 路径不对就不去读一个不受控的文件。
        return issues
    path = root / spec.config_relpath
    if not path.is_file():
        err("CONFIG_MISSING", f"config 文件不存在：{spec.config_relpath}")
        return issues
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        err("CONFIG_UNREADABLE", f"config 无法按 YAML 读取：{exc}")
        return issues
    if not isinstance(cfg, dict):
        err("CONFIG_NOT_MAPPING", f"config 顶层应为字典，实际 {type(cfg).__name__}")
        return issues

    required = ("route", "aug", "seed", "tag", "split_version")
    missing = [key for key in required if key not in cfg]
    if missing:
        err("CONFIG_MISSING_KEY", f"config 缺必需键 {missing}")
    for key, want in (
        ("route", spec.route),
        ("aug", spec.aug),
        ("tag", spec.tag),
        ("split_version", spec.split_version),
    ):
        if key in cfg and str(cfg.get(key)) != want:
            err("CONFIG_MISMATCH", f"config {key}={cfg.get(key)!r} 与指标应为的 {want!r} 不一致")
    raw_seed = cfg.get("seed")
    if "seed" in cfg:
        if not _is_int(raw_seed) or int(raw_seed) != spec.seed:
            err("CONFIG_SEED", f"config seed={raw_seed!r} 应为整数 {spec.seed}")
    return issues


def _parse_kv_pairs(line: str) -> dict[str, str]:
    """解析 ``key=value`` 或 ``key="a b"`` 的日志片段。"""

    pairs: dict[str, str] = {}
    for match in re.finditer(r'([A-Za-z_][A-Za-z0-9_]*)=("(?:[^"\\]|\\.)*"|\S+)', line):
        key, raw = match.group(1), match.group(2)
        if raw.startswith('"') and raw.endswith('"'):
            raw = raw[1:-1].replace('\\"', '"')
        pairs[key] = raw
    return pairs


_START_RE = re.compile(
    r'^\[eval\] (?P<ts>\S+) START name=(?P<name>\S+) route=(?P<route>\S+) '
    r'aug=(?P<aug>\S+) tag="(?P<tag>[^"]*)" seed=(?P<seed>\d+) '
    r'split_version=(?P<split_version>\S+) config=(?P<config>\S+) is_stub=(?P<is_stub>\S+)$'
)
_REPEAT_RE = re.compile(r'^\[eval\] repeat (?P<idx>\d+)/(?P<total>\d+) (?P<rest>.+)$')
_MEDIAN_RE = re.compile(
    r'^\[eval\] median train_time_s=(?P<train>\S+) infer_ms_per_img=(?P<infer>\S+) '
    r'peak_rss_mb=(?P<rss>\S+) is_stub=(?P<is_stub>true|false)$'
)
_REPRO_RE = re.compile(
    r'^\[eval\] (?P<verdict>REPRO_OK|REPRO_FAIL) spread=(?P<spread>\S+) '
    r'test_acc=\[(?P<accs>[^\]]*)\]$'
)
_END_RE = re.compile(r'^\[eval\] (?P<ts>\S+) END status=(?P<status>\S+) total_time_s=(?P<total>\S+)$')
_COUNTS_RE = re.compile(r'^\[eval\] n_train=(?P<train>\d+) n_val=(?P<val>\d+) n_test=(?P<test>\d+)$')
_ENV_RE = re.compile(r'^\[eval\] env=(?P<env>.*) threads=(?P<threads>\d+)$')
_META_RE = re.compile(r'^\[eval\] params=(?P<params>\S+) epochs=(?P<epochs>\S+)$')


def _check_log(
    root: Path,
    spec: MetricSpec,
    metric: dict[str, Any],
) -> list[Issue]:
    where = f"logs/{spec.name}.log"
    issues: list[Issue] = []

    def err(code: str, message: str) -> None:
        _add(issues, "error", code, where, message)

    def warn(code: str, message: str) -> None:
        _add(issues, "warning", code, where, message)

    path = root / "logs" / f"{spec.name}.log"
    if not path.is_file():
        err("LOG_MISSING", "找不到对应运行日志")
        return issues
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        err("LOG_UNREADABLE", str(exc))
        return issues

    starts: list[int] = []
    for index, line in enumerate(lines):
        if _START_RE.match(line):
            starts.append(index)
    if not starts:
        err("LOG_NO_START", "日志里没有找到 [eval] START 区块")
        return issues
    start_idx = starts[-1]
    block = lines[start_idx:]
    start_match = _START_RE.match(block[0])
    assert start_match is not None
    start = start_match.groupdict()

    expected_start = {
        "name": spec.name,
        "route": spec.route,
        "aug": spec.aug,
        "tag": spec.tag,
        "seed": str(spec.seed),
        "split_version": spec.split_version,
        "config": spec.config_relpath,
    }
    for key, want in expected_start.items():
        if start.get(key) != want:
            err("LOG_START_MISMATCH", f"START {key}={start.get(key)!r}，应为 {want!r}")

    # 旧区块若有失败或 REPRO_FAIL，留一条 warning 给 D 复核；当前有效性看最新区块。
    old_text = "\n".join(lines[:start_idx])
    if "REPRO_FAIL" in old_text:
        warn("LOG_OLD_REPRO_FAIL", "更早的追加运行含 REPRO_FAIL，请确认不是当前待用的结果")
    if re.search(r"END status=error", old_text):
        warn("LOG_OLD_ERROR", "更早的追加运行以 error 结束，请确认当前结果来自最新一次运行")

    counts_line = next((l for l in block if _COUNTS_RE.match(l)), None)
    counts_match = _COUNTS_RE.match(counts_line) if counts_line else None
    if counts_match is None:
        err("LOG_NO_COUNTS", "最新区块缺 n_train/n_val/n_test 行")
    else:
        for key, metric_key in (("train", "n_train"), ("val", "n_val"), ("test", "n_test")):
            actual = int(counts_match.group(key))
            if actual != metric.get(metric_key):
                err(
                    "LOG_COUNT_MISMATCH",
                    f"日志 n_{key}={actual} 与指标 {metric_key}={metric.get(metric_key)!r} 不一致",
                )

    env_line = next((l for l in block if _ENV_RE.match(l)), None)
    env_match = _ENV_RE.match(env_line) if env_line else None
    if env_match is None:
        err("LOG_NO_ENV", "最新区块缺 env/threads 行")
    else:
        if env_match.group("env") != metric.get("env"):
            err("LOG_ENV_MISMATCH", "日志的 env 串与指标文件的 env 不一致")
        if int(env_match.group("threads")) != metric.get("threads"):
            err("LOG_THREADS_MISMATCH", "日志的 threads 与指标文件不一致")

    repeats: list[dict[str, str]] = []
    for line in block:
        match = _REPEAT_RE.match(line)
        if match:
            rest = _parse_kv_pairs(match.group("rest"))
            rest["_idx"] = match.group("idx")
            rest["_total"] = match.group("total")
            repeats.append(rest)
    if len(repeats) != 3 or [r["_idx"] for r in repeats] != ["1", "2", "3"]:
        err("LOG_REPEATS", f"最新区块应有 3 次 repeat，实际 {len(repeats)} 次")
    first = repeats[0] if repeats else {}
    if first:
        if not _close(first.get("train_acc_orig"), metric.get("train_acc")):
            err("LOG_TRAIN_ACC", "日志 repeat 1 的 train_acc_orig 与指标 train_acc 不一致")
        if not _close(first.get("val_acc"), metric.get("val_acc")):
            err("LOG_VAL_ACC", "日志 repeat 1 的 val_acc 与指标 val_acc 不一致")
        if not _close(first.get("test_acc"), metric.get("test_acc")):
            err("LOG_TEST_ACC", "日志 repeat 1 的 test_acc 与指标 test_acc 不一致")

    median_match = next((_MEDIAN_RE.match(l) for l in block if _MEDIAN_RE.match(l)), None)
    if median_match is None:
        err("LOG_NO_MEDIAN", "最新区块缺 median 行")
    else:
        for key, metric_key in (
            ("train", "train_time_s"),
            ("infer", "infer_ms_per_img"),
            ("rss", "peak_rss_mb"),
        ):
            if not _close(median_match.group(key), metric.get(metric_key)):
                err("LOG_MEDIAN_MISMATCH", f"日志 median {key} 与指标 {metric_key} 不一致")
        if median_match.group("is_stub") != "false":
            err("LOG_IS_STUB", "日志 median is_stub 不是 false")

    repro_match = next((_REPRO_RE.match(l) for l in block if _REPRO_RE.match(l)), None)
    if repro_match is None:
        err("LOG_NO_REPRO", "最新区块缺 REPRO_OK / REPRO_FAIL 行")
    else:
        if repro_match.group("verdict") != "REPRO_OK":
            err("REPRO_FAIL", "最新运行的 3 次 test_acc 极差超过 0.01，判 REPRO_FAIL")
        try:
            spread = float(repro_match.group("spread"))
            accs = [float(x.strip()) for x in repro_match.group("accs").split(",") if x.strip()]
        except ValueError:
            err("LOG_REPRO_PARSE", "无法解析 REPRO 行中的 spread 或 test_acc 列表")
        else:
            if len(accs) != 3:
                err("LOG_REPRO_COUNT", f"REPRO 行的 test_acc 应有 3 个，实际 {len(accs)}")
            if spread > REPRO_TOL + 1e-12:
                err("REPRO_SPREAD", f"REPRO spread={spread} > {REPRO_TOL}")
            if accs:
                calc_spread = max(accs) - min(accs)
                if abs(calc_spread - spread) > 1e-9:
                    err("LOG_REPRO_SPREAD", "REPRO 行记录的 spread 与 test_acc 极差、不一致")
                if not _close(accs[0], metric.get("test_acc")):
                    err("LOG_REPRO_FIRST_ACC", "REPRO 行第 1 个 test_acc 与指标 test_acc 不一致")

    meta_match = next((_META_RE.match(l) for l in block if _META_RE.match(l)), None)
    if meta_match is None:
        err("LOG_NO_PARAMS", "最新区块缺 params/epochs 行")
    else:
        for key in ("params", "epochs"):
            want = metric.get(key)
            raw = meta_match.group(key)
            if want is None:
                continue
            try:
                if int(raw) != int(want):
                    err("LOG_PARAMS_MISMATCH", f"日志 {key}={raw} 与指标 {key}={want!r} 不一致")
            except ValueError:
                err("LOG_PARAMS_PARSE", f"日志 {key}={raw!r} 不是整数")

    end_match = None
    for line in block[1:]:
        m = _END_RE.match(line)
        if m:
            end_match = m
    if end_match is None:
        err("LOG_NO_END", "最新区块缺 END 行（可能是未完成的运行）")
    elif end_match.group("status") != "ok":
        err("LOG_END_STATUS", f"最新运行 END status={end_match.group('status')!r}，不是 ok")

    return issues


# ---------------------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------------------


def validate_metrics(
    project_root: str | Path | None = None,
    *,
    require_complete: bool = True,
    check_logs: bool = True,
) -> ValidationReport:
    """校验结果目录；默认要求 22 个正式指标齐全。只读，不写任何文件。"""

    root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT
    report = ValidationReport(project_root=root, require_complete=require_complete)
    metrics_dir = root / "results" / "metrics"

    expected_counts, count_issues = expected_sample_counts(root)
    report.issues.extend(count_issues)

    if not metrics_dir.is_dir():
        _add(
            report.issues,
            "error",
            "METRICS_DIR_MISSING",
            "results/metrics",
            f"指标目录不存在：{metrics_dir}",
        )
        report.missing = [spec.name for spec in SPECS]
        return report

    expected_files = {spec.filename for spec in SPECS}
    for extra_path in sorted(metrics_dir.glob("*.json")):
        if extra_path.name in expected_files:
            continue
        rel = extra_path.relative_to(root).as_posix()
        rel_from_metrics = f"results/metrics/{extra_path.name}"
        report.unexpected.append(extra_path.name)
        try:
            extra_obj = json.loads(extra_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            _add(report.issues, "error", "UNEXPECTED_BAD_JSON", rel_from_metrics, str(exc))
            continue
        if isinstance(extra_obj, dict) and extra_obj.get("is_stub") is True:
            report.stubs.append(extra_path.stem)
            _add(
                report.issues,
                "warning",
                "UNEXPECTED_STUB",
                rel_from_metrics,
                "不在 22 个正式指标清单内，已跳过",
            )
        else:
            _add(
                report.issues,
                "error",
                "UNEXPECTED_METRIC",
                rel_from_metrics,
                "不在 22 个正式指标清单内，不能进入正式表",
            )

    for spec in SPECS:
        path = metrics_dir / spec.filename
        rel = f"results/metrics/{spec.filename}"
        if not path.is_file():
            report.missing.append(spec.name)
            continue
        try:
            metric = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            _add(report.issues, "error", "BAD_JSON", rel, str(exc))
            report.missing.append(spec.name)
            continue
        if not isinstance(metric, dict):
            _add(report.issues, "error", "METRIC_NOT_OBJECT", rel, f"顶层是 {type(metric).__name__}")
            report.missing.append(spec.name)
            continue
        if metric.get("is_stub") is True:
            report.stubs.append(spec.name)
            report.missing.append(spec.name)
            continue

        report.official[spec.name] = metric
        report.issues.extend(_check_fields(spec, metric, expected_counts))
        report.issues.extend(_check_config(root, spec, metric))
        if check_logs:
            report.issues.extend(_check_log(root, spec, metric))

    # 同一路线的 env 串应一致（不同路线允许不同，E-008）；出现混合时以 error 提醒 D。
    env_by_route: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for name, metric in report.official.items():
        env = metric.get("env")
        if isinstance(env, str) and env:
            env_by_route[SPECS_BY_NAME[name].route][env].append(name)
    for route, env_map in env_by_route.items():
        if len(env_map) > 1:
            detail = "；".join(f"{env} ← {len(names)} 个" for env, names in env_map.items())
            _add(
                report.issues,
                "error",
                "ENV_INCONSISTENT",
                f"results/metrics/*{route}*",
                f"同一路线出现 {len(env_map)} 串 env：{detail}",
            )

    if require_complete:
        for spec in SPECS:
            if spec.name in report.official:
                continue
            rel = f"results/metrics/{spec.filename}"
            if spec.name in report.stubs:
                _add(
                    report.issues,
                    "error",
                    "STUB_INSTEAD_OF_OFFICIAL",
                    rel,
                    "此处只有 is_stub=true 的桩文件，没有正式指标",
                )
            elif not (metrics_dir / spec.filename).is_file():
                _add(
                    report.issues,
                    "error",
                    "MISSING_METRIC",
                    rel,
                    f"正式指标缺失（{spec.family}: route={spec.route}, aug={spec.aug}, "
                    f"seed={spec.seed}, tag={spec.tag!r}）",
                )

    report.missing = [spec.name for spec in SPECS if spec.name not in report.official]
    return report


def format_report(report: ValidationReport) -> str:
    errors = report.errors
    warnings = report.warnings
    lines = [
        f"[D validate] project_root={report.project_root}",
        f"expected={report.expected} official_loaded={len(report.official)} "
        f"missing={len(report.missing)} stubs_skipped={len(report.stubs)} "
        f"unexpected={len(report.unexpected)} errors={len(errors)} warnings={len(warnings)}",
    ]
    if report.missing:
        lines.append("missing: " + ", ".join(report.missing))
    if report.stubs:
        lines.append("stubs_skipped: " + ", ".join(report.stubs))
    for issue in report.issues:
        lines.append(
            f"[{issue.level.upper()}] {issue.code} ({issue.where}): {issue.message}"
        )
    if not report.ok:
        result = "FAIL"
    elif not report.complete:
        result = "PASS (incomplete/preview allowed)"
    else:
        result = "PASS (22/22 official metrics, no errors)"
    lines.append(f"RESULT: {result}")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="D：校验题目17指标文件（只读）")
    parser.add_argument(
        "--project-root",
        default=str(PROJECT_ROOT),
        help="项目根目录（默认：本文件所在仓库）",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="备料/预检用：允许 22 个指标不齐；已有指标仍必须全过",
    )
    parser.add_argument(
        "--skip-logs",
        action="store_true",
        help="只校验 JSON/config/样本数，不核对 logs（不建议正式收口时使用）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    report = validate_metrics(
        args.project_root,
        require_complete=not args.allow_incomplete,
        check_logs=not args.skip_logs,
    )
    print(format_report(report))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
