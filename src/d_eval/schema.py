"""角色 D 的指标清单与冻结口径常量（docs/00、docs/02）。

本模块只放纯常量与纯规则，不读文件，方便校验、汇总和测试共用。
文件名唯一：``results/metrics/{route}_{aug}_s{seed}[_{tag}].json``。
"""

from __future__ import annotations

from dataclasses import dataclass

ROUTES = ("cnn", "siftsvm")
MAIN_AUGS = ("noaug", "aug")
MAIN_SEEDS = (101, 202, 303)
SCAN_TAGS = ("n30", "n50")
ABLATION_TAGS = ("geo", "appear")

SCHEMA_VERSION = 2
THREADS = 4
HARDWARE = "cpu"
MAIN_SPLIT_VERSION = "v1"
REQUIRED_SEEDS_FOR_AGGREGATE = len(MAIN_SEEDS)
EXPECTED_METRIC_COUNT = 22

# 字段顺序即 docs/02 第 1 节的字段顺序（全组唯一 schema，全部必填）。
REQUIRED_FIELDS = (
    "schema_version",
    "route",
    "aug",
    "tag",
    "seed",
    "split_version",
    "config",
    "env",
    "is_stub",
    "n_train",
    "n_val",
    "n_test",
    "train_acc",
    "val_acc",
    "test_acc",
    "train_time_s",
    "infer_ms_per_img",
    "peak_rss_mb",
    "params",
    "epochs",
    "hardware",
    "threads",
    "timestamp",
)

ACCURACY_FIELDS = ("train_acc", "val_acc", "test_acc")
NONNEGATIVE_TIME_MEMORY_FIELDS = ("train_time_s", "infer_ms_per_img", "peak_rss_mb")

COMPARE_COLUMNS = (
    "route",
    "aug",
    "test_acc_mean",
    "test_acc_std",
    "train_time_s_mean",
    "infer_ms_mean",
    "peak_rss_mb_mean",
    "train_test_gap_mean",
    "n_seeds",
)

BOUNDARY_COLUMNS = (
    "route",
    "tag",
    "aug",
    "test_acc",
    "train_time_s",
    "infer_ms_per_img",
    "peak_rss_mb",
    "n_seeds",
    "source",
)

ABLATION_COLUMNS = (
    "route",
    "tag",
    "aug",
    "test_acc_mean",
    "test_acc_std",
    "train_time_s_mean",
    "peak_rss_mb_mean",
    "n_seeds",
)


@dataclass(frozen=True)
class MetricSpec:
    """一个应当存在的正式指标文件。"""

    name: str
    route: str
    aug: str
    seed: int
    tag: str
    split_version: str
    family: str  # main | scan | ablation

    @property
    def filename(self) -> str:
        return f"{self.name}.json"

    @property
    def config_relpath(self) -> str:
        return f"configs/{self.name}.yaml"


def metric_name(route: str, aug: str, seed: int, tag: str = "") -> str:
    """按 docs/00 第 2.2 节拼指标名（不带 .json）。"""

    return f"{route}_{aug}_s{seed}" + (f"_{tag}" if tag else "")


def expected_specs() -> tuple[MetricSpec, ...]:
    """22 个正式指标：主实验 12 + 样本量扫描 4 + 增强消融 6。"""

    specs: list[MetricSpec] = []
    # 主实验：4 组 × 3 种子
    for route in ROUTES:
        for aug in MAIN_AUGS:
            for seed in MAIN_SEEDS:
                specs.append(
                    MetricSpec(
                        name=metric_name(route, aug, seed),
                        route=route,
                        aug=aug,
                        seed=seed,
                        tag="",
                        split_version=MAIN_SPLIT_VERSION,
                        family="main",
                    )
                )
    # 样本量扫描：2 路线 × {n30, n50} × seed 101（n40 引用主实验，不单独出文件）
    for route in ROUTES:
        for tag in SCAN_TAGS:
            specs.append(
                MetricSpec(
                    name=metric_name(route, "noaug", 101, tag),
                    route=route,
                    aug="noaug",
                    seed=101,
                    tag=tag,
                    split_version=tag,
                    family="scan",
                )
            )
    # 增强消融：仅 CNN × {geo, appear} × 3 种子
    for tag in ABLATION_TAGS:
        for seed in MAIN_SEEDS:
            specs.append(
                MetricSpec(
                    name=metric_name("cnn", "aug", seed, tag),
                    route="cnn",
                    aug="aug",
                    seed=seed,
                    tag=tag,
                    split_version=MAIN_SPLIT_VERSION,
                    family="ablation",
                )
            )
    return tuple(specs)


SPECS: tuple[MetricSpec, ...] = expected_specs()
SPECS_BY_NAME: dict[str, MetricSpec] = {spec.name: spec for spec in SPECS}

assert len(SPECS) == EXPECTED_METRIC_COUNT
assert len(SPECS_BY_NAME) == EXPECTED_METRIC_COUNT


def main_group_specs(route: str, aug: str) -> tuple[MetricSpec, ...]:
    """主实验某一组的 3 个种子，按种子表顺序。"""

    return tuple(
        spec
        for spec in SPECS
        if spec.family == "main" and spec.route == route and spec.aug == aug
    )


def ablation_specs(tag: str) -> tuple[MetricSpec, ...]:
    """CNN 增强消融某一策略的 3 个种子。"""

    return tuple(
        spec for spec in SPECS if spec.family == "ablation" and spec.tag == tag
    )


def scan_spec(route: str, tag: str) -> MetricSpec:
    """某路线 n30 / n50 的扫描指标；tag 还允许 n40（引用主实验 noaug_s101）。"""

    if route not in ROUTES:
        raise ValueError(f"未知 route：{route!r}")
    if tag == "n40":
        return SPECS_BY_NAME[metric_name(route, "noaug", 101)]
    return SPECS_BY_NAME[metric_name(route, "noaug", 101, tag)]
