"""角色 D 的图表脚本：只读三张 CSV 表，生成 ``results/figures/{主题}_v1.png``。

图里的数字全部来自 compare_v1.csv / boundary_v1.csv / ablation_v1.csv；
不在绘图阶段另算或改数。运行环境需要有 matplotlib（A 的 3.13 环境里有）。
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from .schema import ABLATION_COLUMNS, BOUNDARY_COLUMNS, COMPARE_COLUMNS
from .validate import PROJECT_ROOT


def figure_filenames(version: str = "v1") -> tuple[str, str, str]:
    """三张图的标准文件名（主题固定，版本号跟随表版本）。"""

    return (
        f"main_compare_{version}.png",
        f"sample_size_boundary_{version}.png",
        f"augmentation_ablation_{version}.png",
    )


FIGURE_NAMES = figure_filenames("v1")

ROUTE_COLORS = {"cnn": "#2f6db3", "siftsvm": "#d97706"}
ROUTE_LABELS = {"cnn": "CNN", "siftsvm": "SIFT+SVM"}
ROUTE_LIGHT = {"cnn": "#a6c9e8", "siftsvm": "#f5c888"}


class ChartError(RuntimeError):
    pass


def _read_table(path: Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    if not path.is_file():
        raise ChartError(f"找不到表：{path}（先运行 summarize）")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        missing = [col for col in required if col not in fields]
        if missing:
            raise ChartError(f"{path.name} 缺列 {missing}")
        rows = list(reader)
    return rows


def _num(row: dict[str, str], key: str) -> float:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ChartError(f"表值无法转成数值：{key}={row.get(key)!r}") from exc
    return value


def _main_compare(compare: list[dict[str, str]], out_path: Path, *, version: str) -> None:
    from matplotlib import pyplot as plt

    lookup = {(r["route"], r["aug"]): r for r in compare}
    groups = [("cnn", "noaug"), ("cnn", "aug"), ("siftsvm", "noaug"), ("siftsvm", "aug")]
    missing = [f"{route}_{aug}" for route, aug in groups if (route, aug) not in lookup]
    if missing:
        raise ChartError(f"compare_{version}.csv 缺组：{missing}")

    labels = ["CNN\nno-aug", "CNN\naug", "SIFT+SVM\nno-aug", "SIFT+SVM\naug"]
    colors = [
        ROUTE_LIGHT["cnn"],
        ROUTE_COLORS["cnn"],
        ROUTE_LIGHT["siftsvm"],
        ROUTE_COLORS["siftsvm"],
    ]
    x = list(range(len(groups)))

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), constrained_layout=True)
    ax_acc, ax_gap, ax_time, ax_rss = axes.ravel()

    acc = [_num(lookup[g], "test_acc_mean") for g in groups]
    acc_std = [
        _num(lookup[g], "test_acc_std") if lookup[g].get("test_acc_std", "") != "" else 0.0
        for g in groups
    ]
    bars = ax_acc.bar(x, acc, color=colors, yerr=acc_std, capsize=4, edgecolor="#333333", linewidth=0.5)
    ax_acc.set_ylim(0, 1.08)
    ax_acc.axhline(0.50, color="#777777", linestyle="--", linewidth=0.9)
    ax_acc.text(
        3.55,
        0.51,
        "0.50 gate",
        ha="right",
        va="bottom",
        fontsize=8,
        color="#555555",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1.5},
    )
    ax_acc.set_ylabel("Test accuracy")
    ax_acc.set_title("Test accuracy (mean ± sample SD, ddof=1)")
    ax_acc.set_xticks(x, labels)
    ax_acc.bar_label(bars, labels=[f"{v:.3f}" for v in acc], padding=3, fontsize=8)
    ax_acc.margins(x=0.06)
    ax_acc.grid(axis="y", alpha=0.2)

    gaps = [_num(lookup[g], "train_test_gap_mean") for g in groups]
    bars = ax_gap.bar(x, gaps, color=colors, edgecolor="#333333", linewidth=0.5)
    ax_gap.set_ylabel("Train accuracy − test accuracy")
    ax_gap.set_title("Overfitting gap (mean of per-seed gaps)")
    ax_gap.set_xticks(x, labels)
    ax_gap.bar_label(bars, labels=[f"{v:.3f}" for v in gaps], padding=3, fontsize=8)
    ax_gap.margins(x=0.06)
    ax_gap.grid(axis="y", alpha=0.2)
    ax_gap.set_ylim(bottom=0)

    times = [_num(lookup[g], "train_time_s_mean") for g in groups]
    bars = ax_time.bar(x, times, color=colors, edgecolor="#333333", linewidth=0.5)
    ax_time.set_ylabel("Training time (s, log scale)")
    ax_time.set_title("Training time (mean of 3 seeds)")
    ax_time.set_xticks(x, labels)
    ax_time.set_yscale("log")
    ax_time.bar_label(bars, labels=[f"{v:.2f}" for v in times], padding=3, fontsize=8)
    ax_time.margins(x=0.06)
    ax_time.grid(axis="y", which="both", alpha=0.2)

    rss = [_num(lookup[g], "peak_rss_mb_mean") for g in groups]
    bars = ax_rss.bar(x, rss, color=colors, edgecolor="#333333", linewidth=0.5)
    ax_rss.set_ylabel("Peak RSS (MB, log scale)")
    ax_rss.set_title("Peak process memory (mean of 3 seeds)")
    ax_rss.set_xticks(x, labels)
    ax_rss.set_yscale("log")
    ax_rss.bar_label(bars, labels=[f"{v:.0f}" for v in rss], padding=3, fontsize=8)
    ax_rss.margins(x=0.06)
    ax_rss.grid(axis="y", which="both", alpha=0.2)

    fig.suptitle(
        f"Main comparison ({version}) — 3 seeds (101/202/303), 5 classes, "
        "test n=96, CPU threads=4, no pretrained weights",
        fontsize=12,
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _boundary(boundary: list[dict[str, str]], out_path: Path, *, version: str) -> None:
    from matplotlib import pyplot as plt

    tag_to_n = {"n30": 30, "n40": 40, "n50": 50}
    fig, ax = plt.subplots(figsize=(8.3, 5.4), constrained_layout=True)
    any_line = False
    for route in ("cnn", "siftsvm"):
        rows = [r for r in boundary if r["route"] == route and r["tag"] in tag_to_n]
        if not rows:
            continue
        rows.sort(key=lambda r: tag_to_n[r["tag"]])
        xs = [tag_to_n[r["tag"]] for r in rows]
        ys = [_num(r, "test_acc") for r in rows]
        ax.plot(
            xs,
            ys,
            marker="o",
            linewidth=2.0,
            markersize=7,
            color=ROUTE_COLORS[route],
            label=ROUTE_LABELS[route],
        )
        for x, y in zip(xs, ys):
            ax.annotate(
                f"{y:.4f}",
                (x, y),
                textcoords="offset points",
                xytext=(0, 9),
                ha="center",
                fontsize=8,
                color=ROUTE_COLORS[route],
            )
        any_line = True
    if not any_line:
        raise ChartError("boundary 表里没有可画的 n30/n40/n50 行")

    ax.set_xticks([30, 40, 50])
    ax.set_xlabel("Training images per class")
    ax.set_ylabel("Test accuracy")
    ax.set_title(f"Sample-size scan ({version}) — no augmentation, seed 101 only")
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(loc="best", frameon=True)
    ax.set_ylim(bottom=min(0.5, ax.get_ylim()[0]), top=min(1.02, max(0.85, ax.get_ylim()[1])))
    fig.text(
        0.5,
        -0.015,
        "Note: n30/n40 test set = 96 images; n50 test set = 46 (different test set, see docs/02 §3.3).",
        ha="center",
        fontsize=8,
        color="#555555",
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _ablation(
    compare: list[dict[str, str]],
    ablation: list[dict[str, str]],
    out_path: Path,
    *,
    version: str,
) -> None:
    from matplotlib import pyplot as plt

    compare_lookup = {(r["route"], r["aug"]): r for r in compare}
    ablation_lookup = {r["tag"]: r for r in ablation if r["route"] == "cnn"}
    need = [("cnn", "noaug"), ("cnn", "aug")]
    missing = [f"{r}_{a}" for r, a in need if (r, a) not in compare_lookup]
    missing += [f"cnn_{t}" for t in ("geo", "appear") if t not in ablation_lookup]
    if missing:
        raise ChartError(f"消融图所需数据缺失：{missing}")

    labels = ["No aug\n(main)", "Both\n(main aug)", "Geo", "Appear"]
    means = [
        _num(compare_lookup[("cnn", "noaug")], "test_acc_mean"),
        _num(compare_lookup[("cnn", "aug")], "test_acc_mean"),
        _num(ablation_lookup["geo"], "test_acc_mean"),
        _num(ablation_lookup["appear"], "test_acc_mean"),
    ]
    stds = []
    for row in (
        compare_lookup[("cnn", "noaug")],
        compare_lookup[("cnn", "aug")],
        ablation_lookup["geo"],
        ablation_lookup["appear"],
    ):
        raw = row.get("test_acc_std", "")
        stds.append(_num(row, "test_acc_std") if raw != "" else 0.0)

    colors = ["#9ecae1", "#2f6db3", "#6aa84f", "#d97706"]
    x = list(range(4))
    fig, ax = plt.subplots(figsize=(8.8, 5.4), constrained_layout=True)
    bars = ax.bar(
        x,
        means,
        color=colors,
        yerr=stds,
        capsize=4,
        edgecolor="#333333",
        linewidth=0.5,
    )
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.08)
    ax.axhline(0.50, color="#777777", linestyle="--", linewidth=0.9)
    ax.set_ylabel("Test accuracy")
    ax.set_title(f"CNN augmentation ablation ({version}) — mean of 3 seeds")
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in means], padding=3, fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    fig.text(
        0.5,
        -0.015,
        "Both = geo + appear (main augmentation condition); geo and appear are separate single-strategy runs.",
        ha="center",
        fontsize=8,
        color="#555555",
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_all(
    project_root: str | Path | None = None,
    *,
    version: str = "v1",
    tables_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> list[Path]:
    """读取三张表，输出 3 张 PNG，返回生成的文件路径。"""

    root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT
    tables = Path(tables_dir) if tables_dir is not None else root / "results" / "tables"
    out = Path(output_dir) if output_dir is not None else root / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)

    compare = _read_table(tables / f"compare_{version}.csv", COMPARE_COLUMNS)
    boundary = _read_table(tables / f"boundary_{version}.csv", BOUNDARY_COLUMNS)
    ablation = _read_table(tables / f"ablation_{version}.csv", ABLATION_COLUMNS)

    paths = [
        out / f"main_compare_{version}.png",
        out / f"sample_size_boundary_{version}.png",
        out / f"augmentation_ablation_{version}.png",
    ]
    _main_compare(compare, paths[0], version=version)
    _boundary(boundary, paths[1], version=version)
    _ablation(compare, ablation, paths[2], version=version)
    print("[D charts] 已生成：" + ", ".join(str(p) for p in paths))
    return paths


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="D：从三张表生成图（只读表）")
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--version", default="v1")
    parser.add_argument("--tables-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        plot_all(
            args.project_root,
            version=args.version,
            tables_dir=args.tables_dir,
            output_dir=args.output_dir,
        )
    except (ChartError, OSError, ValueError) as exc:
        print(f"[D charts] FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
