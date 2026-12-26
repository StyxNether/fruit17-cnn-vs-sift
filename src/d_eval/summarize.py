"""角色 D 的汇总：把正式指标聚合成三张表（CSV + Markdown）。

公开接口（冻结，见 docs/01 第 2.3 节）::

    def summarize() -> None

正式收口：22 个指标全部通过 ``validate`` 后才写 ``results/tables/*_v1.*``。
备料/预检：可调用 ``summarize_project(..., strict=False, output_dir=<临时目录>)``
或命令行加 ``--allow-incomplete``，只写临时的非正式预览，不污染 results/tables。
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import re
import statistics
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .schema import (
    ABLATION_COLUMNS,
    ABLATION_TAGS,
    BOUNDARY_COLUMNS,
    COMPARE_COLUMNS,
    MAIN_AUGS,
    ROUTES,
    ablation_specs,
    main_group_specs,
    metric_name,
)
from .validate import (
    PROJECT_ROOT,
    ValidationReport,
    format_report,
    validate_metrics,
)

TABLE_KINDS = ("compare", "boundary", "ablation")
VERSION_RE = re.compile(r"^v[0-9]+$")


class SummaryBlockedError(RuntimeError):
    """有错误、指标不齐或旧表版本冲突：不写正式表。"""


def _mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values]
    return math.fsum(vals) / len(vals)


def _sample_std(values: Iterable[float]) -> float | None:
    vals = [float(v) for v in values]
    if len(vals) < 2:
        return None  # ddof=1 在 n=1 时没有定义；正式表不会出现（强制 3 个种子）。
    return statistics.stdev(vals)


def _metric_number(metric: Mapping[str, Any], key: str) -> float:
    value = metric.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"指标 {key}={value!r} 不是数值")
    return float(value)


def build_compare(metrics: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """主实验：4 组 × 3 种子。"""

    rows: list[dict[str, Any]] = []
    for route in ROUTES:
        for aug in MAIN_AUGS:
            specs = main_group_specs(route, aug)
            records = [metrics[spec.name] for spec in specs if spec.name in metrics]
            if not records:
                continue
            test_accs = [_metric_number(m, "test_acc") for m in records]
            gaps = [
                _metric_number(m, "train_acc") - _metric_number(m, "test_acc")
                for m in records
            ]
            rows.append(
                {
                    "route": route,
                    "aug": aug,
                    "test_acc_mean": _mean(test_accs),
                    "test_acc_std": _sample_std(test_accs),
                    "train_time_s_mean": _mean(
                        _metric_number(m, "train_time_s") for m in records
                    ),
                    "infer_ms_mean": _mean(
                        _metric_number(m, "infer_ms_per_img") for m in records
                    ),
                    "peak_rss_mb_mean": _mean(
                        _metric_number(m, "peak_rss_mb") for m in records
                    ),
                    "train_test_gap_mean": _mean(gaps),
                    "n_seeds": len(records),
                }
            )
    return rows


def build_boundary(metrics: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """样本量扫描：n30 / n40 / n50；n40 引用主实验 noaug_s101，不单独出文件。"""

    rows: list[dict[str, Any]] = []
    for route in ROUTES:
        for tag in ("n30", "n40", "n50"):
            if tag == "n40":
                source_name = metric_name(route, "noaug", 101)
                source = f"{source_name}.json"
                metric = metrics.get(source_name)
            else:
                source_name = metric_name(route, "noaug", 101, tag)
                source = f"{source_name}.json"
                metric = metrics.get(source_name)
            if metric is None:
                continue
            rows.append(
                {
                    "route": route,
                    "tag": tag,
                    "aug": "noaug",
                    "test_acc": _metric_number(metric, "test_acc"),
                    "train_time_s": _metric_number(metric, "train_time_s"),
                    "infer_ms_per_img": _metric_number(metric, "infer_ms_per_img"),
                    "peak_rss_mb": _metric_number(metric, "peak_rss_mb"),
                    "n_seeds": 1,
                    "source": source,
                }
            )
    return rows


def build_ablation(metrics: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """增强消融：仅 CNN 的 geo / appear，各 3 个种子。"""

    rows: list[dict[str, Any]] = []
    for tag in ABLATION_TAGS:
        specs = ablation_specs(tag)
        records = [metrics[spec.name] for spec in specs if spec.name in metrics]
        if not records:
            continue
        test_accs = [_metric_number(m, "test_acc") for m in records]
        rows.append(
            {
                "route": "cnn",
                "tag": tag,
                "aug": "aug",
                "test_acc_mean": _mean(test_accs),
                "test_acc_std": _sample_std(test_accs),
                "train_time_s_mean": _mean(
                    _metric_number(m, "train_time_s") for m in records
                ),
                "peak_rss_mb_mean": _mean(
                    _metric_number(m, "peak_rss_mb") for m in records
                ),
                "n_seeds": len(records),
            }
        )
    return rows


def build_tables(
    metrics: Mapping[str, Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """纯聚合函数：不读盘、不写盘。缺组时跳过该组，由调用方决定是否接受不完整。"""

    return {
        "compare": build_compare(metrics),
        "boundary": build_boundary(metrics),
        "ablation": build_ablation(metrics),
    }


def _format_cell(value: Any, *, markdown: bool = False) -> str:
    if value is None:
        return "—" if markdown else ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"表格值不是有限数：{value!r}")
        text = f"{value:.6f}"
        return "0.000000" if text == "-0.000000" else text
    return str(value)


def _csv_text(columns: tuple[str, ...], rows: list[dict[str, Any]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([_format_cell(row.get(col), markdown=False) for col in columns])
    return buffer.getvalue()


def _markdown_table(columns: tuple[str, ...], rows: list[dict[str, Any]]) -> str:
    header = "| " + " | ".join(f"`{col}`" for col in columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    if not rows:
        return "\n".join([header, divider, "| " + " | ".join("—" for _ in columns) + " |"])
    lines = [header, divider]
    for row in rows:
        lines.append(
            "| " + " | ".join(_format_cell(row.get(col), markdown=True) for col in columns) + " |"
        )
    return "\n".join(lines)


def _prelude(
    report: ValidationReport,
    *,
    strict: bool,
    skipped_stubs: list[str],
) -> list[str]:
    lines: list[str] = []
    if not strict:
        missing = ", ".join(report.missing) if report.missing else "（无）"
        lines.extend(
            [
                "> **非正式预览**：本次运行使用了 `--allow-incomplete`，仅供备料自测。",
                f"> 当前官方指标 {len(report.official)}/{report.expected}；"
                f"缺少：{missing}。",
                "> 不得把本文件当作正式表或写进报告；B 的 14 个指标齐后要重新生成 `_v1`。",
                "",
            ]
        )
    if skipped_stubs:
        lines.extend(
            [
                f"> 已按 `is_stub=true` 跳过 {len(skipped_stubs)} 个桩指标："
                + ", ".join(f"`{name}`" for name in skipped_stubs),
                "",
            ]
        )
    return lines


def _common_footer(version: str) -> list[str]:
    return [
        "",
        "---",
        "",
        f"自动生成：`src/d_eval/summarize.py`（版本 `{version}`）。"
        "数字的唯一来源是 `results/metrics/`；不要在表上手改。",
    ]


def render_documents(
    tables: Mapping[str, list[dict[str, Any]]],
    report: ValidationReport,
    *,
    version: str,
    strict: bool,
    skipped_stubs: list[str] | None = None,
) -> dict[str, str]:
    """把三张表渲染成 6 个文件内容：{文件名: 文本}。"""

    if not VERSION_RE.match(version):
        raise ValueError(f"version 必须形如 v1 / v2，收到 {version!r}")
    if set(tables) != set(TABLE_KINDS):
        raise ValueError(f"tables 键必须为 {TABLE_KINDS}，收到 {tuple(tables)}")
    stubs = list(skipped_stubs or [])
    prelude = _prelude(report, strict=strict, skipped_stubs=stubs)

    compare_md = "\n".join(
        [
            f"# 主实验对比表（compare_{version}）",
            "",
            *prelude,
            "实验条件：5 类；主实验每类训练 40 张（noaug 的 `n_train=200`；"
            "aug 的 `n_train=1000`=200 原图+800 增强图）；`n_val=150`、`n_test=96`；"
            "纯 CPU、无预训练、`threads=4`。种子：101 / 202 / 303。",
            "",
            _markdown_table(COMPARE_COLUMNS, tables["compare"]),
            "",
            "口径：",
            "- `test_acc_mean` / `test_acc_std`：3 个种子 `test_acc` 的均值与样本标准差（`ddof=1`）。",
            "- `train_time_s_mean` / `infer_ms_mean` / `peak_rss_mb_mean`：3 个种子的指标均值；"
            "每个种子的值已由 `run_experiment` 在同一次运行内 3 次重复取中位数。",
            "- `train_test_gap_mean`：先逐种子算 `train_acc - test_acc`，再取 3 个差值的均值。",
            "- `n_seeds`：实际进入该组均值的种子数；正式表应为 3。",
            *_common_footer(version),
            "",
        ]
    )

    boundary_md = "\n".join(
        [
            f"# 样本量扫描边界表（boundary_{version}）",
            "",
            *prelude,
            "数据条件：只跑 `noaug`，固定 seed=101；样本量为每类 30 / 40 / 50 张。"
            "`n40` 不单独产出指标，引用主实验 `{route}_noaug_s101.json`。",
            "",
            _markdown_table(BOUNDARY_COLUMNS, tables["boundary"]),
            "",
            "口径与限制：",
            "- `n30` / `n50` 的验证集与测试集取自对应冻结清单；`n30` 测试集 96 张，"
            "`n50` 测试集 46 张（比主划分少 50 张，见 docs/02 第 3.3 节与 docs/04 E-002）。",
            "- 扫描只有 1 个种子；边界结论以 `compare_v1` 为主、本表为辅。"
            "n50 的测试集不同，不能把 n50 与 n30/n40 的 `test_acc` 直接当作等量比较。",
            "- `source` 是本行数字的来源指标文件名；`n_seeds` 固定为 1。",
            *_common_footer(version),
            "",
        ]
    )

    ablation_md = "\n".join(
        [
            f"# 增强消融表（ablation_{version}）",
            "",
            *prelude,
            "仅 CNN 路线；`geo`（几何）与 `appear`（外观）各自单独增强，"
            "每个策略 3 个种子（101 / 202 / 303）。主实验的 `both`（叠加）见 `compare_{version}`。",
            "",
            _markdown_table(ABLATION_COLUMNS, tables["ablation"]),
            "",
            "口径：`test_acc_mean` / `test_acc_std` 为 3 个种子的均值与样本标准差（`ddof=1`）；"
            "耗时与内存为 3 个种子均值。",
            *_common_footer(version),
            "",
        ]
    )

    return {
        f"compare_{version}.csv": _csv_text(COMPARE_COLUMNS, tables["compare"]),
        f"compare_{version}.md": compare_md,
        f"boundary_{version}.csv": _csv_text(BOUNDARY_COLUMNS, tables["boundary"]),
        f"boundary_{version}.md": boundary_md,
        f"ablation_{version}.csv": _csv_text(ABLATION_COLUMNS, tables["ablation"]),
        f"ablation_{version}.md": ablation_md,
    }


def _write_documents(output_dir: Path, documents: Mapping[str, str]) -> list[Path]:
    """写入前先检查版本冲突：同名旧表内容不同则拒绝覆盖（docs/00 第 2.1 节）。"""

    output_dir.mkdir(parents=True, exist_ok=True)
    conflicts: list[str] = []
    for filename, text in documents.items():
        target = output_dir / filename
        if target.exists() and target.read_text(encoding="utf-8") != text:
            conflicts.append(str(target))
    if conflicts:
        raise SummaryBlockedError(
            "同名表已存在且内容不同；按 docs/00 第 2.1 节不覆盖旧版，请升版本号并在 "
            "docs/04 登记后再生成。冲突：" + "; ".join(conflicts)
        )

    written: list[Path] = []
    for filename, text in documents.items():
        target = output_dir / filename
        if target.exists():
            continue
        with target.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        written.append(target)
    return written


def summarize_project(
    project_root: str | Path | None = None,
    *,
    strict: bool = True,
    version: str = "v1",
    output_dir: str | Path | None = None,
    check_logs: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """可测试/可预览的内部入口；公开 ``summarize()`` 固定 strict=True、version='v1'。"""

    root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT
    report = validate_metrics(
        root,
        require_complete=strict,
        check_logs=check_logs,
    )
    if report.errors:
        raise SummaryBlockedError(
            "指标校验未通过，已拒绝写表。\n" + format_report(report)
        )
    if strict and not report.complete:
        raise SummaryBlockedError(
            f"正式汇总要求 22/22 个官方指标，当前为 {len(report.official)}/22；"
            "不写正式表。\n" + format_report(report)
        )

    tables = build_tables(report.official)
    if strict:
        wanted = {"compare": 4, "boundary": 6, "ablation": 2}
        for kind, expected_rows in wanted.items():
            if len(tables[kind]) != expected_rows:
                raise SummaryBlockedError(
                    f"正式表 {kind} 应有 {expected_rows} 行，实际 {len(tables[kind])} 行；"
                    "请检查 22 个指标是否齐全。"
                )

    documents = render_documents(
        tables,
        report,
        version=version,
        strict=strict,
        skipped_stubs=report.stubs,
    )
    destination = Path(output_dir) if output_dir is not None else root / "results" / "tables"
    written = _write_documents(destination, documents)
    print(
        f"[D summarize] {'正式' if strict else '预览'}："
        f"compare={len(tables['compare'])}行 boundary={len(tables['boundary'])}行 "
        f"ablation={len(tables['ablation'])}行 -> {destination} "
        f"(新写 {len(written)} 个，其余为已存在且内容一致)"
    )
    return tables


def summarize() -> None:
    """公开接口（零参、返回 None）：只在 22 个正式指标校验通过后写三张 _v1 表。"""

    summarize_project(strict=True, version="v1")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="D：汇总三张对比表（CSV + MD）")
    parser.add_argument(
        "--project-root", default=str(PROJECT_ROOT), help="项目根目录（默认：本仓库）"
    )
    parser.add_argument("--version", default="v1", help="表版本，如 v1（默认）")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="输出目录（默认：<project-root>/results/tables；预览请用临时目录）",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="非正式预览：允许 22 个指标不齐，并把预览标识写进 MD",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        summarize_project(
            args.project_root,
            strict=not args.allow_incomplete,
            version=args.version,
            output_dir=args.output_dir,
        )
    except SummaryBlockedError as exc:
        print(f"[D summarize] BLOCKED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
