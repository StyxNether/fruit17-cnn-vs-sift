"""角色 D 的提交打包脚本：22 个指标、三张表、图、边界分析和团队分工齐全后，
生成 ``提交_题目17_v1/``。

安全边界：
- 只有 ``validate_metrics(... require_complete=True)`` 无错误，且必需交付物都在，才打包。
- 默认拒绝覆盖已有提交包；确实要重打时显式加 ``--force``。
- 不把个人报告、临时文件、虚拟环境、原始/增强图片打进包（代码与可复核清单入包）。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from .charts import figure_filenames
from .schema import (
    ABLATION_COLUMNS,
    BOUNDARY_COLUMNS,
    COMPARE_COLUMNS,
    EXPECTED_METRIC_COUNT,
    SPECS,
)
from .validate import PROJECT_ROOT, format_report, validate_metrics

DEFAULT_PACKAGE_NAME = "提交_题目17_v1"
TABLE_COLUMNS = {
    "compare": COMPARE_COLUMNS,
    "boundary": BOUNDARY_COLUMNS,
    "ablation": ABLATION_COLUMNS,
}
TABLE_ROWS = {"compare": 4, "boundary": 6, "ablation": 2}


class PackageBlockedError(RuntimeError):
    pass


def _versioned_tables(version: str) -> list[str]:
    return [
        f"{kind}_{version}.{suffix}"
        for kind in ("compare", "boundary", "ablation")
        for suffix in ("csv", "md")
    ]


def _versioned_figures(version: str) -> list[str]:
    return list(figure_filenames(version))


def _check_tables(root: Path, version: str) -> list[str]:
    """核查三张表的表头/行数；返回问题清单。"""

    problems: list[str] = []
    for kind, columns in TABLE_COLUMNS.items():
        path = root / "results" / "tables" / f"{kind}_{version}.csv"
        if not path.is_file():
            problems.append(f"缺表：results/tables/{kind}_{version}.csv")
            continue
        try:
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
                fields = tuple(reader.fieldnames or ())
        except (OSError, UnicodeError, csv.Error) as exc:
            problems.append(f"表读取失败 {path.name}：{exc}")
            continue
        if fields != columns:
            problems.append(f"{path.name} 表头不符：{fields} != {columns}")
        if len(rows) != TABLE_ROWS[kind]:
            problems.append(f"{path.name} 应有 {TABLE_ROWS[kind]} 行，实际 {len(rows)} 行")
        md = path.with_suffix(".md")
        if not md.is_file():
            problems.append(f"缺表：results/tables/{md.name}")
    return problems


def required_release_inputs(root: Path, version: str = "v1") -> list[Path]:
    """除了 22 个指标外，收口/打包阶段还必须在场的交付物。"""

    required = [
        root / "README.md",
        root / "docs" / "边界分析_v1.md",
        root / "docs" / "团队分工_v1.md",
        root / "logs" / "tuning_cnn_v1.md",
        root / "logs" / "tuning_siftsvm_v1.md",
        # “两条路线完整实现代码”的硬门槛：缺关键源码就不能叫收口包。
        root / "src" / "__init__.py",
        root / "src" / "a_data" / "evaluator.py",
        root / "src" / "b_cnn" / "model.py",
        root / "src" / "c_siftsvm" / "model.py",
        root / "src" / "d_eval" / "summarize.py",
        root / "src" / "interfaces" / "eval_api.py",
    ]
    required += [root / "results" / "tables" / name for name in _versioned_tables(version)]
    required += [root / "results" / "figures" / name for name in _versioned_figures(version)]
    return required


def _missing_release_inputs(root: Path, version: str) -> list[str]:
    missing = [str(p.relative_to(root)).replace("\\", "/") for p in required_release_inputs(root, version) if not p.is_file()]
    return missing


def collect_package_paths(root: Path, version: str = "v1") -> list[str]:
    """白名单式收集要入包的相对路径；不含原始/增强图片、个人报告、venv、缓存。"""

    root = root.resolve()
    selected: set[str] = set()

    def add(path: Path) -> None:
        if not path.is_file() or path.name == ".gitkeep":
            return
        selected.add(path.resolve().relative_to(root).as_posix())

    def add_files(base: str, pattern: str) -> None:
        directory = root / base
        if not directory.is_dir():
            return
        for path in sorted(directory.rglob(pattern)):
            if any(part in {"__pycache__", ".venv", "venv", ".git"} for part in path.parts):
                continue
            add(path)

    add(root / "README.md")
    add_files("src", "*.py")
    add_files("src", "*.md")
    add_files("tests", "*.py")
    add_files("configs", "*.yaml")
    add_files("logs", "*")
    add_files("docs", "*.md")
    add_files("data/splits", "*.csv")
    add_files("data/audit", "*")
    add_files("data/augmented", "*.csv")

    metrics_dir = root / "results" / "metrics"
    if metrics_dir.is_dir():
        for spec in SPECS:
            add(metrics_dir / spec.filename)
    tables_dir = root / "results" / "tables"
    for name in _versioned_tables(version):
        add(tables_dir / name)
    figures_dir = root / "results" / "figures"
    if figures_dir.is_dir():
        for path in sorted(figures_dir.glob(f"*_{version}.png")):
            add(path)
    return sorted(selected)


def _git_commit(root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _package_readme(root: Path, version: str) -> str:
    commit = _git_commit(root)
    return "\n".join(
        [
            f"# 题目17 提交包（{version}）",
            "",
            "小样本场景下 CNN 与手工特征（SIFT+SVM）水果分类的性能边界对比。",
            "",
            f"- 生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}",
            f"- 仓库提交：`{commit}`",
            f"- 正式指标：{EXPECTED_METRIC_COUNT} 个（`results/metrics/*.json`）",
            "",
            "## 包含内容",
            "",
            "- `src/`：A 数据/评测、B 轻量 CNN、C SIFT+SVM、D 校验/汇总/图表/复现/打包代码",
            "- `configs/`、`logs/`、`results/metrics/`：22 次正式实验的配置、日志、指标",
            "- `results/tables/`：主对比表、边界表、增强消融表（CSV + Markdown）",
            "- `results/figures/`：由三张表生成的图",
            "- `docs/`：工作规范、接口、指标口径、问题记录、边界分析、团队分工等",
            "- `data/splits/`、`data/augmented/*.csv`、`data/audit/`：划分、增强与去重审计依据",
            "- `MANIFEST.sha256`：包内文件的 SHA-256 清单",
            "",
            "## 不包含",
            "",
            "- 个人报告：按规范交付后各自完成、不进仓库，也不进本提交包。",
            "- 原始水果图片与增强图片：它们是项目数据/仓库数据，不复制进提交包；"
            "要重跑实验时请保留原仓库的 `fruits/`、`data/augmented/`，或设置 `FRUIT17_DATA_ROOT`。",
            "",
            "## 复核入口",
            "",
            "```powershell",
            "python -m src.d_eval.validate",
            "python -m src.d_eval.validate --allow-incomplete   # 仅备料期/预检",
            "python -m src.d_eval.summarize                    # 22/22 后生成三张 _v1 表",
            "python -m src.d_eval.charts                       # 从三张表出图",
            "python -m src.d_eval.reproduce --list             # 22 个指标及状态",
            "python -m src.d_eval.reproduce --route siftsvm    # 按指标 env 在临时目录抽检",
            "```",
            "",
            "核心口径与数字来源见 `docs/00_全组工作规范.md`、`docs/02_指标与实验口径.md`。",
            "",
        ]
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package_submission(
    project_root: str | Path | None = None,
    *,
    version: str = "v1",
    output_dir: str | Path | None = None,
    dry_run: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """收口打包；默认拒绝任何不完整状态。返回打包摘要。"""

    root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT
    report = validate_metrics(root, require_complete=True, check_logs=True)
    if report.errors:
        raise PackageBlockedError("22 个指标未全过校验：\n" + format_report(report))

    missing = _missing_release_inputs(root, version)
    table_problems = _check_tables(root, version)
    if missing or table_problems:
        details = []
        if missing:
            details.append("缺交付物：" + ", ".join(missing))
        details.extend(table_problems)
        raise PackageBlockedError(
            "收口交付物还不齐，拒绝打包：\n- " + "\n- ".join(details)
        )

    paths = collect_package_paths(root, version)
    out = Path(output_dir).expanduser().resolve() if output_dir is not None else root / DEFAULT_PACKAGE_NAME
    if out == root:
        raise PackageBlockedError("输出目录不能等于项目根目录")
    if out.exists() and not force:
        raise PackageBlockedError(
            f"输出目录已存在：{out}；确认要覆盖旧提交包再加 --force（或先改版本号）"
        )
    if out.exists() and not any(out.iterdir()):
        # 空目录可安全复用。
        force = True

    print(f"[D package] 入包文件 {len(paths)} 个；目标 {out}")
    if dry_run:
        for rel in paths:
            print("  " + rel)
        return {"dry_run": True, "output_dir": str(out), "files": paths}

    staging = out.parent / f".{out.name}.building"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        for rel in paths:
            src = root / rel
            dst = staging / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        readme_path = staging / "提交包说明.md"
        readme_path.write_text(_package_readme(root, version), encoding="utf-8", newline="\n")

        all_files = sorted(
            p.relative_to(staging).as_posix()
            for p in staging.rglob("*")
            if p.is_file()
        )
        manifest_lines = [f"{_sha256(staging / rel)}  {rel}" for rel in all_files]
        (staging / "MANIFEST.sha256").write_text(
            "\n".join(manifest_lines) + "\n", encoding="utf-8", newline="\n"
        )

        if out.exists():
            shutil.rmtree(out)
        staging.replace(out)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)

    print(f"[D package] 已生成 {out}（{len(paths) + 2} 个文件，含 MANIFEST 与提交包说明）")
    return {
        "dry_run": False,
        "output_dir": str(out),
        "files": paths,
        "manifest_entries": len(manifest_lines),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="D：收口打包为 提交_题目17_v1/")
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--version", default="v1")
    parser.add_argument("--output-dir", default=None, help="默认 <project-root>/提交_题目17_v1")
    parser.add_argument("--dry-run", action="store_true", help="只列文件，不复制")
    parser.add_argument("--force", action="store_true", help="覆盖已有提交包目录（谨慎）")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        package_submission(
            args.project_root,
            version=args.version,
            output_dir=args.output_dir,
            dry_run=args.dry_run,
            force=args.force,
        )
    except PackageBlockedError as exc:
        print(f"[D package] BLOCKED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
