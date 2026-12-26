"""角色 D 的复现抽检：用同一份 config、同一串 env、threads=4 重跑部分正式指标。

为什么需要两套环境：E-008 明确 C 的 8 个 siftsvm 指标在 C 的 Python 3.14.5 环境
产出，B 的 CNN 指标按 docs/05（A 的 3.13.13 环境）。所以**一次调用只能选同一
路线的指标**；切路线就切到对应的 venv 重新运行。

安全措施：
- 原始 results/metrics 和 logs 只读；重跑输出写到临时目录（FRUIT17_OUT_ROOT）。
- 重跑前核对当前解释器的 env 串与指标里的 env 一致，否则拒绝运行。
- 所有原始指标都不改；只比较 test_acc 等字段。

常用：
    # 先看计划（不跑实验，允许环境暂时不匹配）
    python -m src.d_eval.reproduce --route siftsvm --dry-run
    # 在 C 的 3.14.5 venv 里：
    python -m src.d_eval.reproduce --route siftsvm --expect-python 3.14.5 \
        --data-root C:/path/to/data_root --report logs/d_repro_siftsvm_v1.json
    # 在 CNN 的对应 venv 里：
    python -m src.d_eval.reproduce --route cnn --report logs/d_repro_cnn_v1.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import sys
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from .schema import SPECS, SPECS_BY_NAME, MetricSpec, metric_name
from .validate import PROJECT_ROOT, validate_metrics

REPRO_TOL = 0.01
MAIN_SEED_FOR_SPOT_CHECK = 101


class ReproduceError(RuntimeError):
    pass


def current_env_string() -> str:
    """按 evaluator._env_string 的同一口径取当前环境的四个版本项。"""

    from importlib import metadata

    def dist_version(name: str) -> str:
        try:
            return metadata.version(name)
        except Exception:  # noqa: BLE001 - 与 evaluator 一致：取不到记 missing
            return "missing"

    try:
        import cv2

        cv2_version = str(cv2.__version__)
    except Exception:  # noqa: BLE001
        cv2_version = "missing"
    try:
        import numpy

        numpy_version = str(numpy.__version__)
    except Exception:  # noqa: BLE001
        numpy_version = "missing"
    return (
        f"torch={dist_version('torch')};cv2={cv2_version};"
        f"numpy={numpy_version};sklearn={dist_version('scikit-learn')}"
    )


def _default_names(route: str, *, include_scans: bool, include_ablation: bool) -> list[str]:
    names = [metric_name(route, "noaug", MAIN_SEED_FOR_SPOT_CHECK), metric_name(route, "aug", MAIN_SEED_FOR_SPOT_CHECK)]
    if include_scans:
        names += [metric_name(route, "noaug", MAIN_SEED_FOR_SPOT_CHECK, tag) for tag in ("n30", "n50")]
    if include_ablation and route == "cnn":
        names += [metric_name(route, "aug", MAIN_SEED_FOR_SPOT_CHECK, tag) for tag in ("geo", "appear")]
    return names


def select_names(args: argparse.Namespace) -> list[str]:
    """根据 CLI 参数得到要抽检的指标名；名称都必须属于 22 个正式指标。"""

    if args.names:
        raw = []
        for chunk in args.names:
            raw.extend(item for item in chunk.split(",") if item.strip())
        names = []
        for raw_name in raw:
            name = raw_name.strip()
            name = name.removesuffix(".json")
            if name not in SPECS_BY_NAME:
                raise ReproduceError(
                    f"未知指标名 {raw_name!r}；用 --list 查看 22 个合法名称"
                )
            if name not in names:
                names.append(name)
        if args.route:
            names = [n for n in names if SPECS_BY_NAME[n].route == args.route]
        if not names:
            raise ReproduceError("--names 在按 --route 过滤后为空")
        return names

    if args.all:
        names = [s.name for s in SPECS if args.route is None or s.route == args.route]
        if args.route is None:
            raise ReproduceError(
                "--all 同时含 cnn 与 siftsvm 两套环境；请按 --route cnn / --route siftsvm 分两次运行"
            )
        return names

    if args.route is None:
        raise ReproduceError("请给 --route cnn 或 --route siftsvm（或 --names / --all）")
    return _default_names(
        args.route,
        include_scans=args.include_scans,
        include_ablation=args.include_ablation,
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _make_work_root(project_root: Path, work_dir: str | None) -> tuple[Path, bool]:
    """返回 (临时输出根, 是否自动创建/可删除)。"""

    if work_dir is not None:
        path = Path(work_dir).expanduser().resolve()
        if path.exists() and any(path.iterdir()):
            raise ReproduceError(f"--work-dir 非空，拒绝覆盖：{path}")
        path.mkdir(parents=True, exist_ok=True)
        return path, False

    candidates: list[Path] = []
    env_tmp = os.environ.get("FRUIT17_REPRO_TMP")
    if env_tmp:
        candidates.append(Path(env_tmp))
    candidates.append(Path(tempfile.gettempdir()))
    candidates.append(project_root.parent)
    for base in candidates:
        try:
            path = Path(tempfile.mkdtemp(prefix="fruit17_repro_", dir=str(base)))
            return path, True
        except OSError:
            continue
    raise ReproduceError("找不到可创建的临时目录；可用 --work-dir 指定一个空目录")


@contextmanager
def _temporary_env(**updates: str) -> Iterator[None]:
    old = {key: os.environ.get(key) for key in updates}
    os.environ.update(updates)
    try:
        yield
    finally:
        for key, previous in old.items():
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous


def _log_verdict(log_path: Path) -> tuple[str, bool]:
    """只看最后一段 run：返回 (verdict, end_ok)。"""

    if not log_path.is_file():
        return "NO_LOG", False
    text = log_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if " START name=" in line and line.startswith("[eval] ")]
    if not starts:
        return "NO_START", False
    block = lines[starts[-1] :]
    joined = "\n".join(block)
    if "REPRO_FAIL" in joined:
        verdict = "REPRO_FAIL"
    elif "REPRO_OK" in joined:
        verdict = "REPRO_OK"
    else:
        verdict = "NO_VERDICT"
    end_ok = False
    for line in block[1:]:
        if line.startswith("[eval] ") and " END status=ok " in line:
            end_ok = True
    return verdict, end_ok


def _num(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def compare_reproduced(
    original: dict[str, Any], reproduced: dict[str, Any], log_verdict: str, end_ok: bool
) -> dict[str, Any]:
    """G3 抽检判定：只把 test_acc 差异 ≤0.01 和本次 log 的 REPRO_OK 当硬条件。"""

    problems: list[str] = []
    notes: list[str] = []
    orig_acc = _num(original.get("test_acc"))
    new_acc = _num(reproduced.get("test_acc"))
    diff = None if orig_acc is None or new_acc is None else abs(new_acc - orig_acc)
    if diff is None:
        problems.append("test_acc 不是有限数值")
    elif diff > REPRO_TOL + 1e-12:
        problems.append(f"test_acc 差异 {diff:.6f} > {REPRO_TOL}")
    if log_verdict != "REPRO_OK":
        problems.append(f"重跑日志判定为 {log_verdict}，不是 REPRO_OK")
    if not end_ok:
        problems.append("重跑日志没有 END status=ok")
    if reproduced.get("is_stub") is not False:
        problems.append(f"重跑结果 is_stub={reproduced.get('is_stub')!r}")
    for key in (
        "route",
        "aug",
        "tag",
        "seed",
        "split_version",
        "config",
        "threads",
        "hardware",
        "n_train",
        "n_val",
        "n_test",
        "env",
    ):
        if original.get(key) != reproduced.get(key):
            problems.append(f"{key} 不一致：原始 {original.get(key)!r} / 重跑 {reproduced.get(key)!r}")

    for key in ("val_acc", "train_acc"):
        diff_key = f"abs_diff_{key}"
        a, b = _num(original.get(key)), _num(reproduced.get(key))
        if a is not None and b is not None:
            notes.append(f"{diff_key}={abs(a - b):.12g}")
            if abs(a - b) > REPRO_TOL:
                notes.append(f"{key} 差异超过 {REPRO_TOL}（不作为 G3 硬条件，仅提醒）")

    return {
        "pass": not problems,
        "problems": problems,
        "test_acc_abs_diff": diff,
        "within_tol": diff is not None and diff <= REPRO_TOL + 1e-12,
        "log_verdict": log_verdict,
        "end_status_ok": end_ok,
        "notes": notes,
    }


def _list_candidates(root: Path) -> int:
    report = validate_metrics(root, require_complete=False, check_logs=False)
    print("22 个正式指标（--names 的合法名称）：")
    for spec in SPECS:
        state = "official" if spec.name in report.official else (
            "stub" if spec.name in report.stubs else "missing"
        )
        env = report.official.get(spec.name, {}).get("env", "")
        print(f"  {spec.name:<28} {spec.family:<8} {state:<8} {env}")
    return 0


def run_reproduction(
    project_root: str | Path | None = None,
    names: Sequence[str] | None = None,
    *,
    route: str | None = None,
    expect_python: str | None = None,
    data_root: str | None = None,
    work_dir: str | None = None,
    keep_temp: bool = False,
    dry_run: bool = False,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT
    if names is None:
        if route is None:
            raise ReproduceError("内部调用需给 names 或 route")
        names = _default_names(route, include_scans=False, include_ablation=False)
    names = list(names)
    if not names:
        raise ReproduceError("没有选中任何要复现的指标")

    report = validate_metrics(root, require_complete=False, check_logs=True)
    if report.errors:
        raise ReproduceError("静态校验不通过，先修指标：\n" + "\n".join(
            f"[ERROR] {i.code} ({i.where}): {i.message}" for i in report.errors
        ))
    missing_sel = [n for n in names if n not in report.official]
    if missing_sel:
        raise ReproduceError(f"这些指标还不存在或校验未通过：{missing_sel}")
    specs: list[MetricSpec] = [SPECS_BY_NAME[n] for n in names]
    envs = {report.official[n].get("env") for n in names}
    if len(envs) != 1:
        raise ReproduceError(
            "所选指标来自多套 env，不能在同一解释器里复现；请按 --route 分两次运行。"
            f"实际 envs={sorted(str(e) for e in envs)}"
        )
    expected_env = next(iter(envs))
    actual_env = current_env_string()
    actual_python = platform.python_version()
    env_matches = actual_env == expected_env
    python_matches = expect_python is None or actual_python == expect_python

    print(f"[D reproduce] selected={names}")
    print(f"[D reproduce] expected_env={expected_env}")
    print(f"[D reproduce] current_env ={actual_env}  python={actual_python}")
    if not env_matches:
        print("[D reproduce] WARNING: 当前解释器的 env 串与指标不一致；正式复现会拒绝运行。")
    if not python_matches:
        print(f"[D reproduce] WARNING: 当前 Python {actual_python} 与 --expect-python {expect_python} 不一致。")
    if dry_run:
        print("[D reproduce] dry-run：未创建临时目录，未运行 run_experiment。")
        return {
            "dry_run": True,
            "selected": names,
            "expected_env": expected_env,
            "current_env": actual_env,
            "python": actual_python,
            "env_matches": env_matches,
            "python_matches": python_matches,
        }
    if not env_matches:
        raise ReproduceError(
            "当前环境的 env 串与指标不一致；请切到该路线对应的 venv 再跑（C 的 3.14.5 或 B 的 CNN 环境）。"
        )
    if not python_matches:
        raise ReproduceError(
            f"当前 Python {actual_python} ≠ --expect-python {expect_python}；请切到对应 Python 再跑。"
        )
    if data_root:
        dr = Path(data_root).expanduser().resolve()
        if not (dr / "fruits").is_dir():
            raise ReproduceError(f"--data-root 下找不到 fruits/：{dr}")

    work_root, auto_created = _make_work_root(root, work_dir)
    wrote_report = False
    summary: dict[str, Any] = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "project_root": str(root),
        "python": actual_python,
        "env": actual_env,
        "selected": names,
        "criterion": f"same config + same env + threads=4; abs(reproduced test_acc - original test_acc) <= {REPRO_TOL}; rerun log REPRO_OK",
        "results": [],
        "work_root": str(work_root),
        "work_root_auto_created": auto_created,
    }
    try:
        from ..a_data.evaluator import run_experiment

        for spec, name in zip(specs, names):
            original = report.official[name]
            src_cfg = root / spec.config_relpath
            dst_cfg = work_root / spec.config_relpath
            dst_cfg.parent.mkdir(parents=True, exist_ok=True)
            if src_cfg.is_file():
                shutil.copy2(src_cfg, dst_cfg)
            print(f"\n[D reproduce] running {name} ...")
            record: dict[str, Any] = {
                "name": name,
                "route": spec.route,
                "aug": spec.aug,
                "seed": spec.seed,
                "tag": spec.tag,
                "original_test_acc": original.get("test_acc"),
            }
            env_updates = {"FRUIT17_OUT_ROOT": str(work_root)}
            if data_root:
                env_updates["FRUIT17_DATA_ROOT"] = str(Path(data_root).expanduser().resolve())
            try:
                with _temporary_env(**env_updates):
                    returned = run_experiment(
                        spec.route,
                        spec.aug,
                        spec.seed,
                        tag=spec.tag,
                        config_path=str(dst_cfg),
                    )
                out_metric = work_root / "results" / "metrics" / spec.filename
                reproduced = json.loads(out_metric.read_text(encoding="utf-8"))
                # run_experiment 的返回值应与落盘 JSON 一致；以落盘为准，顺便记录是否一致。
                record["returned_equals_file"] = returned == reproduced
                record["reproduced_test_acc"] = reproduced.get("test_acc")
                verdict, end_ok = _log_verdict(work_root / "logs" / f"{spec.name}.log")
                record.update(compare_reproduced(original, reproduced, verdict, end_ok))
            except Exception as exc:  # noqa: BLE001 - 失败要进报告，不能中断其余条目
                record["pass"] = False
                record["problems"] = [f"重跑异常：{type(exc).__name__}: {exc}"]
                record["test_acc_abs_diff"] = None
                record["within_tol"] = False
                record["log_verdict"] = "EXCEPTION"
                record["end_status_ok"] = False
                record["notes"] = []
            summary["results"].append(record)
            print(
                f"[D reproduce] {name}: pass={record.get('pass')} "
                f"test_acc_diff={record.get('test_acc_abs_diff')} "
                f"verdict={record.get('log_verdict')}"
            )
            if record.get("problems"):
                for problem in record["problems"]:
                    print("    - " + problem)
        summary["all_pass"] = bool(summary["results"]) and all(r.get("pass") for r in summary["results"])
        if report_path is not None:
            report_file = Path(report_path).expanduser()
            if not report_file.is_absolute():
                report_file = root / report_file
            _write_json(report_file, summary)
            wrote_report = True
            print(f"[D reproduce] 报告写入：{report_file}")
        print(
            f"[D reproduce] 汇总：{sum(1 for r in summary['results'] if r.get('pass'))}/"
            f"{len(summary['results'])} 通过；all_pass={summary['all_pass']}"
        )
        return summary
    finally:
        if auto_created and not keep_temp and summary.get("all_pass"):
            shutil.rmtree(work_root, ignore_errors=True)
            summary["work_root_removed"] = True
        else:
            print(f"[D reproduce] 临时输出保留在：{work_root}")
        if wrote_report and auto_created and not keep_temp and summary.get("all_pass"):
            # 报告里仍记录路径；说明该路径已清理即可。
            summary["work_root_removed"] = True
            if report_path is not None:
                report_file = Path(report_path).expanduser()
                if not report_file.is_absolute():
                    report_file = root / report_file
                _write_json(report_file, summary)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="D：按指标 env 在临时目录复现抽检（不会改原始指标/日志）"
    )
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--route", choices=("cnn", "siftsvm"))
    parser.add_argument("--names", nargs="+", help="指标名（可带 .json；多个用空格或逗号分隔）")
    parser.add_argument("--all", action="store_true", help="该路线全部指标（需配 --route）")
    parser.add_argument("--include-scans", action="store_true", help="默认抽检里加入 n30/n50")
    parser.add_argument("--include-ablation", action="store_true", help="CNN 抽检加入 geo/appear")
    parser.add_argument("--expect-python", default=None, help="要求当前 Python 版本，如 3.14.5")
    parser.add_argument("--data-root", default=None, help="覆盖 FRUIT17_DATA_ROOT（其下须有 fruits/）")
    parser.add_argument("--work-dir", default=None, help="指定一个空目录作为临时输出根（保留）")
    parser.add_argument("--keep-temp", action="store_true", help="成功后也保留临时输出")
    parser.add_argument("--dry-run", action="store_true", help="只显示选中项与环境检查，不运行")
    parser.add_argument("--report", default=None, help="把抽检报告写成 JSON（建议 logs/d_repro_v1.json）")
    parser.add_argument("--list", action="store_true", help="列出 22 个正式指标与当前状态，然后退出")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        root = Path(args.project_root).resolve()
        if args.list:
            return _list_candidates(root)
        names = select_names(args)
        summary = run_reproduction(
            root,
            names,
            route=args.route,
            expect_python=args.expect_python,
            data_root=args.data_root,
            work_dir=args.work_dir,
            keep_temp=args.keep_temp,
            dry_run=args.dry_run,
            report_path=args.report,
        )
        if args.dry_run:
            return 0
        return 0 if summary.get("all_pass") else 1
    except ReproduceError as exc:
        print(f"[D reproduce] FAILED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
