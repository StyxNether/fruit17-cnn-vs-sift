"""角色 D 的备料自测（只用标准库 unittest；在项目根目录运行）：

    python -m unittest discover -s tests -v

测试夹具全部写在临时目录，不碰仓库的 results/、logs/。
"""

from __future__ import annotations

import copy
import csv
import inspect
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.d_eval import charts, package, reproduce, schema, summarize, validate
from src.interfaces import eval_api, stubs

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("split_v1.csv", "split_n30_v1.csv", "split_n40_v1.csv", "split_n50_v1.csv")
AUG_MANIFESTS = ("both_v1.csv", "geo_v1.csv", "appear_v1.csv")


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _copy_c_baseline(root: Path) -> None:
    """复制 C 已完成的 8 个指标及其 config/log，再复制只读清单。"""

    for name in SPLITS:
        _copy(ROOT / "data" / "splits" / name, root / "data" / "splits" / name)
    for name in AUG_MANIFESTS:
        _copy(ROOT / "data" / "augmented" / name, root / "data" / "augmented" / name)
    for pattern in (
        "configs/siftsvm_*.yaml",
        "results/metrics/siftsvm_*.json",
        "logs/siftsvm_*.log",
    ):
        for src in sorted(ROOT.glob(pattern)):
            _copy(src, root / src.relative_to(ROOT))


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _cnn_values(spec: schema.MetricSpec) -> dict[str, float | int]:
    """给完整夹具造确定数值，便于断言 mean/std/gap 与 boundary 的 n40 引用。"""

    idx = schema.MAIN_SEEDS.index(spec.seed) if spec.seed in schema.MAIN_SEEDS else 0
    if spec.family == "scan":
        test_acc = {"n30": 0.60, "n50": 0.65}[spec.tag]
        return {
            "test_acc": test_acc,
            "val_acc": test_acc + 0.05,
            "train_acc": 0.95,
            "train_time_s": 1.5,
            "infer_ms_per_img": 2.5,
            "peak_rss_mb": 250.0,
            "params": 1000,
            "epochs": 10,
        }
    if spec.family == "ablation":
        base = {"geo": 0.75, "appear": 0.85}[spec.tag]
        test_acc = base + 0.01 * idx
        return {
            "test_acc": test_acc,
            "val_acc": test_acc + 0.02,
            "train_acc": 0.98,
            "train_time_s": 8.0 + idx,
            "infer_ms_per_img": 4.0 + idx,
            "peak_rss_mb": 140.0 + idx,
            "params": 2000,
            "epochs": 15,
        }
    if spec.aug == "noaug":
        return {
            "test_acc": [0.70, 0.80, 0.90][idx],
            "val_acc": [0.75, 0.85, 0.85][idx],
            "train_acc": [1.0, 0.9, 0.8][idx],
            "train_time_s": [1.0, 2.0, 3.0][idx],
            "infer_ms_per_img": [5.0, 6.0, 7.0][idx],
            "peak_rss_mb": [100.0, 200.0, 300.0][idx],
            "params": 1800,
            "epochs": 12,
        }
    return {
        "test_acc": [0.81, 0.82, 0.83][idx],
        "val_acc": [0.83, 0.84, 0.85][idx],
        "train_acc": [0.99, 0.98, 0.97][idx],
        "train_time_s": [10.0, 11.0, 12.0][idx],
        "infer_ms_per_img": [4.0, 5.0, 6.0][idx],
        "peak_rss_mb": [150.0, 160.0, 170.0][idx],
        "params": 2200,
        "epochs": 20,
    }


def _make_cnn_artifact(
    root: Path, spec: schema.MetricSpec, counts: tuple[int, int, int]
) -> None:
    values = _cnn_values(spec)
    env = "torch=2.15.0;cv2=5.1.0;numpy=2.5.1;sklearn=1.9.0"
    metric = {
        "schema_version": schema.SCHEMA_VERSION,
        "route": spec.route,
        "aug": spec.aug,
        "tag": spec.tag,
        "seed": spec.seed,
        "split_version": spec.split_version,
        "config": spec.config_relpath,
        "env": env,
        "is_stub": False,
        "n_train": counts[0],
        "n_val": counts[1],
        "n_test": counts[2],
        "train_acc": values["train_acc"],
        "val_acc": values["val_acc"],
        "test_acc": values["test_acc"],
        "train_time_s": values["train_time_s"],
        "infer_ms_per_img": values["infer_ms_per_img"],
        "peak_rss_mb": values["peak_rss_mb"],
        "params": values["params"],
        "epochs": values["epochs"],
        "hardware": "cpu",
        "threads": 4,
        "timestamp": "2026-12-26T20:00:00+08:00",
    }
    _write_text(
        root / spec.config_relpath,
        "\n".join(
            [
                "# D 自测用合成配置（只在临时目录使用，不进正式结果）",
                "route: cnn",
                f"aug: {spec.aug}",
                f"seed: {spec.seed}",
                f'tag: "{spec.tag}"',
                f"split_version: {spec.split_version}",
                "lr: 0.001",
                "epochs: 20",
                "batch_size: 32",
                "weight_decay: 0.0001",
                "dropout: 0.3",
                "",
            ]
        ),
    )
    _write_text(
        root / "results" / "metrics" / spec.filename,
        json.dumps(metric, ensure_ascii=False, indent=2) + "\n",
    )
    ts = "2026-12-26T20:00:00+08:00"
    t, m, r = values["train_time_s"], values["infer_ms_per_img"], values["peak_rss_mb"]
    repeat = (
        f"[eval] repeat {{i}}/3 train_time_s={t!r} infer_ms_per_img={m!r} "
        f"peak_train_mb={r!r} peak_infer_mb={r!r} test_acc={values['test_acc']!r}"
    )
    first_extra = f" val_acc={values['val_acc']!r} train_acc_orig={values['train_acc']!r}"
    lines = [
        f'[eval] {ts} START name={spec.name} route=cnn aug={spec.aug} tag="{spec.tag}" '
        f"seed={spec.seed} split_version={spec.split_version} config={spec.config_relpath} is_stub=pending",
        f"[eval] n_train={counts[0]} n_val={counts[1]} n_test={counts[2]}",
        f"[eval] env={env} threads=4",
        repeat.format(i=1) + first_extra,
        repeat.format(i=2),
        repeat.format(i=3),
        f"[eval] median train_time_s={t!r} infer_ms_per_img={m!r} peak_rss_mb={r!r} is_stub=false",
        f"[eval] REPRO_OK spread=0.0 test_acc=[{values['test_acc']!r}, {values['test_acc']!r}, {values['test_acc']!r}]",
        f"[eval] params={values['params']} epochs={values['epochs']}",
        f"[eval] metrics=results/metrics/{spec.filename} log=logs/{spec.name}.log",
        f"[eval] {ts} END status=ok total_time_s=1.0",
        "",
    ]
    _write_text(root / "logs" / f"{spec.name}.log", "\n".join(lines))


def _make_complete_project(root: Path) -> None:
    _copy_c_baseline(root)
    counts, issues = validate.expected_sample_counts(root)
    if issues:
        raise AssertionError(f"夹具清单读取失败：{issues}")
    for spec in schema.SPECS:
        if spec.route == "cnn":
            _make_cnn_artifact(root, spec, counts[spec.name])


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class TestManifestAndValidation(unittest.TestCase):
    def test_expected_manifest_is_22(self) -> None:
        specs = schema.expected_specs()
        self.assertEqual(len(specs), 22)
        self.assertEqual(sum(1 for s in specs if s.family == "main"), 12)
        self.assertEqual(sum(1 for s in specs if s.family == "scan"), 4)
        self.assertEqual(sum(1 for s in specs if s.family == "ablation"), 6)
        self.assertEqual(len({s.name for s in specs}), 22)
        self.assertEqual(len(schema.REQUIRED_FIELDS), 23)

    def test_c_only_snapshot_passes_partial_validation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="d_eval_test_") as tmp:
            root = Path(tmp)
            _copy_c_baseline(root)
            report = validate.validate_metrics(root, require_complete=False)
            self.assertEqual(report.errors, [])
            self.assertEqual(len(report.official), 8)
            self.assertEqual(len(report.missing), 14)
            self.assertEqual(report.stubs, [])
            strict = validate.validate_metrics(root, require_complete=True)
            self.assertGreater(len(strict.errors), 0)

    def test_bad_sample_count_is_caught(self) -> None:
        with tempfile.TemporaryDirectory(prefix="d_eval_test_") as tmp:
            root = Path(tmp)
            _copy_c_baseline(root)
            metric_path = root / "results" / "metrics" / "siftsvm_aug_s101.json"
            metric = json.loads(metric_path.read_text(encoding="utf-8"))
            metric["n_test"] = 95
            metric_path.write_text(json.dumps(metric, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            report = validate.validate_metrics(root, require_complete=False)
            self.assertIn("SAMPLE_COUNT", {i.code for i in report.errors})
            self.assertFalse(report.ok)

    def test_config_and_repro_failure_are_caught(self) -> None:
        with tempfile.TemporaryDirectory(prefix="d_eval_test_") as tmp:
            root = Path(tmp)
            _copy_c_baseline(root)
            cfg = root / "configs" / "siftsvm_aug_s101.yaml"
            cfg.write_text(
                cfg.read_text(encoding="utf-8").replace("aug: aug", "aug: noaug", 1),
                encoding="utf-8",
            )
            log = root / "logs" / "siftsvm_aug_s101.log"
            text = log.read_text(encoding="utf-8")
            log.write_text(text.replace("REPRO_OK", "REPRO_FAIL", 1), encoding="utf-8")
            report = validate.validate_metrics(root, require_complete=False)
            codes = {i.code for i in report.errors}
            self.assertIn("CONFIG_MISMATCH", codes)
            self.assertIn("REPRO_FAIL", codes)

    def test_stub_metrics_are_skipped_by_validation_and_summary(self) -> None:
        with tempfile.TemporaryDirectory(prefix="d_eval_test_") as tmp:
            root = Path(tmp)
            _copy_c_baseline(root)
            with patch.dict("os.environ", {"FRUIT17_OUT_ROOT": str(root)}):
                stubs.run_experiment("cnn", "noaug", 101)
            report = validate.validate_metrics(root, require_complete=False)
            self.assertEqual(report.errors, [])
            self.assertIn("cnn_noaug_s101", report.stubs)
            self.assertNotIn("cnn_noaug_s101", report.official)
            preview = root / "preview"
            tables = summarize.summarize_project(root, strict=False, output_dir=preview)
            self.assertFalse(any(r["route"] == "cnn" for r in tables["compare"]))
            self.assertEqual(len(tables["compare"]), 2)
            self.assertIn("已按 `is_stub=true` 跳过", (preview / "compare_v1.md").read_text(encoding="utf-8"))

    def test_all_stub_snapshot_is_skipped(self) -> None:
        """按看板要求用 stubs.stub_run_experiment 造全 22 个桩指标：全部不进表。"""

        with tempfile.TemporaryDirectory(prefix="d_eval_test_") as tmp:
            root = Path(tmp)
            for name in SPLITS:
                _copy(ROOT / "data" / "splits" / name, root / "data" / "splits" / name)
            for name in AUG_MANIFESTS:
                _copy(ROOT / "data" / "augmented" / name, root / "data" / "augmented" / name)
            with patch.dict("os.environ", {"FRUIT17_OUT_ROOT": str(root)}):
                for spec in schema.SPECS:
                    stubs.run_experiment(spec.route, spec.aug, spec.seed, tag=spec.tag)
            report = validate.validate_metrics(root, require_complete=False)
            self.assertEqual(report.errors, [])
            self.assertEqual(report.official, {})
            self.assertEqual(len(report.stubs), 22)
            tables = summarize.summarize_project(root, strict=False, output_dir=root / "preview")
            self.assertEqual(tables, {"compare": [], "boundary": [], "ablation": []})
            md = (root / "preview" / "boundary_v1.md").read_text(encoding="utf-8")
            self.assertIn("跳过 22 个桩指标", md)


class TestSummaryAndCharts(unittest.TestCase):
    def test_public_summarize_and_exact_aggregates(self) -> None:
        with tempfile.TemporaryDirectory(prefix="d_eval_test_") as tmp:
            root = Path(tmp)
            _make_complete_project(root)
            report = validate.validate_metrics(root, require_complete=True)
            self.assertEqual(report.errors, [])
            self.assertEqual(report.warnings, [])
            self.assertTrue(report.complete)
            with patch.object(summarize, "PROJECT_ROOT", root):
                summarize.summarize()
            compare = _read_csv(root / "results" / "tables" / "compare_v1.csv")
            self.assertEqual(len(compare), 4)
            cnn_noaug = next(r for r in compare if r["route"] == "cnn" and r["aug"] == "noaug")
            self.assertAlmostEqual(float(cnn_noaug["test_acc_mean"]), 0.8, places=9)
            self.assertAlmostEqual(float(cnn_noaug["test_acc_std"]), 0.1, places=9)
            self.assertAlmostEqual(float(cnn_noaug["train_test_gap_mean"]), 0.1, places=9)
            self.assertAlmostEqual(float(cnn_noaug["train_time_s_mean"]), 2.0, places=9)
            cnn_aug = next(r for r in compare if r["route"] == "cnn" and r["aug"] == "aug")
            self.assertAlmostEqual(float(cnn_aug["test_acc_mean"]), 0.82, places=9)
            self.assertAlmostEqual(float(cnn_aug["test_acc_std"]), 0.01, places=9)
            self.assertAlmostEqual(float(cnn_aug["train_test_gap_mean"]), 0.16, places=9)
            self.assertEqual(cnn_aug["n_seeds"], "3")

            boundary = _read_csv(root / "results" / "tables" / "boundary_v1.csv")
            self.assertEqual(len(boundary), 6)
            n40 = next(r for r in boundary if r["route"] == "cnn" and r["tag"] == "n40")
            self.assertEqual(n40["source"], "cnn_noaug_s101.json")
            self.assertEqual(n40["n_seeds"], "1")
            self.assertAlmostEqual(float(n40["test_acc"]), 0.70, places=9)
            n30 = next(r for r in boundary if r["route"] == "cnn" and r["tag"] == "n30")
            self.assertEqual(n30["source"], "cnn_noaug_s101_n30.json")
            self.assertAlmostEqual(float(n30["test_acc"]), 0.60, places=9)

            ablation = _read_csv(root / "results" / "tables" / "ablation_v1.csv")
            self.assertEqual(len(ablation), 2)
            geo = next(r for r in ablation if r["tag"] == "geo")
            appear = next(r for r in ablation if r["tag"] == "appear")
            self.assertAlmostEqual(float(geo["test_acc_mean"]), 0.76, places=9)
            self.assertAlmostEqual(float(appear["test_acc_mean"]), 0.86, places=9)
            self.assertEqual(geo["n_seeds"], "3")

    def test_table_version_is_not_silently_overwritten(self) -> None:
        with tempfile.TemporaryDirectory(prefix="d_eval_test_") as tmp:
            root = Path(tmp)
            _make_complete_project(root)
            summarize.summarize_project(root, strict=True)
            target = root / "results" / "tables" / "compare_v1.csv"
            target.write_text(target.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
            with self.assertRaises(summarize.SummaryBlockedError):
                summarize.summarize_project(root, strict=True)

    def test_charts_generate_three_pngs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="d_eval_test_") as tmp:
            root = Path(tmp)
            _make_complete_project(root)
            summarize.summarize_project(root, strict=True)
            paths = charts.plot_all(root)
            self.assertEqual(len(paths), 3)
            for path in paths:
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 1000)
                self.assertTrue(path.name.endswith("_v1.png"))


class TestReproduceAndPackage(unittest.TestCase):
    def test_reproduce_compare_logic(self) -> None:
        original = json.loads(
            (ROOT / "results" / "metrics" / "siftsvm_noaug_s101.json").read_text(encoding="utf-8")
        )
        same = copy.deepcopy(original)
        result = reproduce.compare_reproduced(original, same, "REPRO_OK", True)
        self.assertTrue(result["pass"])
        self.assertEqual(result["test_acc_abs_diff"], 0.0)
        changed = copy.deepcopy(original)
        changed["test_acc"] = original["test_acc"] + 0.02
        result = reproduce.compare_reproduced(original, changed, "REPRO_OK", True)
        self.assertFalse(result["pass"])
        self.assertFalse(result["within_tol"])
        result = reproduce.compare_reproduced(original, same, "REPRO_FAIL", True)
        self.assertFalse(result["pass"])

    def test_reproduce_dry_run_selection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="d_eval_test_") as tmp:
            root = Path(tmp)
            _copy_c_baseline(root)
            original = json.loads(
                (root / "results" / "metrics" / "siftsvm_noaug_s101.json").read_text(encoding="utf-8")
            )
            with patch.object(reproduce, "current_env_string", return_value=original["env"]):
                summary = reproduce.run_reproduction(
                    root, ["siftsvm_noaug_s101"], dry_run=True
                )
            self.assertTrue(summary["dry_run"])
            self.assertTrue(summary["env_matches"])
            self.assertEqual(summary["selected"], ["siftsvm_noaug_s101"])

    def test_reproduce_orchestration_with_mock_experiment(self) -> None:
        """用假 run_experiment 把临时输出根、比较、清理与 JSON 报告整条路径跑通。"""

        with tempfile.TemporaryDirectory(prefix="d_eval_test_") as tmp:
            root = Path(tmp)
            _copy_c_baseline(root)
            name = "siftsvm_noaug_s101"
            original_path = root / "results" / "metrics" / f"{name}.json"
            original = json.loads(original_path.read_text(encoding="utf-8"))
            original_log = root / "logs" / f"{name}.log"

            def fake_run_experiment(route, aug, seed, tag="", config_path=None):
                out = Path(os.environ["FRUIT17_OUT_ROOT"])
                metric_path = out / "results" / "metrics" / f"{name}.json"
                log_path = out / "logs" / f"{name}.log"
                metric_path.parent.mkdir(parents=True, exist_ok=True)
                log_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(original_path, metric_path)
                shutil.copy2(original_log, log_path)
                return original

            report_path = root / "logs" / "d_repro_test.json"
            with (
                patch.object(reproduce, "current_env_string", return_value=original["env"]),
                patch("src.a_data.evaluator.run_experiment", side_effect=fake_run_experiment),
            ):
                summary = reproduce.run_reproduction(
                    root,
                    [name],
                    dry_run=False,
                    report_path=report_path,
                )
            self.assertTrue(summary["all_pass"])
            self.assertEqual(len(summary["results"]), 1)
            self.assertEqual(summary["results"][0]["log_verdict"], "REPRO_OK")
            self.assertTrue(report_path.is_file())
            written = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(written["all_pass"])
            self.assertTrue(written.get("work_root_removed"))
            self.assertFalse(Path(summary["work_root"]).exists())

    def test_package_full_fixture(self) -> None:
        with tempfile.TemporaryDirectory(prefix="d_eval_test_") as tmp:
            root = Path(tmp)
            _make_complete_project(root)
            shutil.copytree(
                ROOT / "src",
                root / "src",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            # 真实收口时 B 已交 src/b_cnn/model.py；自测夹具补一个占位文件满足打包门槛。
            _write_text(root / "src" / "b_cnn" / "model.py", "# 自测用 B 模型占位\n")
            summarize.summarize_project(root, strict=True)
            charts.plot_all(root)
            for rel in ("README.md", "docs/团队分工_v1.md", "logs/tuning_siftsvm_v1.md"):
                _copy(ROOT / rel, root / rel)
            _write_text(root / "docs" / "边界分析_v1.md", "# 自测用边界分析占位\n")
            _write_text(root / "logs" / "tuning_cnn_v1.md", "# 自测用 CNN 调参占位\n")

            out = root / package.DEFAULT_PACKAGE_NAME
            result = package.package_submission(root, output_dir=out)
            self.assertFalse(result["dry_run"])
            self.assertTrue((out / "MANIFEST.sha256").is_file())
            self.assertTrue((out / "提交包说明.md").is_file())
            self.assertTrue((out / "src" / "d_eval" / "summarize.py").is_file())
            self.assertTrue((out / "results" / "tables" / "compare_v1.csv").is_file())
            all_files = [p for p in out.rglob("*") if p.is_file()]
            self.assertFalse(any(p.suffix.lower() in {".jpg", ".jpeg"} for p in all_files))
            self.assertFalse(any("个人报告" in str(p) for p in all_files))
            # 打包后仍可对包内 22 个指标做静态校验（包内有 splits、config、logs）
            report = validate.validate_metrics(out, require_complete=True)
            self.assertEqual(report.errors, [])
            self.assertTrue(report.complete)
            # 默认不允许覆盖
            with self.assertRaises(package.PackageBlockedError):
                package.package_submission(root, output_dir=out)


class TestInterfaces(unittest.TestCase):
    def test_summarize_signature_is_frozen(self) -> None:
        self.assertEqual(inspect.signature(eval_api.summarize), inspect.signature(stubs.summarize))
        self.assertEqual(str(inspect.signature(eval_api.summarize)), "() -> None")
        self.assertFalse(getattr(eval_api.summarize, "is_stub", False))


if __name__ == "__main__":
    unittest.main()
