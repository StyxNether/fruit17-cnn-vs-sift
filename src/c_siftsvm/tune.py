"""角色 C 调参脚本（只用训练集 + 验证集，绝不接触测试集）。

用法（项目根目录执行）：
  python -m src.c_siftsvm.tune --stage encode
  python -m src.c_siftsvm.tune --stage svm --encoding vlad --vocab 32
  python -m src.c_siftsvm.tune --stage sift --encoding vlad --vocab 32 --kernel linear --C 10 ...
  python -m src.c_siftsvm.tune --stage final --set key=value ...

描述子按 SIFT 参数缓存在系统临时目录（不写入仓库）；每次调用都会新建模型并重新拟合词典，
与正式实验的模型代码（SiftSvmClassifier）共用同一套特征编码 / 后处理 / SVM 构造逻辑。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import tempfile
import time
from pathlib import Path

import numpy as np

from ..interfaces.data_api import load_image, load_split, load_train
from .features import extract_descriptors, fit_vocabulary, make_sift
from .model import DEFAULTS, SiftSvmClassifier

CACHE_DIR = Path(tempfile.gettempdir()) / "fruit17_c_tune_cache"
RESULTS_PATH = Path(tempfile.gettempdir()) / "fruit17_c_tune_results.json"
SIFT_KEYS = ("nfeatures", "contrast_threshold", "edge_threshold", "sigma", "root_sift")


def sift_tag(cfg: dict) -> str:
    raw = json.dumps({k: cfg[k] for k in SIFT_KEYS}, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def load_descs(samples, cfg: dict, verbose: bool = True) -> list[np.ndarray]:
    """按 SIFT 参数取描述子（带系统临时目录磁盘缓存）。"""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"sift_{sift_tag(cfg)}.pkl"
    cache: dict = {}
    if path.is_file():
        with path.open("rb") as f:
            cache = pickle.load(f)
    missing = [s for s in samples if s.relpath not in cache]
    if missing:
        if verbose:
            print(f"[tune] 提取 SIFT 描述子 {len(missing)} 张（SIFT 参数 {[cfg[k] for k in SIFT_KEYS]}）")
        sift = make_sift(cfg)
        for s in missing:
            cache[s.relpath] = extract_descriptors(
                load_image(s.relpath), sift, bool(cfg["root_sift"])
            )
        with path.open("wb") as f:
            pickle.dump(cache, f)
    return [cache[s.relpath] for s in samples]


_ENC_CACHE: dict = {}


def prepare(cfg: dict, train_descs, val_descs, seed: int):
    """拟合视觉词典并编码（同一编码配置在一次进程内只算一次）。"""
    key = (
        cfg["encoding"],
        int(cfg["vocab_size"]),
        bool(cfg["vlad_intra_norm"]),
        int(cfg["max_vocab_descriptors"]),
        int(cfg["kmeans_n_init"]),
        seed,
        id(train_descs),
    )
    if key not in _ENC_CACHE:
        model = SiftSvmClassifier(cfg)
        model._vocab = fit_vocabulary(
            train_descs,
            vocab_size=int(cfg["vocab_size"]),
            seed=seed,
            max_descriptors=int(cfg["max_vocab_descriptors"]),
            n_init=int(cfg["kmeans_n_init"]),
        )
        x_train = model._encode_all(train_descs)
        x_val = model._encode_all(val_descs)
        _ENC_CACHE[key] = (model, x_train, x_val)
    return _ENC_CACHE[key]


def eval_cfg(cfg: dict, train_descs, y_train, val_descs, y_val, seed: int):
    """返回 (val_acc, n_support_vectors, elapsed_s)。"""
    full = dict(DEFAULTS)
    full.update(cfg)
    t0 = time.perf_counter()
    model, x_train_raw, x_val_raw = prepare(full, train_descs, val_descs, seed)
    model.config = dict(full)
    x_train = model._fit_post(x_train_raw, seed)
    x_val = model._transform_post(x_val_raw)
    svm = model._make_svm()
    svm.fit(x_train, y_train)
    pred = svm.predict(x_val)
    acc = float(np.mean(pred == y_val))
    return acc, int(len(svm.support_)), time.perf_counter() - t0


def append_results(stage: str, rows: list[dict]) -> None:
    data = []
    if RESULTS_PATH.is_file():
        with RESULTS_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
    data.append({"stage": stage, "rows": rows, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    with RESULTS_PATH.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)


def print_rows(rows: list[dict]) -> None:
    rows_sorted = sorted(rows, key=lambda r: -r["val_acc"])
    for r in rows_sorted:
        print(f"[tune] val_acc={r['val_acc']:.4f}  sv={r['n_sv']:4d}  "
              f"t={r['elapsed_s']:.2f}s  {r['desc']}")
    print(f"[tune] best: val_acc={rows_sorted[0]['val_acc']:.4f}  {rows_sorted[0]['desc']}")


def base_sets(seed: int = 101):
    train = load_split("train")
    val = load_split("val")
    return train, np.asarray([s.label for s in train]), val, np.asarray([s.label for s in val])


def override(args) -> dict:
    cfg = {}
    for item in args.set or []:
        key, _, value = item.partition("=")
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = value
        if isinstance(parsed, str) and parsed.lower() in ("none", "null"):
            parsed = None
        cfg[key] = parsed
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["encode", "svm", "sift", "final"], required=True)
    parser.add_argument("--encoding", default="vlad")
    parser.add_argument("--vocab", type=int, default=32)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--set", action="append", help="覆盖配置，如 --set svm_C=10")
    args = parser.parse_args()
    override_cfg = override(args)

    train, y_train, val, y_val = base_sets()
    base_cfg = dict(DEFAULTS)
    base_cfg.update(override_cfg)
    base_cfg["encoding"] = args.encoding
    base_cfg["vocab_size"] = args.vocab

    train_desc = load_descs(train, base_cfg)
    val_desc = load_descs(val, base_cfg)
    rows: list[dict] = []

    if args.stage == "encode":
        grid = []
        for vocab in (64, 128, 256):
            grid.append({"encoding": "bovw", "vocab_size": vocab, "tfidf": True,
                         "svm_kernel": "rbf", "svm_C": 10.0, "scaler": True})
            grid.append({"encoding": "bovw", "vocab_size": vocab, "tfidf": True,
                         "svm_kernel": "linear", "svm_C": 10.0, "scaler": True})
        for vocab in (16, 32, 64):
            grid.append({"encoding": "vlad", "vocab_size": vocab, "vlad_intra_norm": True,
                         "svm_kernel": "linear", "svm_C": 10.0, "scaler": True})
            grid.append({"encoding": "vlad", "vocab_size": vocab, "vlad_intra_norm": True,
                         "svm_kernel": "rbf", "svm_C": 10.0, "scaler": True})
        for g in grid:
            cfg = dict(base_cfg)
            cfg.update(g)
            acc, n_sv, elapsed = eval_cfg(cfg, train_desc, y_train, val_desc, y_val, args.seed)
            desc = (f"enc={cfg['encoding']} K={cfg['vocab_size']} "
                    f"kernel={cfg['svm_kernel']} C={cfg['svm_C']} scaler={cfg['scaler']}")
            rows.append({"val_acc": acc, "n_sv": n_sv, "elapsed_s": elapsed, "desc": desc,
                         "cfg": {k: cfg[k] for k in (*g, *SIFT_KEYS, "tfidf", "vlad_intra_norm",
                                                     "vlad_pca_dim", "svm_gamma", "class_weight")}})

    elif args.stage == "svm":
        variants = []
        for scaler in (True, False):
            for c in (0.1, 1.0, 10.0, 100.0):
                variants.append({"svm_kernel": "linear", "svm_C": c, "scaler": scaler})
            for c in (1.0, 10.0, 100.0):
                variants.append({"svm_kernel": "rbf", "svm_C": c, "scaler": scaler})
        for v in variants:
            cfg = dict(base_cfg)
            cfg.update(v)
            acc, n_sv, elapsed = eval_cfg(cfg, train_desc, y_train, val_desc, y_val, args.seed)
            desc = (f"kernel={cfg['svm_kernel']} C={cfg['svm_C']} scaler={cfg['scaler']} "
                    f"class_weight={cfg['class_weight']} pca={cfg['vlad_pca_dim']} tfidf={cfg['tfidf']}")
            rows.append({"val_acc": acc, "n_sv": n_sv, "elapsed_s": elapsed, "desc": desc,
                         "cfg": {k: cfg[k] for k in DEFAULTS}})

    elif args.stage == "sift":
        variants = []
        for root in (True, False):
            for nfeatures in (0, 150, 300):
                for ct in (0.02, 0.04, 0.06):
                    variants.append({"root_sift": root, "nfeatures": nfeatures,
                                     "contrast_threshold": ct})
        for v in variants:
            cfg = dict(base_cfg)
            cfg.update(v)
            descs_tr = load_descs(train, cfg)
            descs_va = load_descs(val, cfg)
            _ENC_CACHE.clear()
            acc, n_sv, elapsed = eval_cfg(cfg, descs_tr, y_train, descs_va, y_val, args.seed)
            desc = (f"root={cfg['root_sift']} nfeatures={cfg['nfeatures']} "
                    f"contrast={cfg['contrast_threshold']}")
            rows.append({"val_acc": acc, "n_sv": n_sv, "elapsed_s": elapsed, "desc": desc,
                         "cfg": {k: cfg[k] for k in DEFAULTS}})

    elif args.stage == "final":
        # 在同一套超参下评估：noaug / aug(both) / n30 / n40 / n50 的验证集准确率
        cfg = dict(base_cfg)
        acc, n_sv, elapsed = eval_cfg(cfg, train_desc, y_train, val_desc, y_val, args.seed)
        rows.append({"val_acc": acc, "n_sv": n_sv, "elapsed_s": elapsed,
                     "desc": "noaug n=40 (main)", "cfg": {k: cfg[k] for k in DEFAULTS}})
        for n in (30, 50):
            sub = load_split("train", n)
            sub_desc = load_descs(sub, base_cfg)
            y_sub = np.asarray([s.label for s in sub])
            _ENC_CACHE.clear()
            acc, n_sv, elapsed = eval_cfg(cfg, sub_desc, y_sub, val_desc, y_val, args.seed)
            rows.append({"val_acc": acc, "n_sv": n_sv, "elapsed_s": elapsed,
                         "desc": f"noaug n={n}", "cfg": {k: cfg[k] for k in DEFAULTS}})
        aug_train = load_train("both")
        aug_desc = load_descs(aug_train, cfg)
        y_aug = np.asarray([s.label for s in aug_train])
        _ENC_CACHE.clear()
        acc, n_sv, elapsed = eval_cfg(cfg, aug_desc, y_aug, val_desc, y_val, args.seed)
        rows.append({"val_acc": acc, "n_sv": n_sv, "elapsed_s": elapsed,
                     "desc": "aug both n=1000", "cfg": {k: cfg[k] for k in DEFAULTS}})

    print_rows(rows)
    append_results(args.stage, rows)


if __name__ == "__main__":
    main()
