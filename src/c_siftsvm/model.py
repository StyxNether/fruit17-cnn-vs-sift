"""角色 C：SIFT + 视觉词典/特征编码 + SVM 分类器（docs/01 第 2.2 节冻结入口）。

- 类入口：SiftSvmClassifier(config: dict)，config=None 时使用路线默认值。
- fit(train, val, seed)：train 上提取 SIFT → 拟合视觉词典 → 编码 → 训练集上拟合归一化/降维
  → 训练 SVM。val 不参与训练（仅保留接口签名，调参阶段离线用验证集选超参）。
- predict(samples)：逐张走统一预处理 load_image → 同一套 SIFT/编码/归一化流程 → SVM 预测。
- 模型对象暴露 int 属性 params（词典大小 + 支持向量数）与 epochs（固定 0）。
- 不自行计时/算准确率；不缓存跨次运行的特征（评测器每次重复都会新建模型并重新计时）。
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import SVC

from ..interfaces.data_api import load_image
from .features import (
    DESCRIPTOR_DIM,
    encode_bovw,
    encode_vlad,
    extract_descriptors,
    fit_vocabulary,
    make_sift,
)

# 路线默认超参（与 configs/siftsvm_*.yaml 中的键一一对应）
DEFAULTS: dict = {
    "nfeatures": 0,            # 每张图保留的关键点数上限，0 = 不限制
    "contrast_threshold": 0.04,
    "edge_threshold": 10.0,
    "sigma": 1.6,
    "root_sift": True,
    "vocab_size": 64,
    "max_vocab_descriptors": 100000,
    "kmeans_n_init": 3,
    "encoding": "vlad",        # bovw | vlad
    "tfidf": True,             # 仅 bovw：训练集上拟合 TF-IDF
    "vlad_intra_norm": True,
    "vlad_pca_dim": 0,         # 0 = 不做 PCA
    "scaler": True,            # 训练集上拟合 StandardScaler
    "svm_kernel": "linear",    # linear | rbf
    "svm_C": 1.0,
    "svm_gamma": "scale",
    "class_weight": None,      # None | balanced
}

_META_KEYS = ("route", "aug", "seed", "tag", "split_version")


class SiftSvmClassifier:
    """SIFT + 视觉词典/编码 + SVM。"""

    def __init__(self, config: dict | None = None):
        cfg = dict(DEFAULTS)
        if config:
            cfg.update({k: v for k, v in config.items() if k in DEFAULTS})
            unknown = sorted(k for k in config if k not in DEFAULTS and k not in _META_KEYS)
            if unknown:
                print(f"[siftsvm] warning: 忽略未知配置键 {unknown}")
        self.config = cfg
        self.params = 0
        self.epochs = 0

    # ---- 特征编码与后处理 ----
    def _encode(self, desc: np.ndarray) -> np.ndarray:
        cfg = self.config
        if cfg["encoding"] == "bovw":
            return encode_bovw(desc, self._vocab)
        if cfg["encoding"] == "vlad":
            return encode_vlad(desc, self._vocab, bool(cfg["vlad_intra_norm"]))
        raise ValueError(f"未知 encoding：{cfg['encoding']!r}（应为 bovw / vlad）")

    def _encode_all(self, descs: list[np.ndarray]) -> np.ndarray:
        return np.stack([self._encode(d) for d in descs]).astype(np.float32)

    def _fit_post(self, x: np.ndarray, seed: int) -> np.ndarray:
        cfg = self.config
        self._tfidf = None
        self._pca = None
        self._scaler = None
        if cfg["encoding"] == "bovw":
            if cfg["tfidf"]:
                self._tfidf = TfidfTransformer(
                    norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=True
                ).fit(x)
                x = self._tfidf.transform(x)
            else:
                x = normalize(x, norm="l2")
            if hasattr(x, "toarray"):
                x = x.toarray()
        if cfg["encoding"] == "vlad" and int(cfg["vlad_pca_dim"]) > 0:
            dim = min(int(cfg["vlad_pca_dim"]), x.shape[0], x.shape[1])
            self._pca = PCA(n_components=dim, svd_solver="randomized", random_state=seed).fit(x)
            x = normalize(self._pca.transform(x), norm="l2")
        if cfg["scaler"]:
            self._scaler = StandardScaler().fit(x)
            x = self._scaler.transform(x)
        return np.asarray(x, dtype=np.float32)

    def _transform_post(self, x: np.ndarray) -> np.ndarray:
        if self._tfidf is not None:
            x = self._tfidf.transform(x)
        elif self.config["encoding"] == "bovw":
            x = normalize(x, norm="l2")
        if hasattr(x, "toarray"):
            x = x.toarray()
        if self._pca is not None:
            x = normalize(self._pca.transform(x), norm="l2")
        if self._scaler is not None:
            x = self._scaler.transform(x)
        return np.asarray(x, dtype=np.float32)

    def _make_svm(self) -> SVC:
        cfg = self.config
        return SVC(
            kernel=str(cfg["svm_kernel"]),
            C=float(cfg["svm_C"]),
            gamma=cfg["svm_gamma"],
            class_weight=cfg["class_weight"],
        )

    # ---- 冻结接口 ----
    def fit(self, train, val, seed: int) -> None:
        cfg = self.config
        print(f"[siftsvm] fit: n_train={len(train)} seed={seed} config={cfg}")
        sift = make_sift(cfg)
        descs = [
            extract_descriptors(load_image(s.relpath), sift, bool(cfg["root_sift"]))
            for s in train
        ]
        n_desc = sum(len(d) for d in descs)
        print(f"[siftsvm] SIFT descriptors: images={len(descs)} total={n_desc} "
              f"avg={n_desc / max(len(descs), 1):.1f}")

        self._vocab = fit_vocabulary(
            descs,
            vocab_size=int(cfg["vocab_size"]),
            seed=seed,
            max_descriptors=int(cfg["max_vocab_descriptors"]),
            n_init=int(cfg["kmeans_n_init"]),
        )
        x = self._encode_all(descs)
        descs = None  # 释放描述子内存
        x = self._fit_post(x, seed)

        y = np.asarray([s.label for s in train], dtype=np.int64)
        self._svm = self._make_svm()
        self._svm.fit(x, y)
        self.params = int(int(cfg["vocab_size"]) + len(self._svm.support_))
        self.epochs = 0
        print(f"[siftsvm] trained: dim={x.shape[1]} support_vectors={len(self._svm.support_)} "
              f"params={self.params}")

    def predict(self, samples) -> list[int]:
        cfg = self.config
        if self._vocab is None or self._svm is None:
            raise RuntimeError("模型尚未 fit")
        sift = make_sift(cfg)
        descs = [
            extract_descriptors(load_image(s.relpath), sift, bool(cfg["root_sift"]))
            for s in samples
        ]
        x = self._encode_all(descs)
        x = self._transform_post(x)
        return [int(p) for p in self._svm.predict(x)]
