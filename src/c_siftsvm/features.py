"""SIFT 特征提取、视觉词典与特征编码（SIFT + SVM 路线，角色 C）。

流程：统一预处理后的 RGB 图（224x224, uint8）→ 灰度 → SIFT 描述子（可选 RootSIFT）
      → 训练集上拟合的视觉词典（MiniBatchKMeans）→ 特征编码（BoVW 或 VLAD）。
"""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans

DESCRIPTOR_DIM = 128


def make_sift(cfg: dict) -> cv2.SIFT:
    """按配置构造 SIFT 提取器（所有参数在冻结的增强/预处理之外，属路线内部实现）。"""
    return cv2.SIFT_create(
        nfeatures=int(cfg["nfeatures"]),
        contrastThreshold=float(cfg["contrast_threshold"]),
        edgeThreshold=float(cfg["edge_threshold"]),
        sigma=float(cfg["sigma"]),
    )


def extract_descriptors(rgb: np.ndarray, sift, root_sift: bool = True) -> np.ndarray:
    """RGB (H, W, 3) uint8 → SIFT 描述子 (N, 128) float32；无关键点时返回 (0, 128)。"""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    keypoints, desc = sift.detectAndCompute(gray, None)
    if desc is None or len(keypoints) == 0:
        return np.zeros((0, DESCRIPTOR_DIM), dtype=np.float32)
    desc = desc.astype(np.float32, copy=False)
    if root_sift:
        # RootSIFT：L1 归一化后逐元素开方
        desc = np.sqrt(desc / (desc.sum(axis=1, keepdims=True) + 1e-7))
    return desc


def fit_vocabulary(
    desc_list: list[np.ndarray],
    vocab_size: int,
    seed: int,
    max_descriptors: int = 100000,
    n_init: int = 3,
) -> MiniBatchKMeans:
    """只在训练集描述子上拟合视觉词典（MiniBatchKMeans）。

    描述子总数超过 max_descriptors 时用 seed 派生的随机数无放回采样，
    保证同一 seed 下词典完全可复现、且总在训练集上拟合。
    """
    parts = [d for d in desc_list if len(d)]
    if not parts:
        raise ValueError("训练集中没有提取到任何 SIFT 描述子，无法构建视觉词典")
    all_desc = np.concatenate(parts, axis=0)
    if max_descriptors and len(all_desc) > max_descriptors:
        rng = np.random.default_rng(seed)
        keep = rng.choice(len(all_desc), size=int(max_descriptors), replace=False)
        all_desc = all_desc[keep]
    kmeans = MiniBatchKMeans(
        n_clusters=int(vocab_size),
        random_state=seed,
        n_init=int(n_init),
        batch_size=2048,
        max_iter=300,
        reassignment_ratio=0.01,
    )
    kmeans.fit(all_desc)
    return kmeans


def encode_bovw(descs: np.ndarray, vocab: MiniBatchKMeans) -> np.ndarray:
    """BoVW：最近邻词频直方图（未归一化，归一化/TF-IDF 由调用方在训练集上拟合）。"""
    k = int(vocab.n_clusters)
    if len(descs) == 0:
        return np.zeros(k, dtype=np.float32)
    labels = vocab.predict(descs)
    return np.bincount(labels, minlength=k).astype(np.float32)


def encode_vlad(descs: np.ndarray, vocab: MiniBatchKMeans, intra_norm: bool = True) -> np.ndarray:
    """VLAD：每个词收集 (描述子 − 聚类中心) 残差，块内 L2 归一化后整体 L2 归一化。"""
    centers = vocab.cluster_centers_.astype(np.float32, copy=False)
    k, dim = centers.shape
    v = np.zeros((k, dim), dtype=np.float32)
    if len(descs):
        labels = vocab.predict(descs)
        np.add.at(v, labels, descs - centers[labels])
    if intra_norm:
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
    v = v.ravel()
    v /= np.linalg.norm(v) + 1e-9
    return v
