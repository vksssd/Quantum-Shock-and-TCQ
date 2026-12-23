"""Dataset loading and preprocessing matching the T-CQ paper protocol (Sec. 7.2)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from sklearn.datasets import fetch_openml, load_digits, load_iris, make_moons
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

SEEDS = [42, 123, 7, 99, 2024, 31415, 2718, 1618, 808, 1337]

CACHE_DIR = Path(__file__).resolve().parent / "data_cache"


@dataclass
class SplitData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    source_info: str


def _minmax_pi_scale(
    X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit min-max affine transform to [0, pi] on train fold; apply to val/test without clipping."""
    x_min = X_train.min(axis=0)
    x_max = X_train.max(axis=0)
    span = x_max - x_min
    span = np.where(span == 0.0, 1.0, span)
    scale = np.pi / span
    return (
        (X_train - x_min) * scale,
        (X_val - x_min) * scale,
        (X_test - x_min) * scale,
    )


def _stratified_60_15_25(
    X: np.ndarray, y: np.ndarray, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified 60/15/25 split using seed and seed+10000 as specified in Sec. 7.2."""
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=0.20, stratify=y_tv, random_state=seed + 10000
    )
    return X_train, y_train, X_val, y_val, X_test, y_test


def _load_mnist_3_6_pool() -> Tuple[np.ndarray, np.ndarray, str]:
    """Load 3-vs-6 image pool from OpenML mnist_784 (cached locally), with fallback."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / "mnist_784_3_6.npz"
    if cache_file.exists():
        data = np.load(cache_file)
        return data["X_3"], data["X_6"], "openml_mnist_784_v1_cached"

    try:
        mnist = fetch_openml(
            "mnist_784", version=1, as_frame=False, parser="liac-arff"
        )
        X_all = np.asarray(mnist.data, dtype=np.float32)
        y_all = np.asarray(mnist.target).astype(str)
        X_3 = X_all[y_all == "3"]
        X_6 = X_all[y_all == "6"]
        np.savez_compressed(cache_file, X_3=X_3, X_6=X_6)
        return X_3, X_6, "openml_mnist_784_v1"
    except Exception as exc:
        digits = load_digits()
        X_d = np.asarray(digits.data, dtype=np.float32)
        y_d = np.asarray(digits.target)
        X_3 = X_d[y_d == 3] * (255.0 / 16.0)
        X_6 = X_d[y_d == 6] * (255.0 / 16.0)
        return X_3, X_6, f"fallback_sklearn_digits_3_6 ({type(exc).__name__})"


def load_dataset(name: str, seed: int) -> SplitData:
    """Load and preprocess one dataset ('two_moons', 'iris', 'mnist_3_6') for a given seed."""
    if name == "two_moons":
        X, y_raw = make_moons(n_samples=200, noise=0.15, random_state=seed)
        y = np.where(y_raw == 0, -1.0, 1.0).astype(np.float32)
        X_tr, y_tr, X_va, y_va, X_te, y_te = _stratified_60_15_25(X, y, seed)
        X_tr, X_va, X_te = _minmax_pi_scale(X_tr, X_va, X_te)
        return SplitData(
            X_tr.astype(np.float32),
            y_tr,
            X_va.astype(np.float32),
            y_va,
            X_te.astype(np.float32),
            y_te,
            "sklearn_make_moons_200_0.15",
        )

    if name == "iris":
        iris = load_iris()
        mask = iris.target < 2
        X = iris.data[mask]
        y = np.where(iris.target[mask] == 0, -1.0, 1.0).astype(np.float32)
        X_tr, y_tr, X_va, y_va, X_te, y_te = _stratified_60_15_25(X, y, seed)
        X_tr, X_va, X_te = _minmax_pi_scale(X_tr, X_va, X_te)
        return SplitData(
            X_tr.astype(np.float32),
            y_tr,
            X_va.astype(np.float32),
            y_va,
            X_te.astype(np.float32),
            y_te,
            "sklearn_iris_classes_0_1",
        )

    if name == "mnist_3_6":
        X_3, X_6, src = _load_mnist_3_6_pool()
        rng = np.random.default_rng(seed)
        n_per_class = min(100, len(X_3), len(X_6))
        idx_3 = rng.choice(len(X_3), size=n_per_class, replace=False)
        idx_6 = rng.choice(len(X_6), size=n_per_class, replace=False)
        X_sub = np.vstack([X_3[idx_3], X_6[idx_6]]) / 255.0
        y_sub = np.concatenate(
            [
                np.full(n_per_class, -1.0, dtype=np.float32),
                np.full(n_per_class, 1.0, dtype=np.float32),
            ]
        )
        X_tr, y_tr, X_va, y_va, X_te, y_te = _stratified_60_15_25(X_sub, y_sub, seed)
        pca = PCA(n_components=4, svd_solver="full", random_state=seed)
        X_tr_p = pca.fit_transform(X_tr)
        X_va_p = pca.transform(X_va)
        X_te_p = pca.transform(X_te)
        X_tr_s, X_va_s, X_te_s = _minmax_pi_scale(X_tr_p, X_va_p, X_te_p)
        return SplitData(
            X_tr_s.astype(np.float32),
            y_tr,
            X_va_s.astype(np.float32),
            y_va,
            X_te_s.astype(np.float32),
            y_te,
            src,
        )

    raise ValueError(f"Unknown dataset: {name}")


def get_dataset_summary() -> Dict[str, str]:
    """Quick helper to report source info for all three datasets on seed 42."""
    return {
        ds: load_dataset(ds, 42).source_info
        for ds in ("two_moons", "iris", "mnist_3_6")
    }
