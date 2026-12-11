"""Leakage-free feature preprocessing modules (Z-score scaling & SVD PCA)."""

from __future__ import annotations

import numpy as np


class StandardScaler:
    """Standardize features to zero mean and unit variance using training statistics."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        std[std < 1e-8] = 1.0
        self.std_ = std
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("StandardScaler must be fitted before transform().")
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class PCAProjector:
    """Exact SVD-based Principal Component Analysis fitted strictly on training data."""

    def __init__(self, variance_ratio: float = 0.95) -> None:
        if not (0.0 < variance_ratio <= 1.0):
            raise ValueError("variance_ratio must be in (0, 1].")
        self.variance_ratio = variance_ratio
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None
        self.n_components_: int = 0

    def fit(self, X: np.ndarray) -> "PCAProjector":
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(X, axis=0)
        Xc = X - self.mean_
        _, s, vt = np.linalg.svd(Xc, full_matrices=False)
        variances = (s * s) / max(len(X) - 1, 1)
        total_var = float(np.sum(variances))
        if total_var <= 1e-12:
            self.n_components_ = 1
            self.components_ = vt[:1]
            self.explained_variance_ratio_ = np.array([1.0], dtype=np.float64)
            return self

        ratios = variances / total_var
        cum = np.cumsum(ratios)
        k = int(np.searchsorted(cum, self.variance_ratio) + 1)
        k = max(1, min(k, len(s)))
        self.n_components_ = k
        self.components_ = vt[:k]
        self.explained_variance_ratio_ = ratios[:k]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("PCAProjector must be fitted before transform().")
        Xc = np.asarray(X, dtype=np.float64) - self.mean_
        return Xc @ self.components_.T

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class FeaturePipeline:
    """Composable train-only Z-score standardization with optional PCA projection."""

    def __init__(self, use_pca: bool = False, variance_ratio: float = 0.95) -> None:
        self.use_pca = use_pca
        self.variance_ratio = variance_ratio
        self.scaler_ = StandardScaler()
        self.pca_ = PCAProjector(variance_ratio=variance_ratio) if use_pca else None

    def fit(self, X: np.ndarray) -> "FeaturePipeline":
        Xs = self.scaler_.fit_transform(X)
        if self.pca_ is not None:
            self.pca_.fit(Xs)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler_.transform(X)
        if self.pca_ is not None:
            return self.pca_.transform(Xs)
        return Xs

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
