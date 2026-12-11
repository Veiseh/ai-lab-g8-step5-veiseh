"""Multi-class One-vs-Rest RBF Kernel Support Vector Machine (SMO Solver).

Main Algorithm for Step 5:
- RBF kernel K(x, z) = exp(-gamma * ||x - z||^2) with adaptive 'scale' heuristic.
- Deterministic Sequential Minimal Optimization (SMO) for the binary dual QP:
      max_alpha  sum(alpha_i) - 0.5 * sum_ij alpha_i alpha_j y_i y_j K(x_i, x_j)
      subject to 0 <= alpha_i <= C_i,   sum_i alpha_i y_i = 0
- Class-balanced regularization C_+, C_- to counteract genre imbalance.
- One-vs-Rest multi-class decision margins, softmax probabilities, and
  confidence-weighted segment-to-track aggregation.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .preprocessing import FeaturePipeline


def rbf_kernel(X: np.ndarray, Y: np.ndarray, gamma: float) -> np.ndarray:
    """Compute the Gaussian RBF Gram matrix K(X, Y) = exp(-gamma * ||x - y||^2)."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    x_norm = np.sum(X * X, axis=1, keepdims=True)
    y_norm = np.sum(Y * Y, axis=1, keepdims=True).T
    sq_dists = np.maximum(0.0, x_norm + y_norm - 2.0 * (X @ Y.T))
    return np.exp(-gamma * sq_dists)


class BinaryRBFSVM:
    """Binary Soft-Margin RBF Kernel SVM trained with deterministic SMO."""

    def __init__(
        self,
        C: float = 2.0,
        gamma: float | str = "scale",
        class_weight: str | None = "balanced",
        tol: float = 1e-3,
        max_passes: int = 25,
        max_iter: int = 1500,
    ) -> None:
        self.C = float(C)
        self.gamma = gamma
        self.class_weight = class_weight
        self.tol = float(tol)
        self.max_passes = int(max_passes)
        self.max_iter = int(max_iter)

        self.gamma_: float = 0.0
        self.support_vectors_: np.ndarray | None = None
        self.support_y_: np.ndarray | None = None
        self.support_alpha_: np.ndarray | None = None
        self.b_: float = 0.0
        self.n_support_: int = 0
        self.n_iter_: int = 0
        self.alpha_all_: np.ndarray | None = None
        self.C_vec_: np.ndarray | None = None

    def _resolve_gamma(self, X: np.ndarray) -> float:
        if isinstance(self.gamma, (int, float)):
            return float(self.gamma)
        n_features = X.shape[1]
        var = float(np.var(X))
        if self.gamma == "scale":
            return 1.0 / max(n_features * var, 1e-8)
        if self.gamma == "auto":
            return 1.0 / max(n_features, 1)
        raise ValueError(f"Unsupported gamma option: {self.gamma}")

    def _build_C_vector(self, y: np.ndarray) -> np.ndarray:
        n = len(y)
        if self.class_weight != "balanced":
            return np.full(n, self.C, dtype=np.float64)
        n_pos = int(np.sum(y == 1.0))
        n_neg = int(np.sum(y == -1.0))
        c_pos = self.C * (n / (2.0 * max(n_pos, 1)))
        c_neg = self.C * (n / (2.0 * max(n_neg, 1)))
        return np.where(y == 1.0, c_pos, c_neg)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BinaryRBFSVM":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n = len(X)
        if set(np.unique(y)) != {-1.0, 1.0}:
            raise ValueError("BinaryRBFSVM requires binary targets in {-1, +1}.")

        self.gamma_ = self._resolve_gamma(X)
        C_vec = self._build_C_vector(y)
        K = rbf_kernel(X, X, self.gamma_)

        alpha = np.zeros(n, dtype=np.float64)
        b = 0.0
        # Maintain cached decision values f = (alpha * y) @ K + b, E = f - y
        f = np.zeros(n, dtype=np.float64)
        E = -y.copy()

        passes = 0
        iters = 0
        eps = 1e-5

        while passes < self.max_passes and iters < self.max_iter:
            num_changed = 0
            for i in range(n):
                r_i = E[i] * y[i]
                violates_kkt = (r_i < -self.tol and alpha[i] < C_vec[i]) or (
                    r_i > self.tol and alpha[i] > 0.0
                )
                if not violates_kkt:
                    continue

                # Deterministic second-choice heuristic: maximize |E_i - E_j|
                diffs = np.abs(E[i] - E)
                diffs[i] = -1.0
                candidates = np.argsort(-diffs)

                updated = False
                for j in candidates[: min(12, n - 1)]:
                    j = int(j)
                    if j == i:
                        continue

                    alpha_i_old = alpha[i]
                    alpha_j_old = alpha[j]

                    if y[i] != y[j]:
                        L = max(0.0, alpha_j_old - alpha_i_old)
                        H = min(C_vec[j], C_vec[i] + alpha_j_old - alpha_i_old)
                    else:
                        L = max(0.0, alpha_i_old + alpha_j_old - C_vec[i])
                        H = min(C_vec[j], alpha_i_old + alpha_j_old)

                    if L >= H - 1e-12:
                        continue

                    eta = 2.0 * K[i, j] - K[i, i] - K[j, j]
                    if eta >= -1e-12:
                        continue

                    alpha_j_new = alpha_j_old - y[j] * (E[i] - E[j]) / eta
                    alpha_j_new = float(np.clip(alpha_j_new, L, H))
                    if abs(alpha_j_new - alpha_j_old) < eps * (alpha_j_new + alpha_j_old + eps):
                        continue

                    alpha_i_new = alpha_i_old + y[i] * y[j] * (alpha_j_old - alpha_j_new)
                    alpha_i_new = float(np.clip(alpha_i_new, 0.0, C_vec[i]))

                    d_i = alpha_i_new - alpha_i_old
                    d_j = alpha_j_new - alpha_j_old

                    b1 = b - E[i] - y[i] * d_i * K[i, i] - y[j] * d_j * K[i, j]
                    b2 = b - E[j] - y[i] * d_i * K[i, j] - y[j] * d_j * K[j, j]

                    if 0.0 < alpha_i_new < C_vec[i]:
                        b_new = b1
                    elif 0.0 < alpha_j_new < C_vec[j]:
                        b_new = b2
                    else:
                        b_new = 0.5 * (b1 + b2)

                    alpha[i] = alpha_i_new
                    alpha[j] = alpha_j_new
                    db = b_new - b
                    b = b_new

                    # Incremental O(n) update of f and E
                    f += y[i] * d_i * K[i] + y[j] * d_j * K[j] + db
                    E = f - y

                    num_changed += 1
                    iters += 1
                    updated = True
                    break

                if iters >= self.max_iter:
                    break
                if not updated:
                    continue

            if num_changed == 0:
                passes += 1
            else:
                passes = 0

        sv_mask = alpha > 1e-6
        if not np.any(sv_mask):
            sv_mask = np.ones(n, dtype=bool)

        self.alpha_all_ = alpha
        self.C_vec_ = C_vec
        self.support_vectors_ = X[sv_mask]
        self.support_y_ = y[sv_mask]
        self.support_alpha_ = alpha[sv_mask]
        self.b_ = float(b)
        self.n_support_ = int(np.sum(sv_mask))
        self.n_iter_ = iters
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.support_vectors_ is None or self.support_alpha_ is None or self.support_y_ is None:
            raise RuntimeError("BinaryRBFSVM must be fitted before decision_function().")
        K = rbf_kernel(X, self.support_vectors_, self.gamma_)
        return K @ (self.support_alpha_ * self.support_y_) + self.b_

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(self.decision_function(X) >= 0.0, 1.0, -1.0)


class OvRKernelSVM:
    """Multi-class One-vs-Rest RBF Kernel SVM with integrated preprocessing."""

    def __init__(
        self,
        C: float = 2.0,
        gamma: float | str = "scale",
        class_weight: str | None = "balanced",
        use_pca: bool = False,
        pca_variance: float = 0.95,
        temperature: float = 1.0,
        name: str = "OvR RBF-SVM (SMO)",
    ) -> None:
        self.C = C
        self.gamma = gamma
        self.class_weight = class_weight
        self.use_pca = use_pca
        self.pca_variance = pca_variance
        self.temperature = temperature
        self.name = name

        self.pipeline_ = FeaturePipeline(use_pca=use_pca, variance_ratio=pca_variance)
        self.classes_: list[str] = []
        self.models_: dict[str, BinaryRBFSVM] = {}

    def fit(self, X: np.ndarray, y: list[str]) -> "OvRKernelSVM":
        Xp = self.pipeline_.fit_transform(X)
        y_arr = np.asarray(y)
        self.classes_ = sorted(set(y))
        self.models_ = {}

        for cls in self.classes_:
            y_bin = np.where(y_arr == cls, 1.0, -1.0)
            clf = BinaryRBFSVM(
                C=self.C,
                gamma=self.gamma,
                class_weight=self.class_weight,
            )
            clf.fit(Xp, y_bin)
            self.models_[cls] = clf
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if not self.models_:
            raise RuntimeError("OvRKernelSVM must be fitted before prediction.")
        Xp = self.pipeline_.transform(X)
        cols = [self.models_[cls].decision_function(Xp) for cls in self.classes_]
        return np.column_stack(cols)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X) / max(self.temperature, 1e-6)
        scores = scores - np.max(scores, axis=1, keepdims=True)
        exps = np.exp(scores)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> list[str]:
        scores = self.decision_function(X)
        indices = np.argmax(scores, axis=1)
        return [self.classes_[int(i)] for i in indices]

    def support_vector_summary(self) -> dict[str, int]:
        return {cls: clf.n_support_ for cls, clf in self.models_.items()}

    def predict_tracks_from_segments(
        self,
        X_segments: np.ndarray,
        track_ids: list[str],
    ) -> dict[str, dict[str, object]]:
        """Aggregate segment-level probabilities to track level via mean probability."""
        probs = self.predict_proba(X_segments)
        grouped: dict[str, list[np.ndarray]] = defaultdict(list)
        for tid, p in zip(track_ids, probs):
            grouped[tid].append(p)

        results: dict[str, dict[str, object]] = {}
        for tid in sorted(grouped.keys()):
            mean_prob = np.mean(np.vstack(grouped[tid]), axis=0)
            best_idx = int(np.argmax(mean_prob))
            results[tid] = {
                "predicted_genre": self.classes_[best_idx],
                "confidence": round(float(mean_prob[best_idx]), 4),
                "class_probabilities": {
                    cls: round(float(p), 4) for cls, p in zip(self.classes_, mean_prob)
                },
            }
        return results
