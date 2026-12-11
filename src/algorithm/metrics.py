"""Evaluation metrics and Step-4 reference baselines for direct comparison."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .preprocessing import StandardScaler


@dataclass
class ClassificationMetrics:
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    correct: int
    total: int
    labels: list[str]
    per_class: dict[str, dict[str, float | int]]
    confusion_matrix: list[list[int]]

    def to_dict(self) -> dict[str, object]:
        return {
            "accuracy": round(self.accuracy, 4),
            "macro_precision": round(self.macro_precision, 4),
            "macro_recall": round(self.macro_recall, 4),
            "macro_f1": round(self.macro_f1, 4),
            "correct": self.correct,
            "total": self.total,
            "labels": self.labels,
            "per_class": self.per_class,
            "confusion_matrix": self.confusion_matrix,
        }


def compute_metrics(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str] | None = None,
) -> ClassificationMetrics:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))
    idx_map = {lbl: i for i, lbl in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)

    correct = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == yp:
            correct += 1
        if yt in idx_map and yp in idx_map:
            cm[idx_map[yt], idx_map[yp]] += 1

    total = len(y_true)
    accuracy = correct / total if total else 0.0
    per_class: dict[str, dict[str, float | int]] = {}
    precs, recs, f1s = [], [], []

    for i, lbl in enumerate(labels):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        support = int(cm[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "support": support,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        if support > 0:
            precs.append(prec)
            recs.append(rec)
            f1s.append(f1)

    return ClassificationMetrics(
        accuracy=accuracy,
        macro_precision=float(np.mean(precs)) if precs else 0.0,
        macro_recall=float(np.mean(recs)) if recs else 0.0,
        macro_f1=float(np.mean(f1s)) if f1s else 0.0,
        correct=correct,
        total=total,
        labels=labels,
        per_class=per_class,
        confusion_matrix=cm.tolist(),
    )


class MajorityClassBaseline:
    name = "Majority Class (ZeroR)"

    def __init__(self) -> None:
        self.classes_: list[str] = []
        self.majority_class_: str = ""
        self.priors_: np.ndarray = np.array([])

    def fit(self, X: np.ndarray, y: list[str]) -> "MajorityClassBaseline":
        counts = Counter(y)
        self.classes_ = sorted(counts.keys())
        self.majority_class_ = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        total = len(y)
        self.priors_ = np.array([counts[c] / total for c in self.classes_], dtype=np.float64)
        return self

    def predict(self, X: np.ndarray) -> list[str]:
        return [self.majority_class_ for _ in range(len(X))]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.tile(self.priors_, (len(X), 1))


class NearestCentroidBaseline:
    def __init__(self, name: str = "Nearest Centroid (Step 4)") -> None:
        self.name = name
        self.scaler_ = StandardScaler()
        self.classes_: list[str] = []
        self.centroids_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: list[str]) -> "NearestCentroidBaseline":
        Xs = self.scaler_.fit_transform(X)
        y_arr = np.asarray(y)
        self.classes_ = sorted(set(y))
        self.centroids_ = np.vstack([Xs[y_arr == c].mean(axis=0) for c in self.classes_])
        return self

    def _distances(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler_.transform(X)
        diff = Xs[:, None, :] - self.centroids_[None, :, :]
        return np.sqrt(np.sum(diff * diff, axis=2))

    def predict(self, X: np.ndarray) -> list[str]:
        return [self.classes_[int(i)] for i in np.argmin(self._distances(X), axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = -self._distances(X)
        logits -= np.max(logits, axis=1, keepdims=True)
        exps = np.exp(logits)
        return exps / np.sum(exps, axis=1, keepdims=True)


class GaussianNBBaseline:
    def __init__(self, var_smoothing: float = 0.1, name: str = "Gaussian NB (Step 4)") -> None:
        self.var_smoothing = var_smoothing
        self.name = name
        self.scaler_ = StandardScaler()
        self.classes_: list[str] = []
        self.means_: np.ndarray | None = None
        self.vars_: np.ndarray | None = None
        self.log_priors_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: list[str]) -> "GaussianNBBaseline":
        Xs = self.scaler_.fit_transform(X)
        y_arr = np.asarray(y)
        self.classes_ = sorted(set(y))
        n_total = len(y)
        global_var = np.var(Xs, axis=0) + 1e-6

        means, variances, log_priors = [], [], []
        for cls in self.classes_:
            subset = Xs[y_arr == cls]
            means.append(subset.mean(axis=0))
            if len(subset) > 1:
                var = subset.var(axis=0) + self.var_smoothing * global_var
            else:
                var = global_var * (1.0 + self.var_smoothing)
            variances.append(var)
            log_priors.append(np.log(len(subset) / n_total))

        self.means_ = np.vstack(means)
        self.vars_ = np.vstack(variances)
        self.log_priors_ = np.asarray(log_priors, dtype=np.float64)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler_.transform(X)
        diff = Xs[:, None, :] - self.means_[None, :, :]
        log_det = -0.5 * np.sum(np.log(2.0 * np.pi * self.vars_), axis=1)
        quad = -0.5 * np.sum((diff * diff) / self.vars_[None, :, :], axis=2)
        log_post = self.log_priors_[None, :] + log_det[None, :] + quad
        log_post -= np.max(log_post, axis=1, keepdims=True)
        exps = np.exp(log_post)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> list[str]:
        return [self.classes_[int(i)] for i in np.argmax(self.predict_proba(X), axis=1)]
