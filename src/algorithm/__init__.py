"""Modular main algorithm package for Music Genre Classification (Step 5)."""

from .kernel_svm import BinaryRBFSVM, OvRKernelSVM, rbf_kernel
from .metrics import (
    ClassificationMetrics,
    GaussianNBBaseline,
    MajorityClassBaseline,
    NearestCentroidBaseline,
    compute_metrics,
)
from .preprocessing import FeaturePipeline, PCAProjector, StandardScaler

__all__ = [
    "BinaryRBFSVM",
    "ClassificationMetrics",
    "FeaturePipeline",
    "GaussianNBBaseline",
    "MajorityClassBaseline",
    "NearestCentroidBaseline",
    "OvRKernelSVM",
    "PCAProjector",
    "StandardScaler",
    "compute_metrics",
    "rbf_kernel",
]
