"""Unit and property tests for Step 5 main algorithm and audio feature extractor."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from algorithm import (
    BinaryRBFSVM,
    FeaturePipeline,
    OvRKernelSVM,
    PCAProjector,
    StandardScaler,
    compute_metrics,
    rbf_kernel,
)
from prepare_data import ENHANCED_FEATURE_NAMES, extract_enhanced_features


class TestKernelAndPreprocessing(unittest.TestCase):
    def test_rbf_kernel_symmetry_diagonal_and_psd(self) -> None:
        rng = np.random.default_rng(42)
        X = rng.normal(size=(15, 6))
        K = rbf_kernel(X, X, gamma=0.2)
        self.assertEqual(K.shape, (15, 15))
        np.testing.assert_allclose(K, K.T, atol=1e-12)
        np.testing.assert_allclose(np.diag(K), np.ones(15), atol=1e-12)
        eigvals = np.linalg.eigvalsh(K)
        self.assertGreaterEqual(float(np.min(eigvals)), -1e-9)

    def test_standard_scaler_uses_train_stats_only(self) -> None:
        X_train = np.array([[0.0, 10.0], [2.0, 20.0]])
        X_test = np.array([[4.0, 30.0]])
        scaler = StandardScaler().fit(X_train)
        Xt = scaler.transform(X_test)
        np.testing.assert_allclose(Xt, np.array([[3.0, 3.0]]), atol=1e-8)

    def test_pca_projector_preserves_variance_and_shape(self) -> None:
        rng = np.random.default_rng(7)
        base = rng.normal(size=(40, 3))
        X = np.hstack([base, base * 0.5 + 0.01 * rng.normal(size=(40, 3))])
        pca = PCAProjector(variance_ratio=0.95).fit(X)
        Z = pca.transform(X)
        self.assertLessEqual(pca.n_components_, 3)
        self.assertEqual(Z.shape, (40, pca.n_components_))
        self.assertGreaterEqual(float(np.sum(pca.explained_variance_ratio_)), 0.95)


class TestRBFKernelSVM(unittest.TestCase):
    def test_binary_svm_solves_nonlinear_xor_and_satisfies_dual_constraints(self) -> None:
        rng = np.random.default_rng(123)
        pts = []
        labels = []
        centers = [(-2.0, -2.0, 1.0), (2.0, 2.0, 1.0), (-2.0, 2.0, -1.0), (2.0, -2.0, -1.0)]
        for cx, cy, lbl in centers:
            cluster = rng.normal(loc=[cx, cy], scale=0.35, size=(12, 2))
            pts.append(cluster)
            labels.extend([lbl] * 12)
        X = np.vstack(pts)
        y = np.asarray(labels)

        clf = BinaryRBFSVM(C=3.0, gamma=0.5, class_weight="balanced").fit(X, y)
        preds = clf.predict(X)
        acc = float(np.mean(preds == y))
        self.assertEqual(acc, 1.0)

        # Dual feasibility: 0 <= alpha_i <= C_i and sum(alpha_i * y_i) == 0
        self.assertTrue(np.all(clf.alpha_all_ >= -1e-9))
        self.assertTrue(np.all(clf.alpha_all_ <= clf.C_vec_ + 1e-9))
        self.assertAlmostEqual(float(np.sum(clf.alpha_all_ * y)), 0.0, places=4)

    def test_ovr_svm_multiclass_probabilities_and_determinism(self) -> None:
        rng = np.random.default_rng(99)
        X = np.vstack(
            [
                rng.normal(loc=[0, 0, 0], scale=0.3, size=(10, 3)),
                rng.normal(loc=[3, 0, 0], scale=0.3, size=(10, 3)),
                rng.normal(loc=[0, 3, 0], scale=0.3, size=(10, 3)),
            ]
        )
        y = ["classical"] * 10 + ["hiphop"] * 10 + ["rock"] * 10

        m1 = OvRKernelSVM(C=2.0, gamma="scale", use_pca=False).fit(X, y)
        m2 = OvRKernelSVM(C=2.0, gamma="scale", use_pca=False).fit(X, y)
        p1 = m1.predict(X)
        p2 = m2.predict(X)
        self.assertEqual(p1, p2)
        self.assertEqual(p1, y)

        probs = m1.predict_proba(X)
        self.assertEqual(probs.shape, (30, 3))
        np.testing.assert_allclose(np.sum(probs, axis=1), np.ones(30), atol=1e-9)

        agg = m1.predict_tracks_from_segments(X, [f"track_{i // 10}" for i in range(30)])
        self.assertEqual(agg["track_0"]["predicted_genre"], "classical")
        self.assertEqual(agg["track_1"]["predicted_genre"], "hiphop")
        self.assertEqual(agg["track_2"]["predicted_genre"], "rock")


class TestAudioFeatureExtractor(unittest.TestCase):
    def test_enhanced_features_sine_vs_noise(self) -> None:
        sr = 22050
        t = np.linspace(0, 1.0, sr, endpoint=False)
        sine = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
        rng = np.random.default_rng(0)
        noise = rng.normal(0.0, 0.25, size=sr)

        f_sine = extract_enhanced_features(sine, sr)
        f_noise = extract_enhanced_features(noise, sr)

        self.assertEqual(len(f_sine), len(ENHANCED_FEATURE_NAMES))
        self.assertTrue(all(math.isfinite(v) for v in f_sine.values()))
        self.assertTrue(all(math.isfinite(v) for v in f_noise.values()))
        self.assertGreater(f_noise["zcr_mean"], f_sine["zcr_mean"])
        self.assertGreater(f_noise["spectral_flatness_mean"], f_sine["spectral_flatness_mean"])


class TestMetrics(unittest.TestCase):
    def test_compute_metrics_imbalanced(self) -> None:
        y_true = ["hiphop", "hiphop", "hiphop", "blues"]
        y_pred = ["hiphop", "hiphop", "hiphop", "hiphop"]
        m = compute_metrics(y_true, y_pred, labels=["blues", "hiphop"])
        self.assertAlmostEqual(m.accuracy, 0.75)
        self.assertAlmostEqual(m.macro_f1, (0.0 + 2 * 0.75 * 1.0 / 1.75) / 2.0, places=4)


if __name__ == "__main__":
    unittest.main()
