"""Benchmark Step 5 Main Algorithm (OvR RBF-SVM) against Step 4 Baselines.

Runs four leakage-free evaluation protocols:
1. Step 2 Official Holdout Split (10 train / 4 test tracks).
2. 14-Track LOOCV (all 5 genres) and 13-Track LOOCV (4 multi-sample genres).
3. Step 2 Leakage-Free 3-Second Segment Split (100 train / 40 test clips)
   + Confidence-Weighted Track Aggregation (4 test tracks).
4. 14-Fold Leave-One-Track-Out (LOTO) Group CV on all 140 3-second segments
   (130 train / 10 test clips per fold, zero track leakage) + Track Aggregation.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from algorithm import (
    GaussianNBBaseline,
    MajorityClassBaseline,
    NearestCentroidBaseline,
    OvRKernelSVM,
    compute_metrics,
)
from prepare_data import ENHANCED_FEATURE_NAMES, STEP4_FEATURE_NAMES

ALL_GENRES = ["blues", "classical", "hiphop", "jazz", "rock"]
MULTI_SAMPLE_GENRES = ["blues", "classical", "hiphop", "rock"]


def load_csv(
    csv_path: Path, feature_names: list[str]
) -> tuple[list[dict[str, str]], np.ndarray, list[str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    X = np.array(
        [[float(r[c]) for c in feature_names] for r in rows],
        dtype=np.float64,
    )
    y = [r["genre"] for r in rows]
    return rows, X, y


def _time_inference_ms(model, X_test: np.ndarray, repeats: int = 30) -> float:
    t0 = time.perf_counter()
    for _ in range(repeats):
        model.predict(X_test)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return round(elapsed_ms / (repeats * max(len(X_test), 1)), 4)


def run_holdout(
    rows: list[dict[str, str]],
    X_step4: np.ndarray,
    X_step5: np.ndarray,
    y: list[str],
    specs: list[tuple[str, str, Callable[[], object]]],
    eval_labels: list[str],
    aggregate_tracks: bool = False,
) -> dict[str, dict[str, object]]:
    train_idx = [i for i, r in enumerate(rows) if r["split"] == "train"]
    test_idx = [i for i, r in enumerate(rows) if r["split"] == "test"]
    y_train = [y[i] for i in train_idx]
    y_test = [y[i] for i in test_idx]
    test_rows = [rows[i] for i in test_idx]

    out: dict[str, dict[str, object]] = {}
    for key, feat_set, factory in specs:
        X = X_step4 if feat_set == "step4_28" else X_step5
        X_train, X_test = X[train_idx], X[test_idx]
        model = factory()
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        fit_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)
        infer_ms = _time_inference_ms(model, X_test)

        metrics = compute_metrics(y_test, preds, labels=eval_labels).to_dict()
        metrics["model_name"] = getattr(model, "name", key)
        metrics["feature_set"] = feat_set
        metrics["n_features"] = int(X.shape[1])
        metrics["fit_ms"] = fit_ms
        metrics["inference_ms_per_sample"] = infer_ms
        if isinstance(model, OvRKernelSVM):
            metrics["support_vectors_per_class"] = model.support_vector_summary()

        if aggregate_tracks:
            track_probs: dict[str, list[np.ndarray]] = defaultdict(list)
            track_true: dict[str, str] = {}
            for r, yt, pv in zip(test_rows, y_test, probs):
                track_probs[r["file_name"]].append(pv)
                track_true[r["file_name"]] = yt
            t_true, t_pred = [], []
            for fname in sorted(track_probs.keys()):
                mean_p = np.mean(np.vstack(track_probs[fname]), axis=0)
                t_true.append(track_true[fname])
                t_pred.append(model.classes_[int(np.argmax(mean_p))])
            t_metrics = compute_metrics(t_true, t_pred, labels=eval_labels).to_dict()
            metrics["track_level_aggregation"] = {
                "accuracy": t_metrics["accuracy"],
                "macro_f1": t_metrics["macro_f1"],
                "correct": t_metrics["correct"],
                "total": t_metrics["total"],
            }

        out[key] = metrics
    return out


def run_track_loocv(
    rows: list[dict[str, str]],
    X_step4: np.ndarray,
    X_step5: np.ndarray,
    y: list[str],
    specs: list[tuple[str, str, Callable[[], object]]],
    eval_labels: list[str],
    exclude_genre: str | None = None,
) -> dict[str, dict[str, object]]:
    keep = [i for i, g in enumerate(y) if g != exclude_genre]
    X4 = X_step4[keep]
    X5 = X_step5[keep]
    y_sub = [y[i] for i in keep]
    n = len(keep)

    out: dict[str, dict[str, object]] = {}
    for key, feat_set, factory in specs:
        X = X4 if feat_set == "step4_28" else X5
        preds: list[str] = []
        model_name = key
        t0 = time.perf_counter()
        for i in range(n):
            tr = [j for j in range(n) if j != i]
            model = factory()
            model_name = getattr(model, "name", key)
            model.fit(X[tr], [y_sub[j] for j in tr])
            preds.append(model.predict(X[i : i + 1])[0])
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        m = compute_metrics(y_sub, preds, labels=eval_labels).to_dict()
        m["model_name"] = model_name
        m["feature_set"] = feat_set
        m["n_features"] = int(X.shape[1])
        m["total_cv_ms"] = elapsed_ms
        out[key] = m
    return out


def run_loto_segment_cv(
    rows_3s: list[dict[str, str]],
    X_step4: np.ndarray,
    X_step5: np.ndarray,
    y_3s: list[str],
    specs: list[tuple[str, str, Callable[[], object]]],
    exclude_genre: str | None = None,
) -> tuple[dict[str, dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Leave-One-Track-Out Group CV on 3-second segments (zero track leakage)."""
    keep = [i for i, g in enumerate(y_3s) if g != exclude_genre]
    rows_sub = [rows_3s[i] for i in keep]
    X4 = X_step4[keep]
    X5 = X_step5[keep]
    y_sub = [y_3s[i] for i in keep]
    eval_labels = MULTI_SAMPLE_GENRES if exclude_genre == "jazz" else ALL_GENRES

    unique_tracks = sorted({r["file_name"] for r in rows_sub})
    out: dict[str, dict[str, object]] = {}
    seg_records: list[dict[str, object]] = []
    track_records: list[dict[str, object]] = []

    for key, feat_set, factory in specs:
        X = X4 if feat_set == "step4_28" else X5
        seg_true: list[str] = []
        seg_pred: list[str] = []
        tr_true: list[str] = []
        tr_pred: list[str] = []
        sv_counts: list[float] = []
        model_name = key
        t0 = time.perf_counter()

        for held_track in unique_tracks:
            tr_idx = [i for i, r in enumerate(rows_sub) if r["file_name"] != held_track]
            te_idx = [i for i, r in enumerate(rows_sub) if r["file_name"] == held_track]

            model = factory()
            model_name = getattr(model, "name", key)
            model.fit(X[tr_idx], [y_sub[i] for i in tr_idx])

            if isinstance(model, OvRKernelSVM):
                sv_counts.append(float(np.mean(list(model.support_vector_summary().values()))))

            preds = model.predict(X[te_idx])
            probs = model.predict_proba(X[te_idx])
            true_genre = y_sub[te_idx[0]]

            for idx, yp, pv in zip(te_idx, preds, probs):
                seg_true.append(y_sub[idx])
                seg_pred.append(yp)
                if exclude_genre is None:
                    seg_records.append(
                        {
                            "model_key": key,
                            "model_name": model_name,
                            "segment_id": rows_sub[idx]["segment_id"],
                            "file_name": held_track,
                            "true_genre": y_sub[idx],
                            "predicted_genre": yp,
                            "correct": int(y_sub[idx] == yp),
                            "confidence": round(float(np.max(pv)), 4),
                        }
                    )

            # Confidence-weighted probability aggregation at track level
            mean_prob = np.mean(probs, axis=0)
            agg_pred = model.classes_[int(np.argmax(mean_prob))]
            tr_true.append(true_genre)
            tr_pred.append(agg_pred)
            if exclude_genre is None:
                votes = Counter(preds)
                track_records.append(
                    {
                        "model_key": key,
                        "model_name": model_name,
                        "file_name": held_track,
                        "true_genre": true_genre,
                        "predicted_genre": agg_pred,
                        "correct": int(true_genre == agg_pred),
                        "mean_confidence": round(float(np.max(mean_prob)), 4),
                        "segment_accuracy": round(
                            sum(1 for yp in preds if yp == true_genre) / len(preds), 4
                        ),
                        "segment_votes": json.dumps(dict(sorted(votes.items()))),
                    }
                )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        seg_m = compute_metrics(seg_true, seg_pred, labels=eval_labels).to_dict()
        tr_m = compute_metrics(tr_true, tr_pred, labels=eval_labels).to_dict()
        entry: dict[str, object] = {
            "model_name": model_name,
            "feature_set": feat_set,
            "n_features": int(X.shape[1]),
            "total_cv_ms": elapsed_ms,
            "segment_level": seg_m,
            "track_level_aggregation": tr_m,
        }
        if sv_counts:
            entry["mean_support_vectors_per_binary_svm"] = round(float(np.mean(sv_counts)), 2)
        out[key] = entry

    return out, seg_records, track_records


def run_hyperparameter_sensitivity(
    rows_3s: list[dict[str, str]],
    X_step5: np.ndarray,
    y_3s: list[str],
) -> list[dict[str, object]]:
    """Measure LOTO Group CV Macro-F1 & support vector count across C values."""
    c_values = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    unique_tracks = sorted({r["file_name"] for r in rows_3s})
    curve: list[dict[str, object]] = []

    for c_val in c_values:
        seg_true, seg_pred = [], []
        tr_true, tr_pred = [], []
        sv_counts = []
        for held_track in unique_tracks:
            tr_idx = [i for i, r in enumerate(rows_3s) if r["file_name"] != held_track]
            te_idx = [i for i, r in enumerate(rows_3s) if r["file_name"] == held_track]
            model = OvRKernelSVM(
                C=c_val,
                gamma="scale",
                class_weight="balanced",
                use_pca=True,
                pca_variance=0.95,
            )
            model.fit(X_step5[tr_idx], [y_3s[i] for i in tr_idx])
            sv_counts.append(float(np.mean(list(model.support_vector_summary().values()))))
            preds = model.predict(X_step5[te_idx])
            probs = model.predict_proba(X_step5[te_idx])
            seg_true.extend([y_3s[i] for i in te_idx])
            seg_pred.extend(preds)
            tr_true.append(y_3s[te_idx[0]])
            tr_pred.append(model.classes_[int(np.argmax(np.mean(probs, axis=0)))])

        seg_m = compute_metrics(seg_true, seg_pred, labels=ALL_GENRES)
        tr_m = compute_metrics(tr_true, tr_pred, labels=ALL_GENRES)
        curve.append(
            {
                "C": c_val,
                "segment_accuracy": round(seg_m.accuracy, 4),
                "segment_macro_f1": round(seg_m.macro_f1, 4),
                "track_accuracy": round(tr_m.accuracy, 4),
                "track_macro_f1": round(tr_m.macro_f1, 4),
                "mean_support_vectors": round(float(np.mean(sv_counts)), 2),
            }
        )
    return curve


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def generate_plots(output: dict[str, object], plots_dir: Path) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot generation.")
        return []

    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
        }
    )

    # 1. Step 4 Baselines vs Step 5 Main Algorithm across LOTO 14-fold (segments & tracks)
    loto14 = output["protocols"]["loto_14fold_segments"]
    model_order = [
        ("majority_s4", "ZeroR\n(Step 4)"),
        ("centroid_s4", "Centroid\n(S4, 28f)"),
        ("gnb_s4", "Gaussian NB\n(S4, 28f)"),
        ("svm_s4", "RBF-SVM\n(S5, 28f)"),
        ("svm_s5", "RBF-SVM\n(S5, 74f)"),
        ("svm_s5_pca", "RBF-SVM+PCA\n(S5, 74f)"),
    ]
    x_labels = [lbl for _, lbl in model_order]
    seg_acc = [loto14[k]["segment_level"]["accuracy"] * 100 for k, _ in model_order]
    seg_f1 = [loto14[k]["segment_level"]["macro_f1"] * 100 for k, _ in model_order]
    trk_acc = [loto14[k]["track_level_aggregation"]["accuracy"] * 100 for k, _ in model_order]
    trk_f1 = [loto14[k]["track_level_aggregation"]["macro_f1"] * 100 for k, _ in model_order]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), sharey=True)
    x = np.arange(len(x_labels))
    w = 0.35

    for ax, acc, f1, title in [
        (axes[0], seg_acc, seg_f1, "14-Fold LOTO CV — Segment Level (140 Clips)"),
        (axes[1], trk_acc, trk_f1, "14-Fold LOTO CV — Track Aggregation (14 Tracks)"),
    ]:
        b1 = ax.bar(x - w / 2, acc, w, label="Accuracy (%)", color="#2563eb")
        b2 = ax.bar(x + w / 2, f1, w, label="Macro-F1 (%)", color="#10b981")
        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.5)
        ax.set_ylim(0, 112)
        ax.set_axisbelow(True)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.1f}%",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                )
    axes[0].set_ylabel("Score (%)")
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        ncol=2,
        frameon=True,
        bbox_to_anchor=(0.5, 0.96),
    )
    fig.suptitle(
        "Step 4 Baselines vs Step 5 Main Algorithm (Leave-One-Track-Out Group CV)",
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    p1 = plots_dir / "step4_vs_step5_comparison.png"
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1.name)

    def _plot_cm(cm_data: list[list[int]], labels: list[str], title: str, out_path: Path) -> None:
        cm = np.asarray(cm_data, dtype=int)
        fig, ax = plt.subplots(figsize=(5.6, 4.8))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted Genre")
        ax.set_ylabel("True Genre")
        ax.set_title(title, fontweight="bold", pad=10)
        ax.grid(False)
        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "#111827",
                    fontweight="bold",
                )
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close(fig)

    # 2. LOTO Segment-level confusion matrix (Champion: OvR RBF-SVM + PCA-95%, 74f)
    svm_seg = loto14["svm_s5_pca"]["segment_level"]
    p2 = plots_dir / "confusion_matrix_loto_segments.png"
    _plot_cm(
        svm_seg["confusion_matrix"],
        svm_seg["labels"],
        "14-Fold LOTO Segment Confusion Matrix — RBF-SVM + PCA (74f)\n"
        f"(Acc={svm_seg['accuracy']*100:.1f}%, Macro-F1={svm_seg['macro_f1']*100:.1f}%)",
        p2,
    )
    saved.append(p2.name)

    # 3. LOTO Track-level aggregated confusion matrix (Champion: OvR RBF-SVM + PCA-95%, 74f)
    svm_trk = loto14["svm_s5_pca"]["track_level_aggregation"]
    p3 = plots_dir / "confusion_matrix_loto_tracks.png"
    _plot_cm(
        svm_trk["confusion_matrix"],
        svm_trk["labels"],
        "14-Fold LOTO Track Confusion Matrix — RBF-SVM + PCA (74f)\n"
        f"(Acc={svm_trk['accuracy']*100:.1f}%, Macro-F1={svm_trk['macro_f1']*100:.1f}%)",
        p3,
    )
    saved.append(p3.name)

    # 4. Hyperparameter sensitivity curve over C (Champion: OvR RBF-SVM + PCA-95%)
    curve = output["hyperparameter_sensitivity_C"]
    cs = [pt["C"] for pt in curve]
    c_seg_f1 = [pt["segment_macro_f1"] * 100 for pt in curve]
    c_trk_f1 = [pt["track_macro_f1"] * 100 for pt in curve]
    c_sv = [pt["mean_support_vectors"] for pt in curve]

    fig, ax1 = plt.subplots(figsize=(8.2, 4.7))
    ax1.plot(cs, c_seg_f1, marker="o", linewidth=2.2, color="#2563eb", label="Segment Macro-F1 (%)")
    ax1.plot(cs, c_trk_f1, marker="s", linewidth=2.2, color="#10b981", label="Track Macro-F1 (%)")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(cs)
    ax1.set_xticklabels([str(c) for c in cs])
    ax1.set_xlabel("Regularization Parameter C (log2 scale)")
    ax1.set_ylabel("Macro-F1 (%)")
    ax1.set_ylim(45, 90)

    ax2 = ax1.twinx()
    ax2.plot(
        cs,
        c_sv,
        marker="^",
        linestyle="--",
        linewidth=1.8,
        color="#f59e0b",
        label="Mean Support Vectors / Binary SVM",
    )
    ax2.set_ylabel("Mean Support Vectors", color="#b45309")
    ax2.tick_params(axis="y", labelcolor="#b45309")
    ax2.grid(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(
        h1 + h2,
        l1 + l2,
        loc="upper center",
        ncol=3,
        frameon=True,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.94),
    )
    fig.suptitle(
        "OvR RBF-SVM + PCA Regularization Sensitivity (14-Fold LOTO CV)",
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    p4 = plots_dir / "hyperparameter_sensitivity.png"
    fig.savefig(p4, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4.name)

    return saved


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Run Step 5 Main Algorithm benchmarks.")
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    args = parser.parse_args()

    processed = args.repo_root / "data" / "processed"
    reports = args.repo_root / "reports"
    plots_dir = reports / "plots"

    rows_30s, X30_s4, y_30s = load_csv(processed / "features_30s.csv", STEP4_FEATURE_NAMES)
    _, X30_s5, _ = load_csv(processed / "features_30s.csv", ENHANCED_FEATURE_NAMES)

    rows_3s, X3_s4, y_3s = load_csv(processed / "features_3s.csv", STEP4_FEATURE_NAMES)
    _, X3_s5, _ = load_csv(processed / "features_3s.csv", ENHANCED_FEATURE_NAMES)

    specs: list[tuple[str, str, Callable[[], object]]] = [
        ("majority_s4", "step4_28", MajorityClassBaseline),
        ("centroid_s4", "step4_28", NearestCentroidBaseline),
        ("gnb_s4", "step4_28", GaussianNBBaseline),
        (
            "svm_s4",
            "step4_28",
            lambda: OvRKernelSVM(C=2.0, gamma="scale", class_weight="balanced", name="OvR RBF-SVM (28f)"),
        ),
        (
            "svm_s5",
            "step5_74",
            lambda: OvRKernelSVM(C=2.0, gamma="scale", class_weight="balanced", name="OvR RBF-SVM (74f)"),
        ),
        (
            "svm_s5_pca",
            "step5_74",
            lambda: OvRKernelSVM(
                C=2.0,
                gamma="scale",
                class_weight="balanced",
                use_pca=True,
                pca_variance=0.95,
                name="OvR RBF-SVM + PCA-95% (74f)",
            ),
        ),
    ]

    p_step2_tracks = run_holdout(rows_30s, X30_s4, X30_s5, y_30s, specs, MULTI_SAMPLE_GENRES)
    p_loocv_14 = run_track_loocv(rows_30s, X30_s4, X30_s5, y_30s, specs, ALL_GENRES)
    p_loocv_13 = run_track_loocv(
        rows_30s, X30_s4, X30_s5, y_30s, specs, MULTI_SAMPLE_GENRES, exclude_genre="jazz"
    )
    p_step2_3s = run_holdout(
        rows_3s, X3_s4, X3_s5, y_3s, specs, MULTI_SAMPLE_GENRES, aggregate_tracks=True
    )
    p_loto_14, loto_seg_recs, loto_trk_recs = run_loto_segment_cv(
        rows_3s, X3_s4, X3_s5, y_3s, specs
    )
    p_loto_13, _, _ = run_loto_segment_cv(
        rows_3s, X3_s4, X3_s5, y_3s, specs, exclude_genre="jazz"
    )
    c_curve = run_hyperparameter_sensitivity(rows_3s, X3_s5, y_3s)

    output: dict[str, object] = {
        "algorithm": {
            "name": "Multi-Class One-vs-Rest RBF Kernel SVM (SMO Solver)",
            "kernel": "Gaussian RBF K(x, z) = exp(-gamma * ||x - z||^2)",
            "optimizer": "Deterministic Sequential Minimal Optimization (SMO)",
            "imbalance_handling": "Class-balanced box constraints C_+ and C_-",
            "default_hyperparameters": {
                "C": 2.0,
                "gamma": "scale",
                "class_weight": "balanced",
                "step4_features": len(STEP4_FEATURE_NAMES),
                "step5_features": len(ENHANCED_FEATURE_NAMES),
            },
        },
        "protocols": {
            "step2_holdout_tracks": p_step2_tracks,
            "loocv_14_tracks": p_loocv_14,
            "loocv_13_tracks_no_jazz": p_loocv_13,
            "step2_holdout_3s_segments": p_step2_3s,
            "loto_14fold_segments": p_loto_14,
            "loto_13fold_segments_no_jazz": p_loto_13,
        },
        "hyperparameter_sensitivity_C": c_curve,
    }

    reports.mkdir(parents=True, exist_ok=True)
    with (reports / "main_algorithm_results.json").open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    write_csv(reports / "loto_segment_predictions.csv", loto_seg_recs)
    write_csv(reports / "loto_track_predictions.csv", loto_trk_recs)

    plots = generate_plots(output, plots_dir)
    output["plots"] = plots

    print("=== Step 5 Main Algorithm Benchmark Summary ===")
    for pname in (
        "step2_holdout_tracks",
        "loocv_14_tracks",
        "loocv_13_tracks_no_jazz",
        "step2_holdout_3s_segments",
    ):
        print(f"\n--- {pname} ---")
        for mk, m in output["protocols"][pname].items():
            print(
                f"{m['model_name']:<30} Acc={m['accuracy']*100:6.2f}%  "
                f"Macro-F1={m['macro_f1']*100:6.2f}%  ({m['correct']}/{m['total']})"
            )

    for pname in ("loto_14fold_segments", "loto_13fold_segments_no_jazz"):
        print(f"\n--- {pname} ---")
        for mk, m in output["protocols"][pname].items():
            sm = m["segment_level"]
            tm = m["track_level_aggregation"]
            print(
                f"{m['model_name']:<30} SegAcc={sm['accuracy']*100:6.2f}% SegF1={sm['macro_f1']*100:6.2f}%  "
                f"| TrkAcc={tm['accuracy']*100:6.2f}% TrkF1={tm['macro_f1']*100:6.2f}% ({tm['correct']}/{tm['total']})"
            )

    print("\n--- Hyperparameter C sensitivity (14-fold LOTO) ---")
    for pt in c_curve:
        print(
            f"C={pt['C']:<5} SegF1={pt['segment_macro_f1']*100:5.2f}% "
            f"TrkF1={pt['track_macro_f1']*100:5.2f}% SV={pt['mean_support_vectors']}"
        )


if __name__ == "__main__":
    main()
