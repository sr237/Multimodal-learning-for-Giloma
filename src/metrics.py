"""
metrics.py
==========
Classification metrics and patient-level bootstrap confidence intervals.

Pipeline:
    1. Calculate multiclass metrics from labels and probabilities.
    2. Bootstrap selected metrics to estimate percentile intervals.

Usage:
    Import compute_metrics() and bootstrap_ci() from the evaluation workflow.
"""
import numpy as np
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             recall_score, roc_auc_score)

# ── Local modules ──────────────────────────────────────────────────────────
from .config import N_CLASSES, SEED


# ===========================================================================
# CLASSIFICATION METRICS
# ===========================================================================


def compute_metrics(y, probs) -> dict:
    """Compute multiclass metrics; y must contain all classes for AUROC.

    Args:
        y: Integer class labels.
        probs: Per-class probability matrix.

    Returns:
        Dictionary of aggregate and per-class classification metrics.
    """
    y, probs = np.asarray(y), np.asarray(probs)
    if len(y) == 0 or probs.shape != (len(y), N_CLASSES):
        raise ValueError(f"Expected nonempty labels and probability shape (N, {N_CLASSES})")
    if set(np.unique(y)) != set(range(N_CLASSES)):
        raise ValueError("Every class must be present in y to compute macro AUROC")
    pred = probs.argmax(axis=1)
    classes = list(range(N_CLASSES))
    auroc = [roc_auc_score(y == c, probs[:, c]) for c in classes]
    return {"macro_auroc": float(np.mean(auroc)), "per_class_auroc": [float(a) for a in auroc],
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", labels=classes, zero_division=0)),
            "per_class_recall": recall_score(y, pred, average=None, labels=classes, zero_division=0).tolist(),
            "confusion_matrix": confusion_matrix(y, pred, labels=classes).tolist()}


# ===========================================================================
# BOOTSTRAP CONFIDENCE INTERVALS
# ===========================================================================

def bootstrap_ci(y, probs, n=1000, seed=SEED) -> dict:
    """Return percentile confidence intervals, skipping class-deficient draws.

    Args:
        y: Integer class labels.
        probs: Per-class probability matrix.
        n: Number of bootstrap draws.
        seed: Random seed for resampling.

    Returns:
        Dictionary mapping selected metrics to 95% percentile intervals.
    """
    if n < 1 or len(y) == 0:
        raise ValueError("Bootstrap requires n >= 1 and nonempty labels")
    rng = np.random.default_rng(seed)
    keys = ["macro_auroc", "balanced_accuracy", "macro_f1"]
    samples = {key: [] for key in keys}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(np.asarray(y)[idx])) < N_CLASSES:
            continue
        metrics = compute_metrics(np.asarray(y)[idx], np.asarray(probs)[idx])
        for key in keys:
            samples[key].append(metrics[key])
    return {key: np.percentile(values, [2.5, 97.5]).tolist() if values else [None, None]
            for key, values in samples.items()}
