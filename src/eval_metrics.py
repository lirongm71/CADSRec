"""Shared evaluation metrics for intervention-response prediction.

Kept in a single module so the training/evaluation entry (``main.py``) and the standalone
recompute script (``recompute_metrics.py``) use the exact same implementation.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """Expected Calibration Error (ECE), probability-calibration formulation.

    Bins the predicted positive-class probabilities into ``n_bins`` equal-width [0, 1]
    intervals (the last bin is right-inclusive) and, within each bin, compares the mean
    predicted positive probability ``mean(p)`` against the positive rate ``mean(y)``,
    weighting each bin by its sample count.

    This is the ``mean(p)``-vs-``mean(y)`` formulation, NOT the confidence-vs-accuracy
    variant (which uses ``max(p, 1 - p)`` and classification accuracy).
    """
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_prob)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi) if i == n_bins - 1 else (y_prob >= lo) & (y_prob < hi)
        if mask.sum() == 0:
            continue
        avg_conf = y_prob[mask].mean()
        avg_acc = y_true[mask].mean()
        ece += (mask.sum() / n) * abs(avg_acc - avg_conf)
    return ece


def compute_intervention_metrics(y_true, y_prob):
    """Compute BCE / AUC / AP (PR-AUC) / Brier / ECE from (label, probability) arrays.

    Args:
        y_true: binary ground-truth labels (0/1).
        y_prob: predicted positive-class probabilities in [0, 1].

    Returns:
        dict with keys ``bce``, ``auc``, ``ap``, ``brier``, ``ece``.
    """
    prob = np.asarray(y_prob, dtype=np.float64).ravel()
    label = np.asarray(y_true, dtype=np.float64).ravel()

    prob_c = np.clip(prob, 1e-12, 1 - 1e-12)
    bce = float(np.mean(-(label * np.log(prob_c) + (1 - label) * np.log(1 - prob_c))))
    brier = float(np.mean((prob - label) ** 2))
    ece = float(expected_calibration_error(label, prob))

    if len(np.unique(label)) < 2:
        auc = 0.5
        ap = float(label.mean())
    else:
        auc = float(roc_auc_score(label, prob))
        ap = float(average_precision_score(label, prob))

    return {"bce": bce, "auc": auc, "ap": ap, "brier": brier, "ece": ece}
