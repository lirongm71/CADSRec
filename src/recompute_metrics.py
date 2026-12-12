#!/usr/bin/env python3
"""Standalone recompute of intervention-response metrics from a saved prediction file.

Reuses the exact metric implementation in ``eval_metrics.py`` (the same code used by
``main.py::interv_metric_event``), so the numbers match the training/evaluation entry.

Input formats:
  1. NumPy ``.npz`` with arrays ``probs`` (predicted positive-class probability) and
     ``labels`` (binary 0/1 ground truth). An optional ``user_ids`` array is ignored
     (the metrics here are global, not per-user).
  2. Plain text / CSV with two columns ``prob,label`` (comma or whitespace separated);
     a header line is optional and auto-detected.

Metrics: BCE, AUC, AP (PR-AUC), Brier, and ECE (10 equal-width probability bins,
``mean(p)``-vs-``mean(y)`` formulation).

Examples (run from ``src/``):
    python recompute_metrics.py predictions.npz
    python recompute_metrics.py preds.csv
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from eval_metrics import compute_intervention_metrics


def load_npz(path):
    data = np.load(path)
    if "probs" not in data or "labels" not in data:
        raise ValueError("npz must contain 'probs' and 'labels' arrays")
    probs = np.asarray(data["probs"], dtype=np.float64).ravel()
    labels = np.asarray(data["labels"], dtype=np.float64).ravel()
    return probs, labels


def load_text(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.replace(",", " ").split()
            if len(parts) != 2:
                continue
            try:
                p = float(parts[0])
                y = float(parts[1])
            except ValueError:
                continue  # header or non-numeric line
            rows.append((p, y))
    if not rows:
        raise ValueError("no numeric 'prob,label' rows found in %s" % path)
    probs = np.array([r[0] for r in rows], dtype=np.float64)
    labels = np.array([r[1] for r in rows], dtype=np.float64)
    return probs, labels


def main():
    parser = argparse.ArgumentParser(
        description="Recompute BCE/AUC/AP/Brier/ECE from a prediction file")
    parser.add_argument("path", help=".npz (probs,labels) or .txt/.csv (prob,label per line)")
    args = parser.parse_args()

    ext = os.path.splitext(args.path)[1].lower()
    if ext == ".npz":
        probs, labels = load_npz(args.path)
    else:
        probs, labels = load_text(args.path)

    m = compute_intervention_metrics(labels, probs)
    print("n             = %d" % len(probs))
    print("positive rate = %.6f" % labels.mean())
    print("BCE           = %.6f" % m["bce"])
    print("AUC           = %.6f" % m["auc"])
    print("AP (PR-AUC)   = %.6f" % m["ap"])
    print("Brier         = %.6f" % m["brier"])
    print("ECE (10 bins) = %.6f" % m["ece"])


if __name__ == "__main__":
    main()
