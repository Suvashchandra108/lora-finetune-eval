"""Pure-numpy metrics, unit-tested without any model."""
from __future__ import annotations

import numpy as np


def accuracy(y, p) -> float:
    return float((np.asarray(y) == np.asarray(p)).mean())


def per_class_f1(y, p, n_classes: int) -> list[float]:
    y, p = np.asarray(y), np.asarray(p)
    out = []
    for c in range(n_classes):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        out.append(float(2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else 0.0)
    return out


def macro_f1(y, p, n_classes: int) -> float:
    return float(np.mean(per_class_f1(y, p, n_classes)))


def confusion(y, p, n_classes: int) -> list[list[int]]:
    m = np.zeros((n_classes, n_classes), dtype=int)
    for a, b in zip(y, p):
        m[a, b] += 1
    return m.tolist()


def ece(probs, y, n_bins: int = 10) -> float:
    """Expected calibration error of the top-1 confidence (Guo et al., 2017)."""
    probs, y = np.asarray(probs), np.asarray(y)
    conf, pred = probs.max(1), probs.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(total)
