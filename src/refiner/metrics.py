"""Tie-aware AUC and macro-average user GAUC."""

import numpy as np


def auc(labels, scores):
    y = np.asarray(labels)
    s = np.asarray(scores)
    if (
        y.ndim != 1
        or s.shape != y.shape
        or not np.isin(y, [0, 1]).all()
        or not np.isfinite(s).all()
    ):
        raise ValueError("binary labels and finite, aligned scores required")
    pos = s[y == 1]
    neg = np.sort(s[y == 0])
    if not len(pos) or not len(neg):
        return None
    left = np.searchsorted(neg, pos, "left")
    right = np.searchsorted(neg, pos, "right")
    return float((left + right).mean() / (2 * len(neg)))


def report(groups, labels, scores):
    """Compute unweighted user-level GAUC, omitting groups without both classes."""
    y, s = np.asarray(labels), np.asarray(scores)
    if len(groups) != len(y):
        raise ValueError("misaligned groups")
    overall = auc(y, s)
    g = np.asarray(groups)
    order = np.argsort(g, kind="stable")
    g, y, s = g[order], y[order], s[order]
    edges = np.flatnonzero(g[:-1] != g[1:]) + 1
    values = []
    for a, b in zip([0, *edges], [*edges, len(y)], strict=True):
        value = auc(y[a:b], s[a:b])
        if value is not None:
            values.append(value)
    return {
        "auc": overall,
        "gauc": float(np.mean(values)) if values else None,
        "eligible_users": len(values),
        "count": len(y),
        "mse": float(np.square(s - y).mean()) if len(y) else None,
    }
