"""Conformal risk control for a flag rule.

We choose the lowest score threshold so that the expected share of leavers who are missed
stays at or below alpha. The threshold is chosen on calibration data only.
"""
import numpy as np


def miss_rate(y, p, thr):
    """Share of leavers whose score is below the threshold."""
    y = np.asarray(y).astype(int); p = np.asarray(p, float)
    pos = y == 1
    return float(np.mean(p[pos] < thr)) if pos.any() else 0.0


def crc_threshold(y_cal, p_cal, alpha):
    """Highest threshold whose adjusted miss rate on the calibration leavers is at most alpha.

    Uses the finite sample adjustment (n * risk + 1) / (n + 1) <= alpha over the n calibration leavers.
    Returns -inf (flag everyone) if no threshold qualifies.
    """
    y = np.asarray(y_cal).astype(int); p = np.asarray(p_cal, float)
    pos_scores = np.sort(p[y == 1]); n = len(pos_scores)
    if n == 0:
        return float("-inf")
    best = float("-inf")
    for thr in np.unique(np.concatenate([pos_scores, [pos_scores.max() + 1e-9]])):
        risk = np.mean(pos_scores < thr)
        if (n * risk + 1) / (n + 1) <= alpha:
            best = max(best, thr)
    return float(best)


def flag(p, thr):
    return np.asarray(p, float) >= thr
