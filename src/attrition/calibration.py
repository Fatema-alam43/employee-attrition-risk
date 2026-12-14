"""Calibration checks used in the paper: slope, intercept, calibration in the large and ECE."""
import numpy as np
from sklearn.linear_model import LogisticRegression


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibration_in_the_large(y, p):
    """Observed rate minus mean predicted risk. Zero is good."""
    return float(np.mean(y) - np.mean(p))


def slope_intercept(y, p):
    """Logistic regression of the outcome on the log odds of the score. Slope near 1 and intercept near 0 is good."""
    y = np.asarray(y).astype(int)
    if y.sum() < 2 or y.sum() > len(y) - 2:
        return float("nan"), float("nan")
    m = LogisticRegression(C=1e6, max_iter=2000).fit(_logit(p).reshape(-1, 1), y)
    return float(m.coef_[0][0]), float(m.intercept_[0])


def ece(y, p, bins=5):
    """Expected calibration error with quantile bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    ids = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, max(len(edges) - 2, 0))
    total = 0.0
    for b in range(max(len(edges) - 1, 1)):
        k = ids == b
        if k.any():
            total += k.mean() * abs(p[k].mean() - y[k].mean())
    return float(total)


def sigmoid_calibrator(p_train, y_train):
    """Platt scaling fitted on training scores only. Returns a function that maps new scores."""
    m = LogisticRegression(C=1e6, max_iter=2000).fit(_logit(p_train).reshape(-1, 1), np.asarray(y_train).astype(int))
    return lambda p: m.predict_proba(_logit(p).reshape(-1, 1))[:, 1]
