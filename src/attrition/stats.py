"""Corrected resampled statistics for repeated cross validation (Nadeau and Bengio 2003)."""
import numpy as np
from scipy import stats


def corrected_ci(values, n_train, n_val, level=0.95):
    """Mean, corrected standard error and confidence interval of fold scores."""
    v = np.asarray(values, float); k = len(v)
    se = np.sqrt((1.0 / k + n_val / n_train) * v.var(ddof=1))
    t = stats.t.ppf(0.5 + level / 2, k - 1)
    return float(v.mean()), float(se), float(v.mean() - t * se), float(v.mean() + t * se)


def paired_test(a, b, n_train, n_val, level=0.95):
    """Paired difference a minus b on the same folds. Returns difference, low, high and a two sided p."""
    d = np.asarray(a, float) - np.asarray(b, float); k = len(d)
    se = np.sqrt((1.0 / k + n_val / n_train) * d.var(ddof=1))
    t = stats.t.ppf(0.5 + level / 2, k - 1)
    p = 2 * (1 - stats.t.cdf(abs(d.mean() / se), k - 1)) if se > 0 else 1.0
    return float(d.mean()), float(d.mean() - t * se), float(d.mean() + t * se), float(p)


def tost(a, b, n_train, n_val, margin):
    """Two one sided tests for equivalence within plus or minus margin. Returns the larger one sided p."""
    d = np.asarray(a, float) - np.asarray(b, float); k = len(d)
    se = np.sqrt((1.0 / k + n_val / n_train) * d.var(ddof=1))
    if se == 0:
        return 0.0 if abs(d.mean()) < margin else 1.0
    p_low = 1 - stats.t.cdf((d.mean() + margin) / se, k - 1)
    p_high = stats.t.cdf((d.mean() - margin) / se, k - 1)
    return float(max(p_low, p_high))
