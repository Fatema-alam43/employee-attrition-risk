"""Group metrics at a fixed capacity: recall (equal opportunity), false positive rate and selection rate."""
import numpy as np
import pandas as pd


def top_share_flag(scores, share=0.20):
    """Flag the top share of scores."""
    s = np.asarray(scores, float)
    return s >= np.quantile(s, 1 - share)


def group_rates(y_true, flag, groups):
    """Recall, FPR and selection rate for each group."""
    y = np.asarray(y_true).astype(int); f = np.asarray(flag).astype(bool); g = np.asarray(groups)
    rows = []
    for name in sorted(set(g)):
        k = g == name
        pos, neg = (k & (y == 1)).sum(), (k & (y == 0)).sum()
        rows.append({"group": name, "n": int(k.sum()), "leavers": int(pos),
                     "recall": float((k & (y == 1) & f).sum() / pos) if pos else np.nan,
                     "fpr": float((k & (y == 0) & f).sum() / neg) if neg else np.nan,
                     "selection_rate": float((k & f).sum() / k.sum())})
    return pd.DataFrame(rows)


def recall_gap_bootstrap(y_true, scores, groups, a, b, share=0.20, n_boot=1000, seed=0):
    """Recall of group a minus group b with an employee level bootstrap interval."""
    y = np.asarray(y_true).astype(int); s = np.asarray(scores, float); g = np.asarray(groups)
    rng = np.random.default_rng(seed)

    def gap(idx):
        f = top_share_flag(s[idx], share); yy, gg = y[idx], g[idx]
        ra = (f & (yy == 1) & (gg == a)).sum() / max(((yy == 1) & (gg == a)).sum(), 1)
        rb = (f & (yy == 1) & (gg == b)).sum() / max(((yy == 1) & (gg == b)).sum(), 1)
        return ra - rb

    est = gap(np.arange(len(y)))
    boots = [gap(rng.integers(0, len(y), len(y))) for _ in range(n_boot)]
    return float(est), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
