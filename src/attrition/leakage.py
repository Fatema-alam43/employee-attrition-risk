import pandas as pd
"""Checks that a data pipeline cannot see validation or test rows while it is being fitted."""
import numpy as np
from sklearn.base import clone


def assert_no_overlap(idx_a, idx_b, what="train and validation"):
    both = set(map(int, idx_a)) & set(map(int, idx_b))
    assert not both, f"{len(both)} rows appear in both {what}"


def assert_splits_disjoint(splits):
    for tr, va in splits:
        assert_no_overlap(tr, va)


def preprocessing_uses_training_rows_only(pipe, X, y, tr, va):
    """Fit on the training rows, then check the learned scaler statistics equal those from the training rows alone.
    If anything had been fitted on the validation rows the statistics would differ."""
    p = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
    scaler = p.named_steps["pre"].named_transformers_["n"]
    nums = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    return np.allclose(scaler.mean_, X.iloc[tr][nums].mean().to_numpy())


def label_permutation_scores(score_fn, X, y, n_perm=5, seed=0):
    """Scores with shuffled labels should sit near the base rate (for PR-AUC) or 0.5 (for ROC-AUC). A high value signals leakage."""
    rng = np.random.default_rng(seed)
    return np.array([score_fn(X, y.iloc[rng.permutation(len(y))].reset_index(drop=True).set_axis(y.index)) for _ in range(n_perm)])
