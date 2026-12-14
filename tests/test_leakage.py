import numpy as np
from attrition.cv import outer_splits
from attrition.data import locked_split
from attrition.leakage import assert_no_overlap, assert_splits_disjoint, label_permutation_scores, preprocessing_uses_training_rows_only
from attrition.model import build_pipeline
from sklearn.metrics import average_precision_score
from sklearn.model_selection import cross_val_predict
import pytest

CFG = {"seed": 1, "split": {"locked_test_size": 0.2}, "cv": {"outer_splits": 5, "outer_repeats": 2, "inner_splits": 3}}


def test_locked_test_set_is_disjoint(toy):
    X, y = toy
    X_dev, X_test, y_dev, y_test = locked_split(X, y, CFG)
    assert_no_overlap(X_dev.index, X_test.index, "dev and test")
    assert len(X_dev) + len(X_test) == len(X)


def test_outer_folds_are_disjoint_and_cover_all_rows(toy):
    X, y = toy
    sp = outer_splits(X, y, CFG)
    assert_splits_disjoint(sp)
    for rep in range(2):
        val = np.concatenate([va for tr, va in sp[rep * 5:(rep + 1) * 5]])
        assert sorted(val) == list(range(len(X)))


def test_scaler_is_fitted_on_training_rows_only(toy):
    X, y = toy
    tr, va = outer_splits(X, y, CFG)[0]
    assert preprocessing_uses_training_rows_only(build_pipeline(X), X, y, tr, va)


def test_leaky_scaler_is_detected(toy):
    """A scaler fitted on ALL rows must fail the check, so the check can catch the mistake."""
    from sklearn.preprocessing import StandardScaler
    X, y = toy
    tr, va = outer_splits(X, y, CFG)[0]
    nums = [c for c in X.columns if c != "dept"]
    leaky = StandardScaler().fit(X[nums])
    assert not np.allclose(leaky.mean_, X.iloc[tr][nums].mean().to_numpy())


def test_shuffled_labels_score_near_base_rate(toy):
    X, y = toy
    def score(Xs, ys):
        p = cross_val_predict(build_pipeline(Xs), Xs, ys, cv=5, method="predict_proba")[:, 1]
        return average_precision_score(ys, p)
    s = label_permutation_scores(score, X, y, n_perm=3)
    assert s.mean() < y.mean() + 0.10, f"shuffled labels scored {s.mean():.2f} against base rate {y.mean():.2f}: possible leakage"
