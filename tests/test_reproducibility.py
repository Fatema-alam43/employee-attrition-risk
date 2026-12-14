import numpy as np
from attrition.config import config_hash
from attrition.cv import outer_splits

CFG = {"seed": 7, "split": {"locked_test_size": 0.2}, "cv": {"outer_splits": 5, "outer_repeats": 2, "inner_splits": 3}}


def test_same_seed_gives_same_folds(toy):
    X, y = toy
    a, b = outer_splits(X, y, CFG), outer_splits(X, y, CFG)
    assert all(np.array_equal(x[1], z[1]) for x, z in zip(a, b))


def test_config_hash_changes_when_a_choice_changes():
    assert config_hash({"seed": 1, "a": [1, 2]}) != config_hash({"seed": 2, "a": [1, 2]})
    assert config_hash({"seed": 1, "a": [1, 2]}) == config_hash({"seed": 1, "a": [1, 2], "config_hash": "ignored"})
