import numpy as np
from attrition.fairness import group_rates, recall_gap_bootstrap, top_share_flag
from attrition.stats import corrected_ci, paired_test, tost


def test_corrected_interval_is_wider_than_naive():
    v = np.array([0.60, 0.62, 0.58, 0.61, 0.59, 0.63, 0.60, 0.57])
    m, se, lo, hi = corrected_ci(v, n_train=940, n_val=236)
    naive_se = v.std(ddof=1) / np.sqrt(len(v))
    assert se > naive_se and lo < m < hi


def test_paired_test_detects_a_clear_difference_and_ignores_none():
    rng = np.random.default_rng(0); a = 0.6 + rng.normal(0, 0.01, 25); b = a - 0.05 + rng.normal(0, 0.005, 25)
    d, lo, hi, p = paired_test(a, b, 940, 236)
    assert d > 0.04 and lo > 0 and p < 0.05
    d2, lo2, hi2, p2 = paired_test(a, a + rng.normal(0, 0.01, 25), 940, 236)
    assert lo2 < 0 < hi2 and p2 > 0.05


def test_tost_accepts_equal_models_and_rejects_different_ones():
    rng = np.random.default_rng(1); a = 0.6 + rng.normal(0, 0.003, 25)
    assert tost(a, a + rng.normal(0, 0.003, 25), 940, 236, margin=0.03) < 0.05
    assert tost(a, a - 0.1 + rng.normal(0, 0.003, 25), 940, 236, margin=0.03) > 0.05


def test_group_rates_count_correctly():
    y = np.array([1, 1, 0, 0, 1, 0]); flag = np.array([1, 0, 1, 0, 1, 0]); g = np.array(["a", "a", "a", "b", "b", "b"])
    r = group_rates(y, flag, g).set_index("group")
    assert r.loc["a", "recall"] == 0.5 and r.loc["b", "recall"] == 1.0 and r.loc["a", "fpr"] == 1.0 and r.loc["b", "selection_rate"] == 1 / 3


def test_top_share_flag_flags_the_right_share():
    s = np.arange(100.0)
    assert top_share_flag(s, 0.2).sum() == 20


def test_recall_gap_is_near_zero_when_groups_are_scored_alike():
    rng = np.random.default_rng(2); n = 3000; g = rng.choice(["f", "m"], n); p = rng.uniform(0, 1, n); y = rng.binomial(1, p * 0.4)
    est, lo, hi = recall_gap_bootstrap(y, p, g, "f", "m", n_boot=200)
    assert lo < 0 < hi
