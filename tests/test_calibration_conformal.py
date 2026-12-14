import numpy as np
from attrition.calibration import calibration_in_the_large, ece, sigmoid_calibrator, slope_intercept
from attrition.conformal import crc_threshold, flag, miss_rate


def test_perfectly_calibrated_scores_have_small_ece_and_slope_near_one():
    rng = np.random.default_rng(0); p = rng.uniform(0.02, 0.9, 5000); y = rng.binomial(1, p)
    assert ece(y, p) < 0.03
    slope, intercept = slope_intercept(y, p)
    assert 0.85 < slope < 1.15 and abs(intercept) < 0.15
    assert abs(calibration_in_the_large(y, p)) < 0.03


def test_overconfident_scores_give_slope_below_one():
    rng = np.random.default_rng(1); true_p = rng.uniform(0.05, 0.6, 5000); y = rng.binomial(1, true_p)
    lo = np.log(true_p / (1 - true_p)); p = 1 / (1 + np.exp(-3 * lo))
    assert slope_intercept(y, p)[0] < 0.6


def test_sigmoid_calibrator_uses_only_the_training_scores():
    rng = np.random.default_rng(2); p = rng.uniform(0.01, 0.99, 800); y = rng.binomial(1, p ** 2)
    f = sigmoid_calibrator(p, y); out = f(np.array([0.1, 0.9]))
    assert out[0] < out[1] and ((out >= 0) & (out <= 1)).all()


def test_crc_keeps_miss_rate_under_alpha_on_new_data():
    rng = np.random.default_rng(3); misses = []
    for _ in range(100):
        pc = rng.uniform(0, 1, 600); yc = rng.binomial(1, pc ** 2); pt = rng.uniform(0, 1, 600); yt = rng.binomial(1, pt ** 2)
        thr = crc_threshold(yc, pc, 0.2); misses.append(miss_rate(yt, pt, thr))
    assert np.mean(misses) <= 0.2 + 0.02


def test_crc_returns_flag_everyone_when_no_leavers():
    thr = crc_threshold(np.zeros(10), np.linspace(0, 1, 10), 0.1)
    assert flag(np.linspace(0, 1, 10), thr).all()
