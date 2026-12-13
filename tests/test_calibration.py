import numpy as np
from mri_reliability.calibration import ece, nll, brier, fit_temperature


def test_ece_zero_for_perfect_confident_predictions():
    y = np.array([0, 1, 2, 3] * 5)
    p = np.eye(4)[y]
    assert ece(p, y) == 0.0


def test_ece_detects_overconfidence():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 400)
    p = np.full((400, 4), 0.01); p[np.arange(400), 0] = 0.97   # always predicts class 0 with 0.97
    # accuracy ~0.25 but confidence 0.97 -> ECE ~0.72
    assert abs(ece(p, y) - (0.97 - (y == 0).mean())) < 1e-9


def test_nll_and_brier_of_perfect_predictions():
    y = np.array([0, 1, 2, 3]); p = np.eye(4)[y]
    assert nll(p, y) < 1e-6 and brier(p, y) < 1e-12


def test_temperature_recovers_scaling():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(3000, 4)) * 3
    p = np.exp(z / 2); p /= p.sum(1, keepdims=True)
    y = np.array([rng.choice(4, p=pi) for pi in p])    # labels drawn from softmax(z / 2)
    assert abs(fit_temperature(z, y) - 2.0) < 0.25
