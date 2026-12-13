import numpy as np
from mri_reliability.selective_prediction import (risk_coverage, aurc, original_v1_threshold,
                                                  ltt_selective_threshold, plugin_threshold, selective_stats)


def _toy(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    err = (rng.random(n) < 0.08).astype(int)
    r = err * 1.5 + rng.normal(0, 1, n)       # higher r = less reliable
    return r, err


def test_risk_coverage_full_coverage_equals_error_rate():
    r, err = _toy()
    out = risk_coverage(r, err)
    cov, risk = out[0], out[1]
    i = int(np.argmax(cov))
    assert np.isclose(cov[i], 1.0) and np.isclose(risk[i], err.mean())


def test_oracle_has_lowest_aurc():
    r, err = _toy()
    assert aurc(err + 1e-9 * r, err) <= aurc(r, err) <= aurc(-r, err)


def test_ltt_threshold_respects_alpha_on_calibration_set():
    r, err = _toy(5000)
    lam = ltt_selective_threshold(r, err, np.quantile(r, np.linspace(0.2, 1, 81)), alpha=0.04, delta=0.1)
    cov, risk, n = selective_stats(r, err, lam)
    assert np.isfinite(lam) and risk <= 0.04 and 0.2 <= cov < 1


def test_ltt_abstains_when_target_is_unattainable():
    r, err = _toy(300)
    assert ltt_selective_threshold(r, err, np.sort(r), alpha=0.0, delta=0.1) == -np.inf


def test_plugin_threshold_empirical_risk_below_alpha():
    r, err = _toy()
    lam = plugin_threshold(r, err, 0.05)
    assert selective_stats(r, err, lam)[1] <= 0.05


def test_v1_rule_accepts_most_correct_cases():
    r, err = _toy()
    tau = original_v1_threshold(r, 1 - err, 0.1)
    assert ((r <= tau) & (err == 0)).sum() / (err == 0).sum() >= 0.89   # controls false deferral, not risk
