import numpy as np
from sklearn.metrics import roc_auc_score
from mri_reliability.failure_detection import auroc_err, delong_paired, bootstrap_ci


def _toy(n=500, seed=0):
    rng = np.random.default_rng(seed)
    err = rng.random(n) < 0.15
    good = err * 1.0 + rng.normal(0, 0.7, n)
    weak = err * 0.3 + rng.normal(0, 1.0, n)
    return err.astype(int), good, weak


def test_auroc_matches_sklearn():
    err, s, _ = _toy()
    assert np.isclose(auroc_err(s, err), roc_auc_score(err, s))


def test_delong_identical_scores_no_difference():
    err, s, _ = _toy()
    a1, a2, z, p = delong_paired(s, s, err)
    assert np.isclose(a1, a2) and np.isclose(a1, roc_auc_score(err, s))


def test_delong_detects_better_score():
    err, good, weak = _toy(2000)
    a1, a2, z, p = delong_paired(good, weak, err)
    assert a1 > a2 and p < 0.01


def test_bootstrap_ci_contains_point_estimate():
    err, s, _ = _toy()
    lo, hi = bootstrap_ci(lambda a, b: auroc_err(a, b), s, err, B=200, strata=err)
    assert lo <= auroc_err(s, err) <= hi
