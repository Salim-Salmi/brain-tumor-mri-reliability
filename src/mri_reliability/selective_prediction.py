"""Selective prediction: risk-coverage curves, AURC/E-AURC, and threshold rules for
selective classification (Version-1 rule, naive plug-in, Learn-then-Test certification).

Moved verbatim from the original ``code/metrics.py``."""
import numpy as np
from scipy import stats
from scipy.special import softmax, logsumexp
from sklearn.metrics import roc_auc_score, average_precision_score



def risk_coverage(score, err):
    """Sort by score ascending (most trusted first). Returns coverage, selective risk."""
    o = np.argsort(score, kind="mergesort")
    e = err[o]
    n = len(e)
    cov = np.arange(1, n + 1) / n
    risk = np.cumsum(e) / np.arange(1, n + 1)
    return cov, risk


def aurc(score, err):
    cov, risk = risk_coverage(score, err)
    return float(np.mean(risk))


def eaurc(score, err):
    """Excess AURC (Geifman et al. 2019): AURC minus that of an oracle ranking."""
    n = len(err)
    o = np.sort(err)  # oracle ranking: all correct predictions first
    risk = np.cumsum(o) / np.arange(1, n + 1)
    return aurc(score, err) - float(np.mean(risk))


def risk_at_coverage(score, err, c):
    cov, risk = risk_coverage(score, err)
    k = max(1, int(np.floor(c * len(err))))
    return float(risk[k - 1])


def coverage_at_risk(score, err, r):
    cov, risk = risk_coverage(score, err)
    ok = np.where(risk <= r)[0]
    return float(cov[ok.max()]) if len(ok) else 0.0


# ------------------------------------------------------------------ risk control
def original_v1_threshold(r_cal, correct_cal, alpha):
    """Version-1 manuscript rule: tau = (1-alpha) empirical quantile of the joint score
    over *correctly classified* calibration samples; accept iff r <= tau.
    (finite-sample conformal index ceil((n+1)(1-alpha))/n is used.)"""
    s = np.sort(r_cal[correct_cal.astype(bool)]); n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else s[k - 1]


def ltt_selective_threshold(r_cal, err_cal, lambdas, alpha, delta):
    """Learn-then-Test (Angelopoulos et al.) with fixed-sequence testing for the
    *selective* risk R(lambda) = P(error | r(X) <= lambda).

    lambdas must be fixed before seeing the calibration data and sorted ascending
    (most conservative first). For each lambda_j the null H_j: R(lambda_j) > alpha is
    tested with the exact binomial p-value  p_j = P(Bin(n_j, alpha) <= k_j), where n_j is
    the number of accepted calibration points and k_j the number of errors among them
    (conditionally on n_j, k_j ~ Bin(n_j, R(lambda_j)) for i.i.d. data). Fixed-sequence
    testing rejects H_1, H_2, ... while p_j <= delta and stops at the first failure; this
    controls the family-wise error rate at delta, hence
        P( R(lambda_hat) <= alpha ) >= 1 - delta
    with lambda_hat the largest rejected lambda. Returns -inf if nothing is certified
    (abstain on everything)."""
    lam_hat = -np.inf
    for lam in lambdas:
        acc = r_cal <= lam
        n = int(acc.sum()); k = int(err_cal[acc].sum())
        p = stats.binom.cdf(k, n, alpha) if n > 0 else 1.0
        if p <= delta:
            lam_hat = lam
        else:
            break
    return lam_hat


def plugin_threshold(r_cal, err_cal, alpha):
    """Naive plug-in: largest threshold whose empirical calibration selective risk <= alpha
    (no finite-sample correction)."""
    o = np.argsort(r_cal); e = err_cal[o]; rs = r_cal[o]
    risk = np.cumsum(e) / np.arange(1, len(e) + 1)
    ok = np.where(risk <= alpha)[0]
    return rs[ok.max()] if len(ok) else -np.inf


def selective_stats(r, err, lam):
    acc = r <= lam
    cov = acc.mean()
    risk = err[acc].mean() if acc.any() else 0.0
    return float(cov), float(risk), int(acc.sum())
