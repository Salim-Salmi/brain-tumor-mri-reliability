"""Failure (misclassification) detection metrics and paired statistics:
AUROC/AUPRC of an error score, paired DeLong test, stratified bootstrap CIs.

Moved verbatim from the original ``code/metrics.py``."""
import numpy as np
from scipy import stats
from scipy.special import softmax, logsumexp
from sklearn.metrics import roc_auc_score, average_precision_score



# ------------------------------------------------------------------ failure detection
def auroc_err(score, err):
    """AUROC for detecting errors; score: higher = more likely an error."""
    return roc_auc_score(err, score)


def auprc_err(score, err):
    return average_precision_score(err, score)


# ------------------------------------------------------------------ DeLong
def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N); T2[J] = T
    return T2


def delong_paired(s1, s2, y):
    """Paired DeLong test for two correlated AUROCs (DeLong et al., 1988).
    y=1 for positives (errors). Returns auc1, auc2, z, two-sided p."""
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    aucs, V10, V01 = [], [], []
    for s in (s1, s2):
        tx = _midrank(s[pos]); ty = _midrank(s[neg]); tz = _midrank(np.concatenate([s[pos], s[neg]]))
        auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        V10.append((tz[:m] - tx) / n); V01.append(1 - (tz[m:] - ty) / m); aucs.append(auc)
    S10 = np.cov(np.vstack(V10)); S01 = np.cov(np.vstack(V01))
    S = S10 / m + S01 / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    p = 2 * stats.norm.sf(abs(z))
    return aucs[0], aucs[1], float(z), float(p)


def bootstrap_ci(fn, *arrays, B=2000, seed=0, alpha=0.05, strata=None):
    """Percentile bootstrap over samples (images). fn(*arrays)->scalar.
    If strata given, resample within strata (e.g., errors/non-errors)."""
    rng = np.random.default_rng(seed); n = len(arrays[0]); vals = []
    for _ in range(B):
        if strata is None:
            idx = rng.integers(0, n, n)
        else:
            idx = np.concatenate([rng.choice(np.where(strata == s)[0], (strata == s).sum())
                                  for s in np.unique(strata)])
        try:
            vals.append(fn(*[a[idx] for a in arrays]))
        except ValueError:
            continue
    vals = np.array(vals)
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


