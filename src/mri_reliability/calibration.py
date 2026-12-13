"""Calibration metrics: ECE, class-wise ECE, NLL, Brier score, temperature scaling.

Moved verbatim from the original ``code/metrics.py``."""
import numpy as np
from scipy import stats
from scipy.special import softmax, logsumexp
from sklearn.metrics import roc_auc_score, average_precision_score



# ------------------------------------------------------------------ calibration
def ece(probs, y, n_bins=15, scheme="equal_width"):
    """Top-label ECE. Confidence = max probability; bins equal-width on [0,1]
    (or equal-mass when scheme='equal_mass'). Returns ECE in [0,1]."""
    conf = probs.max(1); acc = (probs.argmax(1) == y).astype(float)
    if scheme == "equal_width":
        edges = np.linspace(0, 1, n_bins + 1)
    else:
        edges = np.quantile(conf, np.linspace(0, 1, n_bins + 1)); edges[0], edges[-1] = 0, 1
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return e


def classwise_ece(probs, y, n_bins=15):
    """Class-wise ECE (Kull et al./Nixon et al.): mean over classes of the ECE of
    the one-vs-rest probability p_k, equal-width bins."""
    K = probs.shape[1]; out = []
    edges = np.linspace(0, 1, n_bins + 1)
    for k in range(K):
        p = probs[:, k]; t = (y == k).astype(float)
        idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
        e = 0.0
        for b in range(n_bins):
            m = idx == b
            if m.any():
                e += m.mean() * abs(t[m].mean() - p[m].mean())
        out.append(e)
    return float(np.mean(out)), out


def nll(probs, y):
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1))))


def brier(probs, y):
    oh = np.eye(probs.shape[1])[y]
    return float(np.mean(np.sum((probs - oh) ** 2, 1)))


def fit_temperature(logits, y):
    """Temperature scaling (Guo et al. 2017): minimise NLL over T>0 (grid + refine)."""
    def f(t):
        z = logits / t
        return -np.mean(z[np.arange(len(y)), y] - logsumexp(z, 1))
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 400))
    t0 = grid[np.argmin([f(t) for t in grid])]
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(f, bounds=(t0 / 1.5, t0 * 1.5), method="bounded")
    return float(r.x)


