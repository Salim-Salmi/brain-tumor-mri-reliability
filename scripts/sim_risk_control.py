"""Synthetic validation of risk-control procedures (Concern 1).

Ground truth is known analytically: risk score r ~ U(0,1) and P(error | r) = g(r).
True selective risk at threshold lam:  R(lam) = (1/lam) * int_0^lam g(u) du,
true coverage = lam,  true false-rejection rate among correct predictions:
FRR(lam) = int_lam^1 (1-g) / int_0^1 (1-g).

python -I scripts/sim_risk_control.py --out results/simulation
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from mri_reliability.metrics import original_v1_threshold, ltt_selective_threshold, plugin_threshold

SCEN = {
    # name: (g(r) vectorised, description)
    "informative": (lambda r: 0.005 + 0.45 * r ** 4, "error prob rises steeply with score"),
    "weak": (lambda r: 0.05 + 0.12 * r, "weakly informative score"),
    "uninformative": (lambda r: 0.08 + 0 * r, "score unrelated to error"),
}
GRID = np.linspace(0, 1, 100001)


def true_quantities(g, lam):
    lam = float(np.clip(lam, 0, 1))
    if lam <= 0:
        return 0.0, 0.0, 1.0
    u = GRID[GRID <= lam]
    R = np.trapezoid(g(u), u) / lam
    tot_c = np.trapezoid(1 - g(GRID), GRID)
    v = GRID[GRID >= lam]
    frr = np.trapezoid(1 - g(v), v) / tot_c if len(v) > 1 else 0.0
    return float(R), lam, float(frr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/simulation")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--delta", type=float, default=0.1)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(7)
    lambdas = np.linspace(0.2, 1.0, 401)  # fixed, data-independent grid (starts at 20% coverage)
    rows = []
    for sname, (g, desc) in SCEN.items():
        for n in [250, 500, 1000]:
            for alpha in [0.02, 0.05, 0.10]:
                res = {m: dict(R=[], cov=[], frr=[], Remp=[]) for m in ["v1_conformal", "plugin", "ltt"]}
                for _ in range(a.reps):
                    r = rng.random(n); err = (rng.random(n) < g(r)).astype(int)
                    thr = {"v1_conformal": original_v1_threshold(r, 1 - err, alpha),
                           "plugin": plugin_threshold(r, err, alpha),
                           "ltt": ltt_selective_threshold(r, err, lambdas, alpha, a.delta)}
                    rt = rng.random(486); et = (rng.random(486) < g(rt)).astype(int)
                    for m, t in thr.items():
                        t = 1.0 if t == np.inf else (0.0 if t == -np.inf else t)
                        acc_t = rt <= t
                        res[m]["Remp"].append(et[acc_t].mean() if acc_t.any() else 0.0)
                        R, cov, frr = true_quantities(g, t)
                        res[m]["R"].append(R); res[m]["cov"].append(cov); res[m]["frr"].append(frr)
                for m, d in res.items():
                    Remp = np.array(d["Remp"])
                    R = np.array(d["R"]); cov = np.array(d["cov"]); frr = np.array(d["frr"])
                    rows.append(dict(scenario=sname, n_cal=n, alpha=alpha, method=m,
                                     violation_rate=float((R > alpha).mean()),
                                     empirical_violation_rate_ntest486=float((Remp > alpha).mean()),
                                     mean_true_risk=float(R.mean()),
                                     mean_coverage=float(cov.mean()),
                                     frr_violation_rate=float((frr > alpha).mean()),
                                     mean_frr=float(frr.mean())))
                print(sname, n, alpha, [(r_["method"], round(r_["violation_rate"], 3), round(r_["mean_coverage"], 3))
                                        for r_ in rows[-3:]], flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "sim_risk_control.csv"), index=False)
    json.dump(dict(reps=a.reps, delta=a.delta, scenarios={k: v[1] for k, v in SCEN.items()}),
              open(os.path.join(a.out, "sim_config.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
