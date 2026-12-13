"""Deep-ensemble baseline (3 ResNet-18 seeds) on the held-out pool (cal U test).

python -I scripts/ensemble.py
Each member's clean logits come from results/sartaj/scores/resnet18_s{0,1,2}_{cal,test}.npz.
Scores are evaluated for detecting the errors of (a) the ensemble prediction and
(b) the seed-0 single-model prediction (to compare with single-model scores).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
R = os.environ.get("MRI_RESULTS", "results/sartaj")
from scipy.special import softmax
from mri_reliability.metrics import auroc_err, aurc, ece, nll, brier, bootstrap_ci
from mri_reliability.signals import entropy

rows = []
P, y = [], None
for s in [0, 1, 2]:
    ps = []
    for part in ["cal", "test"]:
        d = np.load(f"{R}/scores/resnet18_s{s}_{part}.npz")
        ps.append(softmax(d["logits_clean"], 1))
        yy = d["y"] if part == "cal" else np.concatenate([yy, d["y"]])
    P.append(np.concatenate(ps)); y = yy
P = np.stack(P)  # (3,N,K)
pe = P.mean(0)
err_e = (pe.argmax(1) != y).astype(int)
err_0 = (P[0].argmax(1) != y).astype(int)
sc = {"ens_msp": 1 - pe.max(1), "ens_entropy": entropy(pe),
      "ens_mi": entropy(pe) - entropy(P).mean(0),
      "ens_disagree": (P.argmax(-1) != pe.argmax(1)[None]).mean(0),
      "single_msp_s0": 1 - P[0].max(1)}
for target, err in [("ensemble_errors", err_e), ("seed0_errors", err_0)]:
    for k, v in sc.items():
        lo, hi = bootstrap_ci(auroc_err, v, err, B=2000, seed=1, strata=err)
        rows.append(dict(target=target, score=k, n_err=int(err.sum()), auroc=auroc_err(v, err),
                         auroc_lo=lo, auroc_hi=hi, aurc=aurc(v, err)))
cal = dict(acc_ens=float(1 - err_e.mean()), acc_s0=float(1 - err_0.mean()),
           acc_members=[float((P[i].argmax(1) == y).mean()) for i in range(3)],
           ece_ens=ece(pe, y), nll_ens=nll(pe, y), brier_ens=brier(pe, y),
           ece_s0=ece(P[0], y), nll_s0=nll(P[0], y), brier_s0=brier(P[0], y))
os.makedirs(f"{R}/analysis", exist_ok=True)
df = pd.DataFrame(rows); df.to_csv(f"{R}/analysis/ensemble.csv", index=False)
import json; json.dump(cal, open(f"{R}/analysis/ensemble_calibration.json", "w"), indent=2)
print(df.round(3).to_string()); print(cal)
