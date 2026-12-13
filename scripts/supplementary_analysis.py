"""Supplementary analysis of EXISTING outputs only (no training, no inference, no long simulation).

python -I scripts/supplementary_analysis.py
Reads results*/analysis/signals_*.pkl, results*/data/*, results*/analysis/*.csv.
Writes results/supplementary/*.csv|json. Every quantity is computed on the held-out pool
(cal U test) of each model unless noted; nothing is fitted on the pool except the explicitly
labelled cross-fitted (5-fold) fusion used as an optimistic upper bound.
"""
import json, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

OUT = "results/supplementary"; os.makedirs(OUT, exist_ok=True)
MODELS = [("C", "results/combined", t) for t in ["resnet18_s0", "resnet18_s1", "efficientnet_b0_s0"]] + \
         [("S", "results/sartaj", t) for t in ["resnet18_s0", "resnet18_s1", "resnet18_s2"]]
LAB = {"C": "Combined-7153", "S": "SARTAJ"}
rng0 = np.random.default_rng(2027)


def pool(d):
    r = d["raw"]; n = len(r["cal"]["y"])
    return {k: np.concatenate([v, r["test"][k]]) for k, v in r["cal"].items()
            if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n}


def slog(x):
    return np.log(np.asarray(x) + 1e-6)


def crossfit(p, cols, seed=0):
    """5-fold cross-fitted logistic fusion on the pool (optimistic: uses pool labels)."""
    X = np.column_stack([slog(p[c]) for c in cols]); e = p["err"]; oof = np.zeros(len(e))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, e):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
        oof[te] = LogisticRegression(max_iter=1000).fit((X[tr] - mu) / sd, e[tr]).decision_function((X[te] - mu) / sd)
    return oof


def deferred(score, c):
    """Indicator of the (1-c) fraction with the highest risk (ties broken by index)."""
    n = len(score); k = n - int(np.floor(c * n)); o = np.argsort(-score, kind="mergesort")
    m = np.zeros(n, bool); m[o[:k]] = True
    return m


rows_dec, rows_quad, rows_flip, rows_delta, rows_red, rows_coef, rows_acc_err = [], [], [], [], [], [], []
for ds, R, tag in MODELS:
    d = pickle.load(open(f"{R}/analysis/signals_{tag}.pkl", "rb")); p = pool(d); e = p["err"]; n = len(e)
    p["CF_MSP_U_S"] = crossfit(p, ["msp", "U", "S_var"]); p["CF_MSP"] = crossfit(p, ["msp"])
    p["CF_MSP_U"] = crossfit(p, ["msp", "U"])
    # --- 1. decision-level comparison at fixed coverage (paired bootstrap of the difference)
    for c in [0.80, 0.90, 0.95]:
        dm = deferred(p["msp"], c)
        for alt in ["LR_MSP_U_S", "CF_MSP_U_S", "U", "S_var", "J_eq_US", "mc_mi"]:
            da = deferred(p[alt], c)
            caught_m, caught_a = int((dm & (e == 1)).sum()), int((da & (e == 1)).sum())
            only_a = int((da & ~dm & (e == 1)).sum()); only_m = int((dm & ~da & (e == 1)).sum())
            diffs = []
            for _ in range(2000):
                i = rng0.integers(0, n, n)
                # re-rank inside the bootstrap sample
                dmb = deferred(p["msp"][i], c); dab = deferred(p[alt][i], c)
                diffs.append(((dab & (e[i] == 1)).sum() - (dmb & (e[i] == 1)).sum()) * 1000 / n)
            lo, hi = np.quantile(diffs, [0.025, 0.975])
            rows_dec.append(dict(dataset=LAB[ds], model=tag, coverage=c, n=n, n_err=int(e.sum()), n_deferred=int(dm.sum()),
                                 alt=alt, err_caught_msp=caught_m, err_caught_alt=caught_a,
                                 delta_err_caught=caught_a - caught_m, delta_per_1000=(caught_a - caught_m) * 1000 / n,
                                 delta_ci_lo=lo, delta_ci_hi=hi, errors_only_alt=only_a, errors_only_msp=only_m,
                                 jaccard_deferred=float((dm & da).sum() / (dm | da).sum()),
                                 frac_deferred_sets_shared=float((dm & da).sum() / dm.sum()),
                                 sel_risk_msp=float(e[~dm].mean()), sel_risk_alt=float(e[~da].mean())))
    # --- 2. stability x correctness quadrants (median split of S_var on the pool)
    med = np.median(p["S_var"]); st = p["S_var"] <= med
    conf = 1 - p["msp"]
    for name, m in [("stable_correct", st & (e == 0)), ("stable_error", st & (e == 1)),
                    ("unstable_correct", ~st & (e == 0)), ("unstable_error", ~st & (e == 1))]:
        rows_quad.append(dict(dataset=LAB[ds], model=tag, group=name, n=int(m.sum()), frac_of_pool=float(m.mean()),
                              median_conf=float(np.median(conf[m])) if m.any() else np.nan,
                              frac_conf_ge_0_9=float((conf[m] >= 0.9).mean()) if m.any() else np.nan,
                              median_U=float(np.median(p["U"][m])) if m.any() else np.nan,
                              mean_flip=float(p["U_flip"][m].mean()) if m.any() else np.nan,
                              class_counts=json.dumps(np.bincount(p["y"][m], minlength=4).tolist()),
                              pred_counts=json.dumps(np.bincount(p["pred"][m], minlength=4).tolist())))
    rows_quad.append(dict(dataset=LAB[ds], model=tag, group="share_of_errors_that_are_stable", n=int((st & (e == 1)).sum()),
                          frac_of_pool=float((st & (e == 1)).sum() / e.sum())))
    # confident errors: how many errors have confidence >= 0.9, and how stable are they
    ce = (e == 1) & (conf >= 0.9)
    rows_quad.append(dict(dataset=LAB[ds], model=tag, group="confident_errors_conf>=0.9", n=int(ce.sum()),
                          frac_of_pool=float(ce.sum() / e.sum()),
                          median_U=float(np.median(p["U"][ce])) if ce.any() else np.nan,
                          mean_flip=float(p["U_flip"][ce].mean()) if ce.any() else np.nan,
                          median_conf=float((p["S_var"][ce] <= med).mean()) if ce.any() else np.nan))  # here: frac stable
    # --- 3. flip-conditional analysis: does S detect errors when no prediction flips?
    for sub, m in [("no_flip (U_flip=0)", p["U_flip"] == 0), ("any_flip (U_flip>0)", p["U_flip"] > 0)]:
        ee = e[m]; r = dict(dataset=LAB[ds], model=tag, subset=sub, n=int(m.sum()), n_err=int(ee.sum()),
                             err_rate=float(ee.mean()) if m.any() else np.nan)
        for s in ["msp", "U", "S_var", "S_rho"]:
            r["auroc_" + s] = roc_auc_score(ee, p[s][m]) if 0 < ee.sum() < len(ee) else np.nan
        rows_flip.append(r)
    # --- 4. paired AUROC difference vs MSP (paired stratified bootstrap)
    base = roc_auc_score(e, p["msp"]); pos, neg = np.where(e == 1)[0], np.where(e == 0)[0]
    for s in ["msp_ts", "entropy", "mc_mi", "U", "U_flip", "tta_entropy", "S_var", "S_rho", "S_ssim", "S_iou", "S_com",
              "J_eq_US", "LR_MSP_U", "LR_MSP_U_S", "CF_MSP_U", "CF_MSP_U_S"]:
        dlt = roc_auc_score(e, p[s]) - base; bs = []
        for _ in range(2000):
            i = np.concatenate([rng0.choice(pos, len(pos)), rng0.choice(neg, len(neg))])
            bs.append(roc_auc_score(e[i], p[s][i]) - roc_auc_score(e[i], p["msp"][i]))
        lo, hi = np.quantile(bs, [0.025, 0.975])
        rows_delta.append(dict(dataset=LAB[ds], model=tag, score=s, auroc=roc_auc_score(e, p[s]), auroc_msp=base,
                               delta=dlt, lo=lo, hi=hi))
    # --- 5. redundancy: Spearman matrix among signals
    sig = ["msp", "mc_mi", "U", "U_flip", "S_var", "S_rho", "S_ssim", "S_iou", "S_com"]
    M = stats.spearmanr(np.column_stack([p[s] for s in sig]))[0]
    for i, a in enumerate(sig):
        for j, b in enumerate(sig):
            rows_red.append(dict(dataset=LAB[ds], model=tag, a=a, b=b, rho=M[i, j]))
    # --- 6. validation-fitted fusion coefficients (stability across models)
    for k, v in d["coefs"].items():
        rows_coef.append(dict(dataset=LAB[ds], model=tag, fusion=k.replace("_coef", ""), coefs=json.dumps([round(x, 3) for x in v])))
    # --- 7. errors accepted by the certified LTT threshold (official cal -> test split)
    rc = pd.read_csv(f"{R}/analysis/risk_control_single.csv")
    te = d["raw"]["test"]
    for a in [0.02, 0.05, 0.10]:
        r = rc[(rc.tag == tag) & (rc.score == "msp") & (rc.alpha == a) & (rc.method == "ltt")]
        if not len(r):
            continue
        lam = r.threshold.iloc[0]; acc = te["msp"] <= lam; ae = acc & (te["err"] == 1)
        rows_acc_err.append(dict(dataset=LAB[ds], model=tag, alpha=a, threshold=lam, coverage=float(acc.mean()),
                                 n_accepted=int(acc.sum()), accepted_errors=int(ae.sum()),
                                 deferred_errors=int((~acc & (te["err"] == 1)).sum()),
                                 deferred_correct=int((~acc & (te["err"] == 0)).sum()),
                                 accepted_err_true_class=json.dumps(np.bincount(te["y"][ae], minlength=4).tolist()),
                                 accepted_err_pred_class=json.dumps(np.bincount(te["pred"][ae], minlength=4).tolist()),
                                 accepted_err_median_conf=float(np.median(1 - te["msp"][ae])) if ae.any() else np.nan))
    print("done", ds, tag, flush=True)

for name, rows in [("decision_level", rows_dec), ("quadrants", rows_quad), ("flip_conditional", rows_flip),
                   ("paired_delta_auroc", rows_delta), ("redundancy_spearman", rows_red), ("fusion_coefficients", rows_coef),
                   ("ltt_accepted_errors", rows_acc_err)]:
    pd.DataFrame(rows).to_csv(f"{OUT}/{name}.csv", index=False)

# --- 8. duplicate-structure analysis
dup = []
for ds, R in [("C", "results/combined"), ("S", "results/sartaj")]:
    m = pd.read_csv(f"{R}/data/manifest.csv"); pr = pd.read_csv(f"{R}/data/neardup_pairs.csv")
    gs = m.groupby("group").size(); m["gsize"] = m.group.map(gs)
    for c, g in m.groupby("cls"):
        dup.append(dict(dataset=LAB[ds], cls=c, n=len(g), frac_in_dup_group=float((g.gsize > 1).mean()),
                        median_group_size_if_dup=float(g[g.gsize > 1].gsize.median()) if (g.gsize > 1).any() else np.nan))
    cc = pr[pr.label_i != pr.label_j]
    names = sorted(m.cls.unique())
    for (a, b), k in cc.groupby([cc.label_i.map(lambda i: names[i]), cc.label_j.map(lambda i: names[i])]).size().items():
        dup.append(dict(dataset=LAB[ds], cls=f"conflict:{a}<->{b}", n=int(k)))
    hist = gs.value_counts().sort_index()
    dup.append(dict(dataset=LAB[ds], cls="group_size_hist", n=int(len(gs)), frac_in_dup_group=np.nan,
                    median_group_size_if_dup=float(gs[gs > 1].median()), note=json.dumps({int(k): int(v) for k, v in hist.items()})))
    if "official_split" in m and m.official_split.nunique() > 1:
        cs = pr[pr.path_i.str.split("/").str[0] != pr.path_j.str.split("/").str[0]]
        dup.append(dict(dataset=LAB[ds], cls="cross_split_pairs_exact(phash=0)", n=int((cs.phash_dist == 0).sum())))
pd.DataFrame(dup).to_csv(f"{OUT}/duplicate_structure.csv", index=False)

# --- 9. seed / architecture variability summary from final failure_detection.csv
fd = pd.concat([pd.read_csv("results/combined/analysis/failure_detection.csv").assign(dataset="Combined-7153"),
                pd.read_csv("results/sartaj/analysis/failure_detection.csv").assign(dataset="SARTAJ")])
v = fd.groupby(["dataset", "score"]).auroc.agg(["mean", "std", "min", "max", "count"]).reset_index()
v.to_csv(f"{OUT}/seed_arch_variability.csv", index=False)
print("all done")
