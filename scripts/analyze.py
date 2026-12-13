"""Main statistical analysis over all trained models.

python -I scripts/analyze.py --tags resnet18_s0,resnet18_s1,resnet18_s2,efficientnet_b0_s0
Outputs (results/sartaj/analysis/): signals_<tag>.pkl, failure_detection.csv, calibration.csv,
correlation.csv, incremental.csv, risk_control_single.csv, risk_control_splits.csv,
workflow.csv, classwise.csv, ensemble.csv, summary.json
Protocol
  * val  : temperature fitting, score standardisation, fusion weights, LTT lambda grid
  * cal  : risk-control calibration (single official split)
  * test : final evaluation (single official split)
  * pool = cal U test : discrimination analyses (nothing is fitted on it) and the
           repeated random cal/test re-splitting used to study risk-control validity.
"""
import argparse, json, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
from mri_reliability.metrics import (ece, classwise_ece, nll, brier, fit_temperature, auroc_err, auprc_err, aurc,
                     eaurc, risk_at_coverage, coverage_at_risk, delong_paired, bootstrap_ci,
                     original_v1_threshold, ltt_selective_threshold, plugin_threshold,
                     selective_stats)
from mri_reliability.signals import derive

SC = os.environ.get("MRI_RESULTS", "results/sartaj") + "/scores"; OUT = os.environ.get("MRI_RESULTS", "results/sartaj") + "/analysis"
SCORES = ["msp", "msp_ts", "entropy", "margin", "mc_msp", "mc_entropy", "mc_mi", "U", "U_flip",
          "tta_entropy", "tta_mi", "S_var", "S_rho", "S_ssim", "S_iou", "S_com", "S_var_sum"]
B = 2000


def zfit(x):
    return float(np.mean(x)), float(np.std(x) + 1e-12)


def slog(x):
    return np.log(np.asarray(x) + 1e-6)


def add_joint(sig, val):
    """Joint scores. Standardisation constants and fusion weights from VAL only."""
    out = {}
    # V1 joint score: equal-weight z-scores of U and S_var (z fitted on val)
    for name, a, b in [("J_eq_US", "U", "S_var"), ("J_eq_MSP_S", "msp", "S_var"),
                       ("J_eq_US_rho", "U", "S_rho")]:
        ma, sa = zfit(val[a]); mb, sb = zfit(val[b])
        out[name] = 0.5 * (sig[a] - ma) / sa + 0.5 * (sig[b] - mb) / sb
    # log-scale equal weights (robust to heavy tails)
    for name, a, b in [("J_eqlog_US", "U", "S_var")]:
        ma, sa = zfit(slog(val[a])); mb, sb = zfit(slog(val[b]))
        out[name] = 0.5 * (slog(sig[a]) - ma) / sa + 0.5 * (slog(sig[b]) - mb) / sb
    # logistic fusion fitted on val (L2, C=1) on log features
    feats = {"LR_U_S": ["U", "S_var"], "LR_MSP_U": ["msp", "U"], "LR_MSP_U_S": ["msp", "U", "S_var"],
             "LR_MSP_S": ["msp", "S_var"]}
    for name, fs in feats.items():
        Xv = np.column_stack([slog(val[f]) for f in fs]); mu, sd = Xv.mean(0), Xv.std(0) + 1e-12
        lr = LogisticRegression(C=1.0, max_iter=1000).fit((Xv - mu) / sd, val["err"])
        X = np.column_stack([slog(sig[f]) for f in fs])
        out[name] = lr.decision_function((X - mu) / sd)
        out[name + "_coef"] = lr.coef_.ravel().tolist()
    return out


def concat(a, b):
    out = {}
    for k in a:
        if isinstance(a[k], np.ndarray) and a[k].ndim >= 1 and len(a[k]) == len(a["y"]):
            out[k] = np.concatenate([a[k], b[k]])
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="resnet18_s0")
    ap.add_argument("--splits", type=int, default=1000)
    ap.add_argument("--delta", type=float, default=0.1)
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    tags = a.tags.split(",")
    fd_rows, cal_rows, cor_rows, inc_rows, rc_rows, rcs_rows, wf_rows, cw_rows = [], [], [], [], [], [], [], []
    summary = {}
    for tag in tags:
        raw = {}
        val0 = derive(f"{SC}/{tag}_val.npz")
        Tt = fit_temperature(np.log(np.clip(val0["p"], 1e-12, 1)), val0["y"])  # log p = logits up to const
        for part in ["val", "cal", "test"]:
            raw[part] = derive(f"{SC}/{tag}_{part}.npz", temperature=Tt)
        val = raw["val"]
        for part in ["val", "cal", "test"]:
            raw[part].update({k: v for k, v in add_joint(raw[part], val).items() if not k.endswith("_coef")})
        coefs = {k: v for k, v in add_joint(val, val).items() if k.endswith("_coef")}
        pool = concat(raw["cal"], raw["test"])
        pickle.dump(dict(raw=raw, T=Tt, coefs=coefs), open(f"{OUT}/signals_{tag}.pkl", "wb"))
        err = pool["err"]; n_err = int(err.sum())
        summary[tag] = dict(temperature=Tt, fusion_coefs=coefs,
                            acc={p: float(1 - raw[p]["err"].mean()) for p in raw},
                            n={p: int(len(raw[p]["y"])) for p in raw},
                            n_err={p: int(raw[p]["err"].sum()) for p in raw},
                            degenerate_cam_frac_pool=float(np.mean(pool["degenerate"] > 0)),
                            mc_pred_acc_pool=float(1 - pool["mc_pred_err"].mean()),
                            tta_pred_acc_pool=float(1 - pool["tta_pred_err"].mean()))
        # ---------------- failure detection on pool (errors of the deterministic classifier)
        allscores = SCORES + ["J_eq_US", "J_eq_MSP_S", "J_eq_US_rho", "J_eqlog_US", "LR_U_S",
                              "LR_MSP_U", "LR_MSP_U_S", "LR_MSP_S"]
        for s in allscores:
            x = pool[s]
            r = dict(tag=tag, score=s, n=len(err), n_err=n_err, auroc=auroc_err(x, err),
                     auprc=auprc_err(x, err), aurc=aurc(x, err), eaurc=eaurc(x, err),
                     risk_cov80=risk_at_coverage(x, err, 0.8), risk_cov90=risk_at_coverage(x, err, 0.9),
                     cov_risk02=coverage_at_risk(x, err, 0.02), cov_risk05=coverage_at_risk(x, err, 0.05))
            r["auroc_lo"], r["auroc_hi"] = bootstrap_ci(auroc_err, x, err, B=B, seed=1, strata=err)
            r["auprc_lo"], r["auprc_hi"] = bootstrap_ci(auprc_err, x, err, B=B, seed=2, strata=err)
            r["aurc_lo"], r["aurc_hi"] = bootstrap_ci(aurc, x, err, B=B, seed=3)
            # test-partition-only AUROC (single split)
            r["auroc_test"] = auroc_err(raw["test"][s], raw["test"]["err"])
            fd_rows.append(r)
        # paired DeLong vs MSP and key ablation contrasts (Holm within tag)
        contrasts = [(s, "msp") for s in allscores if s != "msp"] + [("J_eq_US", "U"), ("J_eq_US", "S_var"),
                     ("LR_U_S", "U"), ("LR_MSP_U_S", "LR_MSP_U"), ("J_eq_MSP_S", "msp"), ("U", "mc_mi"),
                     ("S_var", "S_rho"), ("U", "S_var")]
        ps = []
        for s1, s2 in contrasts:
            a1, a2, z, p = delong_paired(pool[s1], pool[s2], err)
            ps.append(p)
            inc_rows.append(dict(tag=tag, kind="delong", a=s1, b=s2, auc_a=a1, auc_b=a2, diff=a1 - a2, z=z, p=p))
        k0 = len(inc_rows) - len(contrasts)
        padj = multipletests(ps, method="holm")[1]
        for i, pa in enumerate(padj):
            inc_rows[k0 + i]["p_holm"] = float(pa)
        # incremental-information regressions on pool (association, not prediction)
        Xb = {"logit_msp": slog(pool["msp"]), "log_U": slog(pool["U"]), "log_S": slog(pool["S_var"]),
              "log_S_rho": slog(pool["S_rho"]), "log_mi": slog(pool["mc_mi"])}
        def fitlr(cols):
            X = sm.add_constant(np.column_stack([(Xb[c] - Xb[c].mean()) / Xb[c].std() for c in cols]))
            return sm.Logit(err, X).fit(disp=0)
        for base, add in [(["logit_msp"], "log_U"), (["logit_msp"], "log_S"), (["log_U"], "log_S"),
                          (["logit_msp", "log_U"], "log_S"), (["logit_msp", "log_U"], "log_S_rho"),
                          (["logit_msp", "log_U", "log_mi"], "log_S")]:
            m0 = fitlr(base); m1 = fitlr(base + [add])
            lr = 2 * (m1.llf - m0.llf); p = stats.chi2.sf(lr, 1)
            inc_rows.append(dict(tag=tag, kind="lrt", a="+".join(base), b=add, z=float(m1.params[-1]),
                                 diff=float(m1.params[-1]), auc_a=np.nan, auc_b=np.nan, p=float(p),
                                 lr_stat=float(lr), coef_se=float(m1.bse[-1])))
        # 5-fold cross-validated AUROC on pool of nested models
        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        for cols in [["logit_msp"], ["log_U"], ["log_S"], ["logit_msp", "log_U"], ["logit_msp", "log_S"],
                     ["log_U", "log_S"], ["logit_msp", "log_U", "log_S"]]:
            X = np.column_stack([Xb[c] for c in cols]); oof = np.zeros(len(err))
            for tr, te in skf.split(X, err):
                mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
                lr = LogisticRegression(max_iter=1000).fit((X[tr] - mu) / sd, err[tr])
                oof[te] = lr.decision_function((X[te] - mu) / sd)
            lo, hi = bootstrap_ci(auroc_err, oof, err, B=B, seed=4, strata=err)
            inc_rows.append(dict(tag=tag, kind="cv_auroc", a="+".join(cols), b="", auc_a=auroc_err(oof, err),
                                 auc_b=np.nan, diff=np.nan, z=np.nan, p=np.nan, ci_lo=lo, ci_hi=hi))
        # ---------------- correlations U vs S variants
        for sname in ["S_var", "S_rho", "S_ssim", "S_iou", "S_com", "S_var_sum", "S_var_raw"]:
            for subset, m in [("all", np.ones(len(err), bool)), ("correct", err == 0), ("error", err == 1)]:
                u, s_ = pool["U"][m], pool[sname][m]
                pr = stats.pearsonr(u, s_); sr = stats.spearmanr(u, s_)
                lo, hi = bootstrap_ci(lambda x, y: stats.spearmanr(x, y)[0], u, s_, B=1000, seed=5)
                plo, phi = bootstrap_ci(lambda x, y: stats.pearsonr(x, y)[0], u, s_, B=1000, seed=6)
                cor_rows.append(dict(tag=tag, S=sname, subset=subset, n=int(m.sum()), pearson=pr[0], pearson_p=pr[1],
                                     pearson_lo=plo, pearson_hi=phi, spearman=sr[0], spearman_p=sr[1],
                                     spearman_lo=lo, spearman_hi=hi))
        # Pearson robustness: log-transformed, and with top 1% U removed
        u, s_ = pool["U"], pool["S_var"]
        keep = u < np.quantile(u, 0.99)
        summary[tag]["pearson_log"] = float(stats.pearsonr(slog(u), slog(s_))[0])
        summary[tag]["pearson_trim99"] = float(stats.pearsonr(u[keep], s_[keep])[0])
        # partial Spearman of S with U controlling for MSP (rank residualisation)
        rk = lambda x: stats.rankdata(x)
        def resid(yv, xv):
            X = np.column_stack([np.ones(len(xv)), xv]); bta = np.linalg.lstsq(X, yv, rcond=None)[0]
            return yv - X @ bta
        summary[tag]["partial_spearman_U_S_given_msp"] = float(np.corrcoef(
            resid(rk(u), rk(pool["msp"])), resid(rk(s_), rk(pool["msp"])))[0, 1])
        summary[tag]["spearman_msp_S"] = float(stats.spearmanr(pool["msp"], s_)[0])
        summary[tag]["spearman_msp_U"] = float(stats.spearmanr(pool["msp"], u)[0])
        # ---------------- calibration (test partition and pool) of each predictive distribution
        for part, dd in [("test", raw["test"]), ("pool", pool)]:
            for pname, pk in [("softmax", "p"), ("temp_scaled", "p_ts"), ("mc_dropout", "p_mc"),
                              ("perturbation_mean", "p_tta")]:
                P = dd[pk]; yy = dd["y"]
                r = dict(tag=tag, part=part, dist=pname, acc=float((P.argmax(1) == yy).mean()),
                         ece15=ece(P, yy, 15), ece15_mass=ece(P, yy, 15, "equal_mass"),
                         cw_ece=classwise_ece(P, yy)[0], nll=nll(P, yy), brier=brier(P, yy))
                r["ece_lo"], r["ece_hi"] = bootstrap_ci(lambda PP, YY: ece(PP, YY, 15), P, yy, B=1000, seed=7)
                r["max_abs_prob_diff_vs_softmax"] = float(np.abs(P - dd["p"]).max())
                cal_rows.append(r)
        # ---------------- class-wise analysis on pool
        for k in range(4):
            m = pool["y"] == k
            e = pool["err"][m]
            row = dict(tag=tag, cls=k, n=int(m.sum()), n_err=int(e.sum()), err_rate=float(e.mean()),
                       ece=ece(pool["p"][m], pool["y"][m]),
                       mean_U=float(pool["U"][m].mean()), mean_S=float(pool["S_var"][m].mean()),
                       spearman_US=float(stats.spearmanr(pool["U"][m], pool["S_var"][m])[0]))
            for s in ["msp", "U", "S_var", "J_eq_US"]:
                row["auroc_" + s] = auroc_err(pool[s][m], e) if 0 < e.sum() < len(e) else np.nan
            cw_rows.append(row)
        # ---------------- risk control: official split (cal -> test)
        lam_grid = {}
        for s in ["msp", "U", "J_eq_US", "LR_MSP_U_S"]:
            q = np.linspace(0.2, 1.0, 161)  # coverage levels; thresholds from VAL quantiles
            lam_grid[s] = np.unique(np.concatenate([np.quantile(raw["val"][s], q[:-1]), [np.inf]]))
        for s in ["msp", "U", "J_eq_US", "LR_MSP_U_S"]:
            rc, rt = raw["cal"], raw["test"]
            for alpha in [0.02, 0.05, 0.10, 0.15, 0.20]:
                for meth in ["v1_conformal", "plugin", "ltt"]:
                    if meth == "v1_conformal":
                        lam = original_v1_threshold(rc[s], 1 - rc["err"], alpha)
                    elif meth == "plugin":
                        lam = plugin_threshold(rc[s], rc["err"], alpha)
                    else:
                        lam = ltt_selective_threshold(rc[s], rc["err"], lam_grid[s], alpha, a.delta)
                    cov, risk, nacc = selective_stats(rt[s], rt["err"], lam)
                    ccov, crisk, _ = selective_stats(rc[s], rc["err"], lam)
                    # exact Clopper-Pearson 95% CI of test selective risk
                    k_ = int(round(risk * nacc))
                    lo = stats.beta.ppf(0.025, k_, nacc - k_ + 1) if k_ > 0 else 0.0
                    hi = stats.beta.ppf(0.975, k_ + 1, nacc - k_) if nacc > 0 else 1.0
                    rc_rows.append(dict(tag=tag, score=s, alpha=alpha, method=meth, threshold=float(lam),
                                        test_coverage=cov, test_risk=risk, test_n_acc=nacc, test_err_acc=k_,
                                        risk_ci_lo=lo, risk_ci_hi=hi, cal_coverage=ccov, cal_risk=crisk))
        # ---------------- risk control: repeated random re-splitting of pool
        rng = np.random.default_rng(11)
        n = len(err)
        for rep in range(a.splits):
            perm = rng.permutation(n); ci, ti = perm[: n // 2], perm[n // 2:]
            for s in ["msp", "U", "J_eq_US"]:
                x = pool[s]
                for alpha in [0.02, 0.05, 0.10]:
                    for meth in ["v1_conformal", "plugin", "ltt"]:
                        if meth == "v1_conformal":
                            lam = original_v1_threshold(x[ci], 1 - err[ci], alpha)
                        elif meth == "plugin":
                            lam = plugin_threshold(x[ci], err[ci], alpha)
                        else:
                            lam = ltt_selective_threshold(x[ci], err[ci], lam_grid[s], alpha, a.delta)
                        cov, risk, nacc = selective_stats(x[ti], err[ti], lam)
                        rcs_rows.append((tag, rep, s, alpha, meth, cov, risk, nacc))
        # ---------------- simulated triage (expected values; no sampling)
        x_rank = {"msp": pool["msp"], "U": pool["U"], "S_var": pool["S_var"], "J_eq_US": pool["J_eq_US"],
                  "random": rng.random(n)}
        diff = (pool["msp"] - pool["msp"].mean()) / pool["msp"].std()
        for acc_r in [0.85, 0.90, 0.95, 0.98]:
            for beta in [0.0, 1.0, 2.0]:
                w = np.exp(beta * diff)
                # scale c so that the population-average reader error equals 1-acc_r after clipping to [0,1]
                lo_c, hi_c = 0.0, 1e3 / w.min()
                for _ in range(100):
                    c_ = 0.5 * (lo_c + hi_c)
                    lo_c, hi_c = (c_, hi_c) if np.clip(c_ * w, 0, 1).mean() < 1 - acc_r else (lo_c, c_)
                pr_err = np.clip(c_ * w, 0, 1)
                for s, x in x_rank.items():
                    o = np.argsort(-x)  # defer highest-risk first
                    for d in np.round(np.arange(0, 0.61, 0.05), 2):
                        k_ = int(round(d * n)); dfr = np.zeros(n, bool); dfr[o[:k_]] = True
                        ai_err = err[~dfr].sum(); hum_err = pr_err[dfr].sum()
                        ai_err_on_deferred = err[dfr].sum()
                        wf_rows.append(dict(tag=tag, reader_acc=acc_r, beta=beta, score=s, defer=d,
                                            errors_per_1000=1000 * (ai_err + hum_err) / n,
                                            ai_only_errors_per_1000=1000 * err.sum() / n,
                                            ai_errors_routed_per_1000=1000 * ai_err_on_deferred / n,
                                            reader_errors_per_1000=1000 * hum_err / n,
                                            residual_ai_errors_per_1000=1000 * ai_err / n))
        print(tag, json.dumps(summary[tag])[:400], flush=True)
    pd.DataFrame(fd_rows).to_csv(f"{OUT}/failure_detection.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(f"{OUT}/calibration.csv", index=False)
    pd.DataFrame(cor_rows).to_csv(f"{OUT}/correlation.csv", index=False)
    pd.DataFrame(inc_rows).to_csv(f"{OUT}/incremental.csv", index=False)
    pd.DataFrame(rc_rows).to_csv(f"{OUT}/risk_control_single.csv", index=False)
    pd.DataFrame(rcs_rows, columns=["tag", "rep", "score", "alpha", "method", "coverage", "risk", "n_acc"]) \
        .to_csv(f"{OUT}/risk_control_splits.csv", index=False)
    pd.DataFrame(wf_rows).to_csv(f"{OUT}/workflow.csv", index=False)
    pd.DataFrame(cw_rows).to_csv(f"{OUT}/classwise.csv", index=False)
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
