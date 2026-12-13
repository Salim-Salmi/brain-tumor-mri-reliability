"""Generate LaTeX tables (manuscript/tables/*.tex) and a machine-readable number trace
(results/reports/numbers.json) from verified outputs. Every number in the manuscript text is
taken from results/reports/numbers.json.

python -I scripts/make_tables.py
"""
import json, os, sys
import numpy as np, pandas as pd

T = "manuscript/tables"; os.makedirs(T, exist_ok=True)
DS = {"C": ("results/combined", "Combined-7153"), "S": ("results/sartaj", "SARTAJ")}
TAGLAB = {"resnet18_s0": "RN18-s0", "resnet18_s1": "RN18-s1", "resnet18_s2": "RN18-s2", "efficientnet_b0_s0": "EffB0"}
NUM = {}


def csv(ds, name):
    p = f"{DS[ds][0]}/analysis/{name}"
    return pd.read_csv(p) if os.path.exists(p) else None


def tags(ds):
    fd = csv(ds, "failure_detection.csv")
    order = ["resnet18_s0", "resnet18_s1", "resnet18_s2", "efficientnet_b0_s0"]
    return [t for t in order if fd is not None and t in set(fd.tag)]


def f3(x):
    return f"{x:.3f}"


def w(name, s):
    open(f"{T}/{name}.tex", "w").write(s)


# ------------------------------------------------------------------ T1 data audit
def t_data():
    rows = []
    for k in ["C", "S"]:
        a = json.load(open(f"{DS[k][0]}/data/data_audit.json"))
        pc = a["partition_counts"]
        n = {p: sum(pc[p].values()) for p in pc}
        r = dict(ds=DS[k][1], n=a["n_images"], exact=a["exact_dup_pixels_extra_copies"], pairs=a["near_dup_pairs"],
                 groups=a["n_groups_size_gt1"], ingroups=a["images_in_dup_groups"],
                 conflict=f'{a["label_conflict_groups"]} / {a["images_in_label_conflict_groups"]}',
                 cross=a["pairs_cross_official_split"], testdup=a["test_images_with_train_neardup"],
                 split=f'{n["train"]}/{n["val"]}/{n["cal"]}/{n["test"]}')
        rows.append(r); NUM[f"data_{k}"] = a | {"partition_totals": n}
    s = "\\begin{table}[t]\n\\centering\n\\caption{Data-integrity audit and duplicate-aware split. Near-duplicates: pHash$\\le$6 and dHash$\\le$8 bits; groups by union--find.}\n\\label{tab:data}\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\resizebox{\\columnwidth}{!}{%\n\\begin{tabular}{lrr}\n\\toprule\n & Combined-7153 & SARTAJ \\\\\n\\midrule\n"
    for lab, key in [("Images", "n"), ("Extra pixel-identical copies", "exact"), ("Near-duplicate pairs", "pairs"),
                     ("Duplicate groups (size $>$1)", "groups"), ("Images in duplicate groups", "ingroups"),
                     ("Label-conflict groups/images (excl.)", "conflict"),
                     ("Pairs across official Train/Test", "cross"), ("Official test imgs with train near-dup.", "testdup"),
                     ("Split train/val/cal/test", "split")]:
        vals = [str(r[key]) for r in rows]
        if key in ("cross", "testdup"):
            vals[0] = "n/a"
        s += f"{lab} & {vals[0]} & {vals[1]} \\\\\n"
    s += "\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
    w("tab_data", s)


# ------------------------------------------------------------------ T2 accuracy & calibration
def t_calib():
    s = ("\\begin{table*}[t]\n\\centering\n\\caption{Accuracy and calibration on the test partition (ECE: 15 equal-width bins, 95\\% bootstrap CI). "
         "Pert.-mean = average softmax over the clean and 10 perturbed inputs.}\n\\label{tab:calib}\n\\footnotesize\n\\setlength{\\tabcolsep}{2.5pt}\n"
         "\\begin{tabular}{llcccccc}\n\\toprule\nData/model & Distribution & Acc. & ECE [95\\% CI] & cw-ECE & NLL & Brier & $T$ \\\\\n\\midrule\n")
    for k in ["C", "S"]:
        c = csv(k, "calibration.csv"); sm = json.load(open(f"{DS[k][0]}/analysis/summary.json"))
        for t in tags(k):
            d = c[(c.tag == t) & (c.part == "test")]
            for i, (dist, lab) in enumerate([("softmax", "Softmax"), ("temp_scaled", "Temp.\\ scaled"), ("mc_dropout", "MC dropout"),
                                             ("perturbation_mean", "Pert.-mean")]):
                r = d[d.dist == dist].iloc[0]
                NUM[f"cal_{k}_{t}_{dist}"] = r.to_dict()
                name = f"{DS[k][1][:4]}./{TAGLAB[t]}" if i == 0 else ""
                tt = f"{sm[t]['temperature']:.2f}" if dist == "temp_scaled" else ""
                s += f"{name} & {lab} & {r.acc:.3f} & {r.ece15:.3f} [{r.ece_lo:.3f}, {r.ece_hi:.3f}] & {r.cw_ece:.3f} & {r.nll:.3f} & {r.brier:.3f} & {tt} \\\\\n"
            s += "\\addlinespace[1pt]\n"
        if k == "S" and os.path.exists("results/sartaj/analysis/ensemble_calibration.json"):
            e = json.load(open("results/sartaj/analysis/ensemble_calibration.json")); NUM["ensemble_S"] = e
            s += f"SART./Ens.\\,(3) & Mean softmax (pool) & {e['acc_ens']:.3f} & {e['ece_ens']:.3f} & -- & {e['nll_ens']:.3f} & {e['brier_ens']:.3f} & \\\\\n"
    s += "\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    w("tab_calib", s)


# ------------------------------------------------------------------ T3 failure detection
SC = [("msp", "MSP"), ("msp_ts", "MSP (TS)"), ("entropy", "Entropy"), ("mc_msp", "MC-dropout MSP"), ("mc_mi", "MC-dropout MI"),
      ("U", "$U$ (pert.\\ variance)"), ("U_flip", "$U_{\\mathrm{flip}}$"), ("tta_entropy", "Pert.\\ entropy"),
      ("S_var", "$S_{\\mathrm{var}}$ (V1)"), ("S_rho", "$S_\\rho$"), ("S_ssim", "$S_{\\mathrm{SSIM}}$"), ("S_iou", "$S_{\\mathrm{IoU}}$"),
      ("S_com", "$S_{\\mathrm{CoM}}$"), ("J_eq_US", "$J$ (V1, equal wts.)"), ("LR_U_S", "LR($U$,$S$)"),
      ("LR_MSP_U", "LR(MSP,$U$)"), ("LR_MSP_S", "LR(MSP,$S$)"), ("LR_MSP_U_S", "LR(MSP,$U$,$S$)")]


def t_fd():
    fdC, fdS = csv("C", "failure_detection.csv"), csv("S", "failure_detection.csv")
    tc, ts = tags("C"), tags("S")
    prim = "resnet18_s0"
    ncol = 3 + len(tc) - 1 + len(ts)
    s = ("\\begin{table*}[t]\n\\centering\n\\caption{Error detection on the held-out pool (calibration $\\cup$ test; nothing fitted on it). "
         "Columns 2--5: Combined-7153 ResNet-18 seed 0 with 95\\% bootstrap CIs; remaining columns: AUROC of the other models. "
         "AURC $\\times10^2$; R@80: selective risk (\\%) at 80\\% coverage; C@2: largest coverage with risk $\\le$2\\%. "
         "Bold: best AUROC per column. $^\\dagger$: AUROC lower than MSP (paired DeLong, Holm-adjusted $p<0.05$).}\n"
         "\\label{tab:fd}\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n")
    s += "\\begin{tabular}{l" + "c" * 4 + "c" * (len(tc) - 1) + "c" * len(ts) + "}\n\\toprule\n"
    s += f" & \\multicolumn{{{4 + len(tc) - 1}}}{{c}}{{Combined-7153}} & \\multicolumn{{{len(ts)}}}{{c}}{{SARTAJ}} \\\\\n"
    s += "\\cmidrule(lr){2-" + str(4 + len(tc)) + "}\\cmidrule(lr){" + str(5 + len(tc)) + "-" + str(4 + len(tc) + len(ts)) + "}\n"
    s += " & ".join(["Score", "AUROC (RN18-s0)", "AURC", "R@80", "C@2"] + [TAGLAB[t] for t in tc if t != prim] + [TAGLAB[t] for t in ts]) + " \\\\\n\\midrule\n"
    incC, incS = csv("C", "incremental.csv"), csv("S", "incremental.csv")

    def worse(inc, t, sc):
        d = inc[(inc.tag == t) & (inc.kind == "delong") & (inc.a == sc) & (inc.b == "msp")]
        return len(d) and d.iloc[0].p_holm < 0.05 and d.iloc[0]["diff"] < 0
    best = {}
    for ds, fd, tl in [("C", fdC, tc), ("S", fdS, ts)]:
        for t in tl:
            d = fd[(fd.tag == t) & fd.score.isin([x for x, _ in SC])]
            best[(ds, t)] = d.loc[d.auroc.idxmax(), "score"]
    for sc, lab in SC:
        r = fdC[(fdC.tag == prim) & (fdC.score == sc)].iloc[0]
        NUM[f"fd_C_{prim}_{sc}"] = r.to_dict()
        b = lambda ds, t, v: f"\\textbf{{{v}}}" if best[(ds, t)] == sc else v
        dag = lambda inc, t: "$^\\dagger$" if worse(inc, t, sc) else ""
        row = f"{lab} & {b('C', prim, f'{r.auroc:.3f}')}{dag(incC, prim)} [{r.auroc_lo:.3f}, {r.auroc_hi:.3f}] & {100*r.aurc:.2f} & {100*r.risk_cov80:.1f} & {r.cov_risk02:.2f}"
        for t in tc:
            if t == prim:
                continue
            rr = fdC[(fdC.tag == t) & (fdC.score == sc)].iloc[0]; NUM[f"fd_C_{t}_{sc}"] = rr.to_dict()
            row += f" & {b('C', t, f'{rr.auroc:.3f}')}{dag(incC, t)}"
        for t in ts:
            rr = fdS[(fdS.tag == t) & (fdS.score == sc)].iloc[0]; NUM[f"fd_S_{t}_{sc}"] = rr.to_dict()
            row += f" & {b('S', t, f'{rr.auroc:.3f}')}{dag(incS, t)}"
        s += row + " \\\\\n"
        if sc in ("mc_mi", "tta_entropy", "S_com", "LR_U_S"):
            s += "\\addlinespace[2pt]\n"
    nerr = [str(int(fdC[fdC.tag == t].n_err.iloc[0])) for t in tc] + [str(int(fdS[fdS.tag == t].n_err.iloc[0])) for t in ts]
    s += "\\midrule\nErrors / pool size & " + f"\\multicolumn{{4}}{{c}}{{{nerr[0]} / {int(fdC[fdC.tag==prim].n.iloc[0])}}}" + "".join(f" & {e}" for e in nerr[1:]) + " \\\\\n"
    s += "\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    w("tab_fd", s)


# ------------------------------------------------------------------ T4 incremental value + correlation
def t_inc():
    s = ("\\begin{table*}[t]\n\\centering\n\\caption{Relationship between perturbation sensitivity $U$ and explanation instability $S_{\\mathrm{var}}$, "
         "and incremental information about errors (held-out pool). $\\rho$: Spearman [95\\% bootstrap CI]; $\\rho_{\\mid\\mathrm{MSP}}$: partial Spearman given MSP. "
         "LRT: likelihood-ratio $\\chi^2_1$ for adding $\\log S_{\\mathrm{var}}$ to a logistic model of the error with logit-MSP and $\\log U$ (coefficient per SD). "
         "CV-AUROC: 5-fold cross-validated AUROC of nested logistic models. $\\Delta$: paired DeLong difference LR(MSP,$U$,$S$)$-$LR(MSP,$U$) with fusion fitted on $\\mathcal{D}_{\\mathrm{val}}$.}\n"
         "\\label{tab:inc}\n\\footnotesize\n\\setlength{\\tabcolsep}{2.6pt}\n\\begin{tabular}{llcccccccc}\n\\toprule\n"
         "Data & Model & $\\rho(U,S)$ & $r$ raw / log & $\\rho_{\\mid\\mathrm{MSP}}$ & LRT $\\chi^2$ ($p$), coef. & CV: MSP & MSP+$U$ & MSP+$U$+$S$ & $\\Delta$ AUROC ($p$) \\\\\n\\midrule\n")
    for k in ["C", "S"]:
        cor, inc = csv(k, "correlation.csv"), csv(k, "incremental.csv"); sm = json.load(open(f"{DS[k][0]}/analysis/summary.json"))
        for i, t in enumerate(tags(k)):
            c = cor[(cor.tag == t) & (cor.S == "S_var") & (cor.subset == "all")].iloc[0]
            l = inc[(inc.tag == t) & (inc.kind == "lrt") & (inc.a == "logit_msp+log_U") & (inc.b == "log_S")].iloc[0]
            cv = inc[(inc.tag == t) & (inc.kind == "cv_auroc")].set_index("a")
            dl = inc[(inc.tag == t) & (inc.kind == "delong") & (inc.a == "LR_MSP_U_S") & (inc.b == "LR_MSP_U")].iloc[0]
            NUM[f"inc_{k}_{t}"] = dict(spearman=c.spearman, lo=c.spearman_lo, hi=c.spearman_hi, pearson=c.pearson,
                                       pearson_log=sm[t]["pearson_log"], pearson_trim=sm[t]["pearson_trim99"],
                                       partial=sm[t]["partial_spearman_U_S_given_msp"], lrt=l.lr_stat, lrt_p=l.p, coef=l.z,
                                       cv_msp=cv.loc["logit_msp", "auc_a"], cv_msp_u=cv.loc["logit_msp+log_U", "auc_a"],
                                       cv_all=cv.loc["logit_msp+log_U+log_S", "auc_a"], dl_diff=dl["diff"], dl_p=dl.p, dl_pholm=dl.p_holm,
                                       spearman_msp_S=sm[t]["spearman_msp_S"], spearman_msp_U=sm[t]["spearman_msp_U"])
            pstr = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"
            s += (f"{DS[k][1] if i == 0 else ''} & {TAGLAB[t]} & {c.spearman:.2f} [{c.spearman_lo:.2f}, {c.spearman_hi:.2f}] & {c.pearson:.2f} / {sm[t]['pearson_log']:.2f} & "
                  f"{sm[t]['partial_spearman_U_S_given_msp']:.2f} & {l.lr_stat:.1f} ({pstr(l.p)}), {l.z:+.2f} & {cv.loc['logit_msp','auc_a']:.3f} & "
                  f"{cv.loc['logit_msp+log_U','auc_a']:.3f} & {cv.loc['logit_msp+log_U+log_S','auc_a']:.3f} & {dl['diff']:+.4f} ({pstr(dl.p)}) \\\\\n")
        s += "\\addlinespace[2pt]\n"
    s += "\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    w("tab_inc", s)


# ------------------------------------------------------------------ T5 stability metrics + faithfulness
def t_xai():
    s = ("\\begin{table}[t]\n\\centering\n\\caption{Explanation-instability metrics (Combined-7153, RN18-s0, held-out pool): Spearman correlation with $U$ and with MSP, "
         "and AUROC for errors. Bottom: occlusion faithfulness on the test partition by $S_{\\mathrm{var}}$ quartile (drop in $p_{\\hat y}$ when the top-10\\% Grad-CAM pixels are "
         "replaced by a blurred copy, minus the drop for random patches of equal area).}\n\\label{tab:xai}\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
         "\\begin{tabular}{lccc}\n\\toprule\nMetric & $\\rho$ with $U$ & $\\rho$ with MSP & AUROC \\\\\n\\midrule\n")
    import pickle
    from scipy.stats import spearmanr
    d = pickle.load(open("results/combined/analysis/signals_resnet18_s0.pkl", "rb"))["raw"]
    pool = {k: np.concatenate([d["cal"][k], d["test"][k]]) for k in ["U", "msp", "S_var", "S_rho", "S_ssim", "S_iou", "S_com", "S_var_sum", "S_var_raw", "err"]}
    fd = csv("C", "failure_detection.csv")
    from sklearn.metrics import roc_auc_score
    for sc, lab in [("S_var", "$S_{\\mathrm{var}}$ (V1, min--max)"), ("S_var_raw", "$S_{\\mathrm{var}}$, raw maps"), ("S_var_sum", "$S_{\\mathrm{var}}$, unit-sum maps"),
                    ("S_rho", "$S_\\rho$ (Spearman)"), ("S_ssim", "$S_{\\mathrm{SSIM}}$"), ("S_iou", "$S_{\\mathrm{IoU}}$ (top-20\\%)"), ("S_com", "$S_{\\mathrm{CoM}}$")]:
        a = roc_auc_score(pool["err"], pool[sc])
        ru, rm = spearmanr(pool[sc], pool["U"])[0], spearmanr(pool[sc], pool["msp"])[0]
        NUM[f"xai_C_{sc}"] = dict(rho_U=ru, rho_msp=rm, auroc=a)
        s += f"{lab} & {ru:.2f} & {rm:.2f} & {a:.3f} \\\\\n"
    f = "results/combined/analysis/faithfulness_resnet18_s0.csv"
    if os.path.exists(f):
        fa = pd.read_csv(f); st = d["test"]["S_var"]; fa["S"] = st[fa.idx.values]
        fa["q"] = pd.qcut(fa.S, 4, labels=["Q1 (stable)", "Q2", "Q3", "Q4 (unstable)"])
        s += "\\midrule\n$S_{\\mathrm{var}}$ quartile & gap (mean) & $>0$ (\\%) & accuracy \\\\\n\\midrule\n"
        for q, g in fa.groupby("q", observed=True):
            s += f"{q} & {g['faith_gap_0.1'].mean():+.3f} & {100*(g['faith_gap_0.1']>0).mean():.0f} & {g.correct.mean():.3f} \\\\\n"
            NUM[f"faith_C_{q}"] = dict(gap=g['faith_gap_0.1'].mean(), pos=(g['faith_gap_0.1'] > 0).mean(), acc=g.correct.mean())
        rho = spearmanr(fa.S, fa["faith_gap_0.1"])[0]
        NUM["faith_C_overall"] = dict(gap10=fa["faith_gap_0.1"].mean(), gap5=fa["faith_gap_0.05"].mean(), gap20=fa["faith_gap_0.2"].mean(),
                                      pos10=(fa["faith_gap_0.1"] > 0).mean(), rho_S_gap=rho,
                                      rand_sp_mean=fa.rand_layer_cam_spearman.mean(), rand_sp_median=fa.rand_layer_cam_spearman.median(),
                                      gap_correct=fa[fa.correct == 1]["faith_gap_0.1"].mean(), gap_error=fa[fa.correct == 0]["faith_gap_0.1"].mean())
        s += f"\\midrule\nAll test images & {fa['faith_gap_0.1'].mean():+.3f} & {100*(fa['faith_gap_0.1']>0).mean():.0f} & $\\rho(S,\\text{{gap}})={rho:.2f}$ \\\\\n"
        s += f"Randomised last block & \\multicolumn{{3}}{{l}}{{CAM Spearman to trained: median {fa.rand_layer_cam_spearman.median():.2f}}} \\\\\n"
    s += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    w("tab_xai", s)


# ------------------------------------------------------------------ T6 perturbation families + U sensitivity
def t_pert():
    f = "results/combined/analysis/perturbation_families_resnet18_s0.csv"
    if not os.path.exists(f):
        return
    d = pd.read_csv(f)
    s = ("\\begin{table}[t]\n\\centering\n\\caption{Perturbation validity (Combined-7153, RN18-s0, fixed random subset of 500 test images, 5 draws per image). "
         "Flip: fraction of perturbed predictions differing from the clean prediction; CAM $\\rho$: Spearman similarity of the perturbed to the clean Grad-CAM.}\n"
         "\\label{tab:pert}\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{llcccc}\n\\toprule\nFamily & Magnitude & Acc. & Flip & mean $U$ & CAM $\\rho$ \\\\\n\\midrule\n")
    desc = {"noise": "$\\sigma$", "blur": "$\\sigma$ (px)", "brightness": "$\\pm\\Delta$", "contrast": "$\\pm$factor", "gamma": "$\\gamma=(1{+}m)^{\\pm1}$, $m$", "downsample": "scale"}
    s += f"none (clean) & -- & {d.clean_acc.iloc[0]:.3f} & 0 & 0 & 1 \\\\\n"
    NUM["pert_clean_acc"] = d.clean_acc.iloc[0]
    for fam, g in d.groupby("family", sort=False):
        for i, (_, r) in enumerate(g.iterrows()):
            s += f"{fam if i == 0 else ''} & {desc[fam]} {r.magnitude:g} & {r.acc:.3f} & {r.flip_rate:.3f} & {r.mean_U:.4f} & {r.cam_spearman_mean:.2f} \\\\\n"
            NUM[f"pert_{fam}_{r.magnitude:g}"] = r.to_dict()
        s += "\\addlinespace[1pt]\n"
    s += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    w("tab_pert", s)
    s = ("\\begin{table}[t]\n\\centering\n\\caption{Sensitivity of $U$ (Combined-7153, 500 test images): error-detection AUROC, mean $U$ and flip rate for "
         "different numbers of perturbations $T$, perturbation magnitudes, seeds, architecture, and the Version~1 code path (perturbation applied to the ImageNet-normalised tensor followed by clipping to [0,1]).}\n"
         "\\label{tab:sens}\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{llccc}\n\\toprule\nModel & Configuration & AUROC & mean $U$ & Flip \\\\\n\\midrule\n")
    for t in ["resnet18_s0", "efficientnet_b0_s0"]:
        p = f"results/combined/analysis/U_sensitivity_{t}.csv"
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        for i, (_, r) in enumerate(d.iterrows()):
            cfg = r.config.replace("_", "\\_").replace("sigma\\_eta", "$\\sigma_\\eta$").replace("sigma\\_max", "$\\sigma_{\\max}$").replace("V1\\_repo\\_normalised\\_space\\_clamp", "V1 code path (bug)")
            s += f"{TAGLAB[t] if i == 0 else ''} & {cfg} & {r.auroc:.3f} & {r.mean_U:.4f} & {r.flip_rate:.3f} \\\\\n"
            NUM[f"sens_{t}_{r.config}"] = r.to_dict()
        rk = pd.read_csv(f"results/combined/analysis/U_rank_agreement_{t}.csv", index_col=0)
        NUM[f"sens_rank_{t}"] = dict(T10_vs_T30=rk.loc["T=10", "T=30"], T5_vs_T30=rk.loc["T=5", "T=30"],
                                     seed2_vs_T10=rk.loc["T=10,seed=2", "T=10"], bug_vs_T10=rk.loc["V1_repo_normalised_space_clamp", "T=10"])
        s += "\\addlinespace[2pt]\n"
    s += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    w("tab_sens", s)


# ------------------------------------------------------------------ T7 risk control
def t_risk():
    s = ("\\begin{table*}[t]\n\\centering\n\\caption{Selective classification with a calibrated threshold (official calibration$\\rightarrow$test partitions). "
         "Cov.: test coverage; Risk: test selective risk with exact 95\\% CI; Viol.: fraction of 1,000 random half/half re-splits of the pool in which the "
         "empirical test risk exceeded $\\alpha$ (noisy upper estimate of the true violation probability; Section~\\ref{sec:res_risk}). LTT: $\\delta=0.1$.}\n"
         "\\label{tab:risk}\n\\footnotesize\n\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{llc ccc ccc ccc}\n\\toprule\n"
         " & & & \\multicolumn{3}{c}{V1 rule (correct-sample quantile)} & \\multicolumn{3}{c}{Plug-in} & \\multicolumn{3}{c}{LTT (proposed)} \\\\\n"
         "\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\\cmidrule(lr){10-12}\nData & Score & $\\alpha$ & Cov. & Risk [95\\% CI] & Viol. & Cov. & Risk [95\\% CI] & Viol. & Cov. & Risk [95\\% CI] & Viol. \\\\\n\\midrule\n")
    for k in ["C", "S"]:
        rc, sp = csv(k, "risk_control_single.csv"), csv(k, "risk_control_splits.csv")
        t = "resnet18_s0"
        for sc, lab in [("msp", "MSP"), ("J_eq_US", "$J$ (V1)")]:
            for i, a in enumerate([0.02, 0.05, 0.10]):
                row = f"{DS[k][1] if (sc == 'msp' and i == 0) else ''} & {lab if i == 0 else ''} & {a:.2f}"
                for m in ["v1_conformal", "plugin", "ltt"]:
                    r = rc[(rc.tag == t) & (rc.score == sc) & (rc.alpha == a) & (rc.method == m)].iloc[0]
                    v = sp[(sp.tag == t) & (sp.score == sc) & (sp.alpha == a) & (sp.method == m)]
                    vio = (v.risk > a).mean(); cvm = v.coverage.mean()
                    NUM[f"risk_{k}_{sc}_{a}_{m}"] = r.to_dict() | dict(viol=vio, split_cov=cvm, split_risk=v.risk.mean())
                    risk = f"{r.test_risk:.3f} [{r.risk_ci_lo:.3f}, {r.risk_ci_hi:.3f}]" if r.test_n_acc > 0 else "-- (abstain)"
                    s += "" ; row += f" & {r.test_coverage:.2f} & {risk} & {vio:.2f}"
                s += row + " \\\\\n"
            s += "\\addlinespace[2pt]\n"
    s += "\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    w("tab_risk", s)
    sim = pd.read_csv("results/simulation/sim_risk_control.csv")
    for _, r in sim.iterrows():
        NUM[f"sim_{r.scenario}_{r.n_cal}_{r.alpha}_{r.method}"] = r.to_dict()


def t_triage():
    for k in ["C", "S"]:
        wf = csv(k, "workflow.csv")
        if wf is None:
            continue
        d = wf[wf.tag == "resnet18_s0"]
        for a in [0.85, 0.90, 0.95, 0.98]:
            for b in [0.0, 1.0, 2.0]:
                for dd in [0.0, 0.1, 0.2, 0.3]:
                    for sc in ["msp", "J_eq_US", "random", "U", "S_var"]:
                        r = d[(d.reader_acc == a) & (d.beta == b) & (np.isclose(d.defer, dd)) & (d.score == sc)]
                        if len(r):
                            NUM[f"tri_{k}_{sc}_{a}_{b}_{dd}"] = r.iloc[0].errors_per_1000


def t_classwise():
    for k in ["C", "S"]:
        cw = csv(k, "classwise.csv")
        for _, r in cw[cw.tag == "resnet18_s0"].iterrows():
            NUM[f"cw_{k}_{int(r.cls)}"] = r.to_dict()


def t_ens():
    p = "results/sartaj/analysis/ensemble.csv"
    if os.path.exists(p):
        for _, r in pd.read_csv(p).iterrows():
            NUM[f"ens_{r.target}_{r.score}"] = r.to_dict()


if __name__ == "__main__":
    for f in [t_data, t_calib, t_fd, t_inc, t_xai, t_pert, t_risk, t_triage, t_classwise, t_ens]:
        try:
            f(); print("ok", f.__name__)
        except Exception as ex:
            import traceback; traceback.print_exc(); print("FAIL", f.__name__)
    for k in ["C", "S"]:
        NUM[f"summary_{k}"] = json.load(open(f"{DS[k][0]}/analysis/summary.json"))

    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.bool_):
            return bool(o)
        return str(o)
    json.dump(NUM, open("results/reports/numbers.json", "w"), indent=1, default=conv)
