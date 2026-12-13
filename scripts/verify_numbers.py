"""Automatic trace of the key numbers quoted in the manuscript text to their source files.
Each check recomputes the value from the output files and compares it with the value printed in
the text (after rounding). Writes results/reports/NUMBER_TRACE.md; exits non-zero if any check fails.

python -I scripts/verify_numbers.py
"""
import json, sys
import numpy as np, pandas as pd

C, S = "results/combined/analysis", "results/sartaj/analysis"
fdC, fdS = pd.read_csv(f"{C}/failure_detection.csv"), pd.read_csv(f"{S}/failure_detection.csv")
incC, incS = pd.read_csv(f"{C}/incremental.csv"), pd.read_csv(f"{S}/incremental.csv")
fdC["ds"], fdS["ds"], incC["ds"], incS["ds"] = "C", "S", "C", "S"
fd = pd.concat([fdC, fdS]); inc = pd.concat([incC, incS])
MODELS = [("C", t) for t in sorted(set(incC.tag))] + [("S", t) for t in sorted(set(incS.tag))]
corC, corS = pd.read_csv(f"{C}/correlation.csv"), pd.read_csv(f"{S}/correlation.csv"); cor = pd.concat([corC, corS])
smC, smS = json.load(open(f"{C}/summary.json")), json.load(open(f"{S}/summary.json"))
auC, auS = json.load(open("results/combined/data/data_audit.json")), json.load(open("results/sartaj/data/data_audit.json"))
rcC, rcS = pd.read_csv(f"{C}/risk_control_single.csv"), pd.read_csv(f"{S}/risk_control_single.csv")
spC = pd.read_csv(f"{C}/risk_control_splits.csv"); spS = pd.read_csv(f"{S}/risk_control_splits.csv")
sim = pd.read_csv("results/simulation/sim_risk_control.csv")
calC = pd.read_csv(f"{C}/calibration.csv")
pert = pd.read_csv(f"{C}/perturbation_families_resnet18_s0.csv")
sens = pd.read_csv(f"{C}/U_sensitivity_resnet18_s0.csv"); sensE = pd.read_csv(f"{C}/U_sensitivity_efficientnet_b0_s0.csv")
noise = pd.read_csv(f"{C}/noise_shortcut_resnet18_s0.csv")
wf = pd.read_csv(f"{C}/workflow.csv"); cw = pd.read_csv(f"{C}/classwise.csv")
ens = pd.read_csv(f"{S}/ensemble.csv"); ensc = json.load(open(f"{S}/ensemble_calibration.json"))

rows = []


def chk(claim, text_value, computed, nd, src):
    ok = abs(round(float(computed), nd) - float(text_value)) < 10 ** (-nd) / 2 + 1e-9
    rows.append((claim, text_value, f"{float(computed):.{nd + 2}f}", "OK" if ok else "MISMATCH", src))


def dl(a, b, m):
    ds, t = m
    return inc[(inc.kind == "delong") & (inc.a == a) & (inc.b == b) & (inc.tag == t) & (inc.ds == ds)]


g = lambda df, t, sc: df[(df.tag == t) & (df.score == sc)].iloc[0]
# data audit
chk("Combined: share of images in duplicate groups (63%)", 0.63, auC["images_in_dup_groups"] / auC["n_images"], 2, "results/combined/data/data_audit.json")
chk("SARTAJ: official test images with train near-dup (69%)", 0.69, auS["test_images_with_train_neardup"] / 394, 2, "results/sartaj/data/data_audit.json")
chk("Combined: extra pixel-identical copies (556)", 556, auC["exact_dup_pixels_extra_copies"], 0, "data_audit.json")
chk("Combined: duplicate groups (1,284)", 1284, auC["n_groups_size_gt1"], 0, "data_audit.json")
chk("Combined: label-conflict images (151)", 151, auC["images_in_label_conflict_groups"], 0, "data_audit.json")
chk("SARTAJ: cross-split pairs (469)", 469, auS["pairs_cross_official_split"], 0, "data_audit.json")
# accuracy / calibration
chk("RN18-s0 Combined test accuracy 0.949", 0.949, smC["resnet18_s0"]["acc"]["test"], 3, f"{C}/summary.json")
chk("RN18-s0 Combined softmax ECE 0.023", 0.023, calC[(calC.tag == "resnet18_s0") & (calC.part == "test") & (calC.dist == "softmax")].ece15.iloc[0], 3, f"{C}/calibration.csv")
chk("RN18-s0 Combined TS ECE 0.030", 0.030, calC[(calC.tag == "resnet18_s0") & (calC.part == "test") & (calC.dist == "temp_scaled")].ece15.iloc[0], 3, f"{C}/calibration.csv")
chk("Temperature RN18-s0 Combined 0.93", 0.93, smC["resnet18_s0"]["temperature"], 2, f"{C}/summary.json")
chk("EffB0 temperature 1.12", 1.12, smC["efficientnet_b0_s0"]["temperature"], 2, f"{C}/summary.json")
# failure detection
chk("MSP AUROC RN18-s0 Combined 0.872", 0.872, g(fdC, "resnet18_s0", "msp").auroc, 3, f"{C}/failure_detection.csv")
chk("U AUROC RN18-s0 Combined 0.798", 0.798, g(fdC, "resnet18_s0", "U").auroc, 3, f"{C}/failure_detection.csv")
chk("S_var AUROC RN18-s0 Combined 0.811", 0.811, g(fdC, "resnet18_s0", "S_var").auroc, 3, f"{C}/failure_detection.csv")
chk("J AUROC RN18-s0 Combined 0.813", 0.813, g(fdC, "resnet18_s0", "J_eq_US").auroc, 3, f"{C}/failure_detection.csv")
chk("MSP AUROC min over 6 models 0.810", 0.810, fd[fd.score == "msp"].auroc.min(), 3, "failure_detection.csv (both)")
chk("MSP AUROC max over 6 models 0.937", 0.937, fd[fd.score == "msp"].auroc.max(), 3, "failure_detection.csv (both)")
dU = [dl("U", "msp", t).iloc[0]["diff"] for t in MODELS]
chk("U - MSP min magnitude 0.055", 0.055, min(-x for x in dU), 3, "incremental.csv")
chk("U - MSP max magnitude 0.198", 0.198, max(-x for x in dU), 3, "incremental.csv")
dJ = [dl("J_eq_US", "msp", t).iloc[0]["diff"] for t in MODELS]
chk("J - MSP min magnitude 0.032", 0.032, min(-x for x in dJ), 3, "incremental.csv")
chk("J - MSP max magnitude 0.166", 0.166, max(-x for x in dJ), 3, "incremental.csv")
chk("#models with Holm-significant U<MSP (5)", 5, sum((dl("U", "msp", t).iloc[0].p_holm < 0.05) for t in MODELS), 0, "incremental.csv")
lrt = inc[(inc.kind == "lrt") & (inc.a == "logit_msp+log_U") & (inc.b == "log_S")]
chk("#models LRT for S significant (5)", 5, (lrt.p < 0.05).sum(), 0, "incremental.csv")
chk("LRT chi2 RN18-s0 Combined 18.7", 18.7, lrt[lrt.tag == "resnet18_s0"].lr_stat.iloc[0], 1, f"{C}/incremental.csv")
chk("LRT chi2 min 6.4", 6.4, lrt.lr_stat[lrt.p < 0.05].min(), 1, "incremental.csv")
chk("LRT chi2 max 53.5", 53.5, lrt.lr_stat.max(), 1, "incremental.csv")
cv = inc[inc.kind == "cv_auroc"]
gain = lambda ds: [cv[(cv.ds == ds) & (cv.tag == t) & (cv.a == "logit_msp+log_U+log_S")].auc_a.iloc[0] - cv[(cv.ds == ds) & (cv.tag == t) & (cv.a == "logit_msp")].auc_a.iloc[0] for d_, t in MODELS if d_ == ds]
gainC, gainS = gain("C"), gain("S")
chk("CV gain over MSP Combined min 0.006", 0.006, min(gainC), 3, "incremental.csv"); chk("CV gain Combined max 0.017", 0.017, max(gainC), 3, "incremental.csv")
chk("CV gain over MSP SARTAJ min 0.008", 0.008, min(gainS), 3, "incremental.csv"); chk("CV gain SARTAJ max 0.050", 0.050, max(gainS), 3, "incremental.csv")
fus = [dl("LR_MSP_U_S", "msp", t).iloc[0]["diff"] for t in MODELS]
chk("Fusion - MSP min -0.023", -0.023, min(fus), 3, "incremental.csv"); chk("Fusion - MSP max +0.033", 0.033, max(fus), 3, "incremental.csv")
sp_all = cor[(cor.S == "S_var") & (cor.subset == "all")]
chk("Spearman(U,S) min 0.50", 0.50, sp_all.spearman.min(), 2, "correlation.csv"); chk("Spearman(U,S) max 0.70", 0.70, sp_all.spearman.max(), 2, "correlation.csv")
chk("Spearman(U,S) RN18-s0 Combined 0.68", 0.68, sp_all[sp_all.tag == "resnet18_s0"].spearman.iloc[0], 2, f"{C}/correlation.csv")
chk("Partial Spearman RN18-s0 Combined 0.61", 0.61, smC["resnet18_s0"]["partial_spearman_U_S_given_msp"], 2, f"{C}/summary.json")
chk("Ensemble pool accuracy 0.910", 0.910, ensc["acc_ens"], 3, f"{S}/ensemble_calibration.json")
chk("Ensemble MSP AUROC own errors 0.826", 0.826, ens[(ens.target == "ensemble_errors") & (ens.score == "ens_msp")].auroc.iloc[0], 3, f"{S}/ensemble.csv")
# perturbation
r = pert[(pert.family == "noise") & (pert.magnitude == 0.01)].iloc[0]
chk("Noise 0.01 accuracy 0.878", 0.878, r.acc, 3, f"{C}/perturbation_families_resnet18_s0.csv"); chk("Noise 0.01 flip 9.1%", 0.091, r.flip_rate, 3, "same")
chk("Noise 0.05 accuracy 0.558", 0.558, pert[(pert.family == "noise") & (pert.magnitude == 0.05)].acc.iloc[0], 3, "same")
fg = noise[(noise.sigma == 0.01) & (noise.region == "foreground")].iloc[0]; bg = noise[(noise.sigma == 0.01) & (noise.region == "background")].iloc[0]
chk("Foreground noise flip 8.0%", 0.080, fg.flip_rate, 3, f"{C}/noise_shortcut_resnet18_s0.csv"); chk("Background noise flip 1.7%", 0.017, bg.flip_rate, 3, "same")
ft = eval(fg.flips_to) if isinstance(fg.flips_to, str) else fg.flips_to
chk("Foreground flips to pituitary (195)", 195, ft["pituitary"], 0, "same"); chk("Foreground flips total (200)", 200, sum(ft.values()), 0, "same")
chk("V1 code path AUROC 0.427", 0.427, sens[sens.config == "V1_repo_normalised_space_clamp"].auroc.iloc[0], 3, f"{C}/U_sensitivity_resnet18_s0.csv")
chk("sigma_eta=0.1 AUROC 0.501", 0.501, sens[sens.config == "sigma_eta=0.1"].auroc.iloc[0], 3, "same")
chk("EffB0 default AUROC 0.906", 0.906, sensE[sensE.config == "T=10"].auroc.iloc[0], 3, f"{C}/U_sensitivity_efficientnet_b0_s0.csv")
# risk control
v1 = rcC[(rcC.tag == "resnet18_s0") & (rcC.score == "msp") & (rcC.alpha == 0.02) & (rcC.method == "v1_conformal")].iloc[0]
lt = rcC[(rcC.tag == "resnet18_s0") & (rcC.score == "msp") & (rcC.alpha == 0.02) & (rcC.method == "ltt")].iloc[0]
chk("V1 rule alpha=.02 test risk 0.031", 0.031, v1.test_risk, 3, f"{C}/risk_control_single.csv"); chk("V1 rule coverage 0.96", 0.96, v1.test_coverage, 2, "same")
chk("LTT alpha=.02 coverage 0.83", 0.83, lt.test_coverage, 2, "same"); chk("LTT alpha=.02 risk 0.017", 0.017, lt.test_risk, 3, "same")
d = spC[(spC.tag == "resnet18_s0") & (spC.score == "msp") & (spC.alpha == 0.02)]
chk("V1 re-split violation 99.9%", 0.999, (d[d.method == "v1_conformal"].risk > 0.02).mean(), 3, f"{C}/risk_control_splits.csv")
chk("LTT re-split violation 9.1%", 0.091, (d[d.method == "ltt"].risk > 0.02).mean(), 3, "same")
chk("LTT re-split mean coverage 37%", 0.37, d[d.method == "ltt"].coverage.mean(), 2, "same")
spC["ds"], spS["ds"] = "C", "S"; allsp = pd.concat([spC, spS]); allsp = allsp[allsp.method == "ltt"].assign(viol=lambda x: x.risk > x.alpha); v = allsp.groupby(["ds", "tag", "score", "alpha"]).viol.mean()
chk("LTT re-split violation max 15.1%", 0.151, v.max(), 3, "risk_control_splits.csv (both)")
chk("Sim LTT max true violation 8.0%", 0.080, sim[sim.method == "ltt"].violation_rate.max(), 3, "results/simulation/sim_risk_control.csv")
lS = rcS[(rcS.tag == "resnet18_s0") & (rcS.score == "msp") & (rcS.alpha == 0.05) & (rcS.method == "ltt")].iloc[0]
chk("SARTAJ LTT alpha=.05 coverage 0.88", 0.88, lS.test_coverage, 2, f"{S}/risk_control_single.csv"); chk("SARTAJ LTT alpha=.05 risk 0.074", 0.074, lS.test_risk, 3, "same")
# triage
q = lambda a, b, dd, sc: wf[(wf.tag == "resnet18_s0") & (wf.reader_acc == a) & (wf.beta == b) & np.isclose(wf.defer, dd) & (wf.score == sc)].errors_per_1000.iloc[0]
chk("Triage no deferral 46.6", 46.6, q(0.95, 0, 0, "msp"), 1, f"{C}/workflow.csv"); chk("Triage 0.95/b0/20% 19.0", 19.0, q(0.95, 0, 0.2, "msp"), 1, "same")
chk("Triage 0.95/b1/20% 48.4", 48.4, q(0.95, 1, 0.2, "msp"), 1, "same"); chk("Triage random 0.95/b1/20% 45.1", 45.1, q(0.95, 1, 0.2, "random"), 1, "same")
chk("Triage 0.98/b0/20% 13.0", 13.0, q(0.98, 0, 0.2, "msp"), 1, "same"); chk("Triage 0.95/b2/20% 57.3", 57.3, q(0.95, 2, 0.2, "msp"), 1, "same")
# class-wise
m = cw[(cw.tag == "resnet18_s0") & (cw.cls == 1)].iloc[0]
chk("Meningioma pool errors (57)", 57, m.n_err, 0, f"{C}/classwise.csv"); chk("Meningioma error rate 11.0%", 0.110, m.err_rate, 3, "same")

bad = [r for r in rows if r[3] != "OK"]
with open("results/reports/NUMBER_TRACE.md", "w") as f:
    f.write("# NUMBER TRACE\n\nAutomatically generated by `scripts/verify_numbers.py`. Each manuscript value is recomputed from the listed file.\n"
            "All tables are generated directly from the same files by `scripts/make_tables.py` (full values in `results/reports/numbers.json`).\n\n")
    f.write(f"**{len(rows) - len(bad)}/{len(rows)} checks OK.**\n\n| Claim in manuscript | Text value | Recomputed | Status | Source |\n|---|---|---|---|---|\n")
    for r_ in rows:
        f.write(f"| {r_[0]} | {r_[1]} | {r_[2]} | {r_[3]} | `{r_[4]}` |\n")
print(f"{len(rows) - len(bad)}/{len(rows)} OK")
for b in bad:
    print("MISMATCH", b)
sys.exit(1 if bad else 0)
