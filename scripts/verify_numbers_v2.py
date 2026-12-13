"""Checks every number added to the text/captions in the v2 presentation pass against its source file.
python -I scripts/verify_numbers_v2.py   (prints only; writes results/reports/NUMBER_TRACE_V2.md)"""
import pickle, json, numpy as np, pandas as pd
rows = []
def chk(name, want, got, src):
    rows.append((name, want, got, "OK" if want == got else "MISMATCH", src))
def pool(a, t):
    r = pickle.load(open(f"{a}/signals_{t}.pkl", "rb"))["raw"]
    return {k: np.concatenate([r["cal"][k], r["test"][k]]) for k in ["y", "pred", "err", "msp"]}, r["test"]
for a, lab, ne, nc, nmp in [("results/combined/analysis", "C", 98, 37, 20), ("results/sartaj/analysis", "S", 92, 33, 12)]:
    d, _ = pool(a, "resnet18_s0"); m = (d["err"] == 1) & (1 - d["msp"] >= 0.9)
    chk(f"{lab} pool errors", ne, int(d["err"].sum()), a); chk(f"{lab} errors MSP>=0.9", nc, int(m.sum()), a)
    chk(f"{lab} mening->pit among them", nmp, int((m & (d["y"] == 1) & (d["pred"] == 3)).sum()), a)
_, t = pool("results/combined/analysis", "resnet18_s0")
mc = pd.read_csv("results/combined/data/manifest.csv"); g = mc[mc.partition == "test"].group.values
i = np.where((t["y"] == 1) & (t["pred"] == 3) & (1 - t["msp"] >= 0.9))[0]
chk("C test mening->pit MSP>=0.9 images", 15, len(i), "signals pkl"); chk("... duplicate groups", 7, len(set(g[i])), "manifest.csv")
d, _ = pool("results/combined/analysis", "resnet18_s0"); chk("C pool correct", 2007, int((d["err"] == 0).sum()), "pkl")
q = pd.read_csv("results/supplementary/decision_level.csv"); q["sig"] = (q.delta_ci_lo > 0) | (q.delta_ci_hi < 0)
C = q[q.dataset == "Combined-7153"]
lr = C[C.alt == "LR_MSP_U_S"]
chk("C LR extra errors range", (0, 2), (int(lr.delta_err_caught.min()), int(lr.delta_err_caught.max())), "decision_level.csv")
chk("C LR none significant", 0, int(lr.sig.sum()), "same")
chk("C LR Jaccard range", (0.82, 0.95), (round(lr.jaccard_deferred.min(), 2), round(lr.jaccard_deferred.max(), 2)), "same")
chk("C errors per model", (64, 98), (int(C.n_err.min()), int(C.n_err.max())), "same")
u = C[C.alt == "U"]; s = C[C.alt == "S_var"]
chk("C U fewer range", (7, 29), (int(-u.delta_err_caught.max()), int(-u.delta_err_caught.min())), "same")
chk("C S_var fewer range", (7, 19), (int(-s.delta_err_caught.max()), int(-s.delta_err_caught.min())), "same")
S = q[(q.dataset == "SARTAJ")]
x = S[(S.model == "resnet18_s1") & (S.alt == "LR_MSP_U_S")]
chk("S s1 LR range", (5, 7), (int(x.delta_err_caught.min()), int(x.delta_err_caught.max())), "same")
chk("S s1 LR significant only at 0.9", [0.9], list(x[x.sig].coverage), "same")
x = S[(S.model == "resnet18_s1") & (S.alt == "CF_MSP_U_S")]
chk("S s1 CF range", (7, 12), (int(x.delta_err_caught.min()), int(x.delta_err_caught.max())), "same")
chk("S s1 CF significant at all 3", 3, int(x.sig.sum()), "same")
x = S[(S.model == "resnet18_s2") & (S.alt == "LR_MSP_U_S")]
chk("S s2 LR min", -7, int(x.delta_err_caught.min()), "same")
ds = pd.read_csv("results/supplementary/duplicate_structure.csv")
chk("C notumor dup 91.5%", 91.5, round(100 * ds[(ds.dataset == "Combined-7153") & (ds.cls == "notumor")].frac_in_dup_group.iloc[0], 1), "duplicate_structure.csv")
r = json.load(open("manuscript/figures/replay_check.json"))["max_abs_logit_diff_replay_vs_cached"]
chk("replay max |logit diff| < 1e-5", True, r < 1e-5, "replay_check.json")
bad = [r for r in rows if r[3] != "OK"]
with open("results/reports/NUMBER_TRACE_V2.md", "w") as f:
    f.write(f"# Number trace for text added in the v2 presentation pass\n\n**{len(rows)-len(bad)}/{len(rows)} OK**\n\n| Claim | Text | Recomputed | Status | Source |\n|---|---|---|---|---|\n")
    for r_ in rows: f.write("| " + " | ".join(map(str, r_)) + " |\n")
print(f"{len(rows)-len(bad)}/{len(rows)} OK"); [print(b) for b in bad]
