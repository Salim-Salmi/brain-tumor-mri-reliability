"""Generate all manuscript figures from verified outputs in results/.

python -I scripts/make_figures.py
Writes PDF (vector) + PNG (300 dpi) to manuscript/figures/.
Palette: validated categorical order from the dataviz reference palette
(blue, orange, aqua, yellow, magenta, green, violet); grey for references.
Secondary encodings (marker / line style) are always used so that identity is not colour-only.
"""
import os, sys, pickle, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch, torch.nn.functional as F
from PIL import Image
from mri_reliability.metrics import risk_coverage

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#7a7a7a"
OUT = os.environ.get("MRI_FIG_OUT", "manuscript/figures"); AC = "results/combined/analysis"; AS = "results/sartaj/analysis"; A = AC
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
                     "grid.color": "#e3e3e3", "grid.linewidth": 0.5, "pdf.fonttype": 42})
COL = 3.45; DCOL = 7.16  # IEEE column widths (in)
def tags_in(a):
    return [t for t in ["resnet18_s0", "resnet18_s1", "resnet18_s2", "efficientnet_b0_s0"] if os.path.exists(f"{a}/signals_{t}.pkl")]
TAGS = tags_in(AC)
TAGLAB = {"resnet18_s0": "ResNet-18 s0", "resnet18_s1": "ResNet-18 s1", "resnet18_s2": "ResNet-18 s2",
          "efficientnet_b0_s0": "EffNet-B0"}
LAB = {"msp": "MSP", "msp_ts": "MSP (TS)", "entropy": "Entropy", "mc_mi": "MC-dropout MI", "mc_msp": "MC-dropout MSP",
       "U": "$U$ (pert. variance)", "U_flip": "$U_{flip}$", "tta_entropy": "Pert. entropy",
       "S_var": "$S_{var}$ (V1)", "S_rho": "$S_{\\rho}$", "S_ssim": "$S_{SSIM}$", "S_iou": "$S_{IoU}$",
       "S_com": "$S_{CoM}$", "J_eq_US": "$J$=½$\\tilde U$+½$\\tilde S$ (V1)", "LR_MSP_U": "LR(MSP,$U$)",
       "LR_MSP_U_S": "LR(MSP,$U$,$S$)", "LR_MSP_S": "LR(MSP,$S$)"}


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def load(tag, a=None):
    return pickle.load(open(f"{a or A}/signals_{tag}.pkl", "rb"))


def pool(d):
    r = d["raw"]; out = {}
    for k, v in r["cal"].items():
        if isinstance(v, np.ndarray) and len(v) == len(r["cal"]["y"]):
            out[k] = np.concatenate([v, r["test"][k]])
    return out


# ---------------------------------------------------------------- Fig: failure-detection forest plot
def fig_forest():
    fig, axes = plt.subplots(1, 2, figsize=(DCOL, 3.3), sharey=True)
    for ax, a, title in [(axes[0], AC, "Combined-7153"), (axes[1], AS, "SARTAJ")]:
        _forest(ax, a, title)
    axes[1].set_ylabel("")
    save(fig, "fig_auroc_forest")


def _forest(ax, a, title):
    fd = pd.read_csv(f"{a}/failure_detection.csv"); TAGS = tags_in(a)
    order = ["msp", "msp_ts", "entropy", "mc_mi", "U", "tta_entropy", "S_var", "S_rho", "S_ssim", "S_iou", "S_com",
             "J_eq_US", "LR_MSP_U", "LR_MSP_U_S"]
    mk = ["o", "s", "^", "D"]
    for j, t in enumerate(TAGS):
        d = fd[fd.tag == t].set_index("score")
        for i, s in enumerate(order):
            yv = i + (j - (len(TAGS) - 1) / 2) * 0.17
            ax.plot([d.loc[s, "auroc_lo"], d.loc[s, "auroc_hi"]], [yv, yv], color=C[j], lw=0.9)
            ax.plot(d.loc[s, "auroc"], yv, mk[j], color=C[j], ms=3.2, mec="white", mew=0.4,
                    label=TAGLAB[t] if i == 0 else None)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([LAB[s] for s in order]); ax.invert_yaxis()
    ax.axvline(0.5, color=GREY, ls=":", lw=0.7)
    for b in [3.5, 5.5, 10.5]:
        ax.axhline(b, color="#cfcfcf", lw=0.5)
    ax.set_xlabel("Error-detection AUROC (95% bootstrap CI)"); ax.grid(axis="x")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="none", ncol=1, handletextpad=0.3, fontsize=6)
    ax.set_title(title); ax.set_xlim(0.55, 0.95)


# ---------------------------------------------------------------- Fig: risk-coverage curves
def fig_riskcov():
    fig, axes = plt.subplots(1, 2, figsize=(DCOL, 2.3), sharey=True)
    for ax, (t, a, dn) in zip(axes, [("resnet18_s0", AC, "Combined-7153"), ("resnet18_s0", AS, "SARTAJ")]):
        p = pool(load(t, a)); e = p["err"]
        for i, (s, ls) in enumerate([("msp", "-"), ("U", "--"), ("S_var", "-."), ("J_eq_US", ":"), ("LR_MSP_U_S", (0, (5, 1)))]):
            cov, risk = risk_coverage(p[s], e)
            ax.plot(cov, risk, ls=ls, color=C[i], label=LAB[s])
        o = np.sort(e); ax.plot(np.arange(1, len(o) + 1) / len(o), np.cumsum(o) / np.arange(1, len(o) + 1),
                                color=GREY, lw=0.8, ls=":", label="Oracle")
        ax.axhline(e.mean(), color=GREY, lw=0.5)
        ax.set_title(f"{dn}, {TAGLAB[t]} (pool n={len(e)}, {e.sum()} errors)"); ax.set_xlabel("Coverage")
        ax.set_xlim(0.2, 1); ax.set_ylim(0, 0.14); ax.grid()
    axes[0].set_ylabel("Selective risk"); axes[1].legend(frameon=False, loc="upper left", ncol=2)
    save(fig, "fig_risk_coverage")


# ---------------------------------------------------------------- Fig: U vs S scatter
def fig_scatter():
    fig, axes = plt.subplots(1, 2, figsize=(DCOL, 2.4))
    for ax, (t, a, dn) in zip(axes, [("resnet18_s0", AC, "Combined-7153"), ("resnet18_s0", AS, "SARTAJ")]):
        cor = pd.read_csv(f"{a}/correlation.csv"); sm = json.load(open(f"{a}/summary.json"))
        p = pool(load(t, a)); e = p["err"].astype(bool)
        u, s = p["U"] + 1e-5, p["S_var"] + 1e-5
        ax.scatter(u[~e], s[~e], s=5, color=C[0], alpha=0.45, lw=0, marker="o", label="Correct")
        ax.scatter(u[e], s[e], s=12, color=C[1], alpha=0.9, lw=0.3, edgecolor="white", marker="^", label="Error")
        ax.set_xscale("log"); ax.set_yscale("log")
        r = cor[(cor.tag == t) & (cor.S == "S_var") & (cor.subset == "all")].iloc[0]
        ax.set_title(f"{dn}: Spearman {r.spearman:.2f} [{r.spearman_lo:.2f}, {r.spearman_hi:.2f}]\n"
                     f"partial Spearman given MSP {sm[t]['partial_spearman_U_S_given_msp']:.2f}")
        ax.set_xlabel("$U(x)$, perturbation variance (log)"); ax.set_ylabel("$S_{var}(x)$ (log)"); ax.grid()
    axes[0].legend(frameon=False, loc="upper left")
    save(fig, "fig_U_S_scatter")


# ---------------------------------------------------------------- Fig: risk control
def fig_riskcontrol():
    sim = pd.read_csv("results/simulation/sim_risk_control.csv")
    sp = pd.read_csv(f"{A}/risk_control_splits.csv")
    fig, axes = plt.subplots(1, 3, figsize=(DCOL, 2.6), gridspec_kw=dict(wspace=0.38))
    meth = [("v1_conformal", "V1 rule", "o", "-"), ("plugin", "Plug-in", "s", "--"), ("ltt", "LTT ($\\delta$=0.1)", "^", "-.")]
    ax = axes[0]; d = sim[(sim.n_cal == 500)]
    for i, (m, lab, mk, ls) in enumerate(meth):
        for k, (sc, mfc) in enumerate([("informative", C[i]), ("weak", "white")]):
            dd = d[(d.method == m) & (d.scenario == sc)]
            ax.plot(dd.alpha, dd.violation_rate, ls=ls, marker=mk, color=C[i], mfc=mfc, ms=4,
                    label=f"{lab}, {sc}")
    ax.axhline(0.1, color=GREY, ls=":", lw=0.8); ax.set_xlabel("Target $\\alpha$"); ax.set_ylabel("P(true selective risk > $\\alpha$)")
    ax.set_title("(a) Synthetic ($n_{cal}$=500)"); ax.grid()
    ax.legend(frameon=False, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
    ax = axes[1]; t = TAGS[0]; AL = 0.02; d = sp[(sp.tag == t) & (sp.score == "msp") & (sp.alpha == AL)]
    data = [d[d.method == m].risk.values for m, *_ in meth]
    ymax = 1.25 * max(np.quantile(x, 0.99) for x in data)
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color="black", lw=0.8))
    for b, c in zip(bp["boxes"], C[:3]):
        b.set_facecolor(c); b.set_alpha(0.55); b.set_linewidth(0.6)
    ax.axhline(AL, color=GREY, ls=":", lw=0.8)
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels([l for _, l, *_ in meth], fontsize=6)
    for i, x in enumerate(data):
        ax.text(i + 1, 0.95 * ymax, f"{(x > AL).mean():.2f}", ha="center", fontsize=6)
    ax.set_ylim(0, ymax); ax.set_ylabel("Test selective risk"); ax.set_title(f"(b) MRI, MSP, $\\alpha$={AL}\nfraction risk>$\\alpha$ above boxes")
    ax = axes[2]
    for i, (m, lab, mk, ls) in enumerate(meth):
        dd = sp[(sp.tag == t) & (sp.score == "msp") & (sp.method == m)].groupby("alpha").coverage.mean()
        ax.plot(dd.index, dd.values, ls=ls, marker=mk, color=C[i], ms=4, label=lab)
    ax.set_xlabel("Target $\\alpha$"); ax.set_ylabel("Mean test coverage"); ax.set_title("(c) MRI, MSP: mean coverage"); ax.grid()
    ax.legend(frameon=False, fontsize=6)
    save(fig, "fig_risk_control")


# ---------------------------------------------------------------- Fig: perturbation families
def fig_perturb():
    f = f"{AC}/perturbation_families_resnet18_s0.csv"
    if not os.path.exists(f):
        return
    d = pd.read_csv(f)
    fams = list(dict.fromkeys(d.family)); mks = ["o", "s", "^", "D", "v", "P"]
    fig, axes = plt.subplots(1, 3, figsize=(DCOL, 2.1))
    for i, fam in enumerate(fams):
        dd = d[d.family == fam]; x = np.arange(1, len(dd) + 1)
        for ax, col in zip(axes, ["acc", "flip_rate", "cam_spearman_mean"]):
            ax.plot(x, dd[col], marker=mks[i], color=C[i], ms=3.5, label=fam)
    axes[0].axhline(d.clean_acc.iloc[0], color=GREY, ls=":", lw=0.8)
    for ax, t in zip(axes, ["Accuracy under perturbation", "Prediction-flip rate", "Grad-CAM Spearman to clean map"]):
        ax.set_title(t); ax.set_xlabel("Magnitude level (1 = mildest)"); ax.set_xticks([1, 2, 3, 4]); ax.grid()
    axes[2].legend(frameon=False, fontsize=6, ncol=2)
    save(fig, "fig_perturbation_families")


# ---------------------------------------------------------------- Fig: triage simulation
def fig_triage():
    w = pd.read_csv(f"{A}/workflow.csv"); t = TAGS[0]
    fig, axes = plt.subplots(1, 3, figsize=(DCOL, 2.1), sharey=True)
    for ax, beta in zip(axes, [0.0, 1.0, 2.0]):
        for i, a in enumerate([0.85, 0.90, 0.95, 0.98]):
            d = w[(w.tag == t) & (w.beta == beta) & (w.reader_acc == a) & (w.score == "msp")]
            ax.plot(d.defer, d.errors_per_1000, color=C[i], marker="os^D"[i], ms=3, label=f"reader acc. {a:.2f}")
        d = w[(w.tag == t) & (w.beta == beta) & (w.reader_acc == 0.95) & (w.score == "random")]
        ax.plot(d.defer, d.errors_per_1000, color=GREY, ls="--", lw=0.9, label="random deferral (0.95)")
        ax.set_title(f"error correlation $\\beta$={beta:g}"); ax.set_xlabel("Fraction deferred (by MSP)"); ax.grid()
    axes[0].set_ylabel("Expected errors / 1000 cases"); axes[2].legend(frameon=False, fontsize=6)
    save(fig, "fig_triage")


# ---------------------------------------------------------------- Fig: reliability diagrams
def fig_reliability():
    t = TAGS[0]; r = load(t)["raw"]["test"]; y = r["y"]
    fig, axes = plt.subplots(1, 3, figsize=(DCOL, 2.1), sharey=True)
    for ax, (k, lab) in zip(axes, [("p", "Softmax"), ("p_ts", "Temperature-scaled"), ("p_mc", "MC dropout (mean)")]):
        P = r[k]; conf = P.max(1); acc = (P.argmax(1) == y)
        edges = np.linspace(0, 1, 16); idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, 14)
        cs = [(edges[b] + edges[b + 1]) / 2 for b in range(15)]
        av = [acc[idx == b].mean() if (idx == b).any() else np.nan for b in range(15)]
        nb = [(idx == b).sum() for b in range(15)]
        ax.bar(cs, av, width=1 / 15 * 0.9, color=C[0], alpha=0.8, label="Accuracy")
        ax.plot([0, 1], [0, 1], color=GREY, ls=":", lw=0.8)
        from mri_reliability.metrics import ece
        ax.set_title(f"{lab}: ECE={ece(P, y):.3f}"); ax.set_xlabel("Confidence"); ax.set_xlim(0, 1)
        for c_, n_ in zip(cs, nb):
            if n_:
                ax.text(c_, 0.02, str(n_), ha="center", fontsize=4.5, rotation=90, color="white" if n_ > 30 else "black")
    axes[0].set_ylabel("Accuracy")
    save(fig, "fig_reliability")


# ---------------------------------------------------------------- Fig: qualitative (real test images)
def fig_qualitative():
    t = "resnet18_s0"; d = load(t)["raw"]["test"]
    npz = np.load(f"results/combined/scores/{t}_test.npz"); cams = npz["cams"]
    x = torch.load(os.path.join(os.environ.get("MRI_CACHE_COMBINED", "data/cache/combined"), "test_224.pt"))
    names = ["glioma", "meningioma", "no tumor", "pituitary"]
    e = d["err"]; s = d["S_var"]; lo, hi = np.quantile(s, 0.2), np.quantile(s, 0.8)
    picks = []
    rng = np.random.default_rng(3)
    for lab, m in [("stable, correct", (e == 0) & (s <= lo)), ("unstable, correct", (e == 0) & (s >= hi)),
                   ("stable, error", (e == 1) & (s <= np.median(s))), ("unstable, error", (e == 1) & (s >= hi))]:
        idx = np.where(m)[0]
        picks.append((lab, int(rng.choice(idx)) if len(idx) else None))
    fig, axes = plt.subplots(4, 5, figsize=(DCOL, 5.9))
    for r_, (lab, i) in enumerate(picks):
        if i is None:
            continue
        img = x[i, 0].float().numpy() / 255
        axes[r_, 0].imshow(img, cmap="gray")
        axes[r_, 0].set_ylabel(lab, fontsize=7)
        axes[r_, 0].set_title(f"y={names[d['y'][i]]}, ŷ={names[d['pred'][i]]}\nMSP={1-d['msp'][i]:.2f}  U={d['U'][i]:.3f}  S={s[i]:.4f}", fontsize=5.5)
        for c_, tt in enumerate([0, 1, 2, 3]):
            cm = torch.from_numpy(cams[i, tt])[None, None]
            cm = F.interpolate(cm, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].numpy()
            cm = (cm - cm.min()) / (cm.max() - cm.min() + 1e-12)
            ax = axes[r_, c_ + 1]; ax.imshow(img, cmap="gray"); ax.imshow(cm, cmap="viridis", alpha=0.45, vmin=0, vmax=1)
            ax.set_title("clean" if tt == 0 else f"perturbed #{tt}", fontsize=6)
        for ax in axes[r_]:
            ax.set_xticks([]); ax.set_yticks([])
            for sp_ in ax.spines.values():
                sp_.set_visible(False)
    save(fig, "fig_qualitative")


# ---------------------------------------------------------------- Fig: data audit examples
def fig_dups():
    p = pd.read_csv("results/sartaj/data/neardup_pairs.csv"); R = os.environ.get("MRI_ROOT_SARTAJ", "data/raw/sartaj") + "/"
    sel = [("Pixel-identical, Training vs. Testing", p[(p.phash_dist == 0) & (p.path_i.str.startswith("Training")) & (p.path_j.str.startswith("Testing"))].iloc[0]),
           ("Adjacent slices (near-duplicate)", p[(p.path_i.str.contains("gg \\(112\\)")) & (p.path_j.str.contains("gg \\(113\\)"))].iloc[0]),
           ("Label conflict (same image, two classes)", p[(p.label_i != p.label_j) & (p.phash_dist == 0)].iloc[0])]
    fig, axes = plt.subplots(1, 6, figsize=(DCOL, 1.55))
    for k, (title, r) in enumerate(sel):
        for c_, col in enumerate(["path_i", "path_j"]):
            ax = axes[2 * k + c_]
            ax.imshow(Image.open(R + r[col]).convert("L"), cmap="gray"); ax.set_xticks([]); ax.set_yticks([])
            sp_, cl, fn = r[col].split("/")
            ax.set_xlabel(f"{sp_}/{cl.replace('_tumor','')}\n{fn}", fontsize=5)
        axes[2 * k].set_title(title, fontsize=6.5, loc="left")
    save(fig, "fig_duplicates")


if __name__ == "__main__":
    for f in [fig_forest, fig_riskcov, fig_scatter, fig_riskcontrol, fig_perturb, fig_triage, fig_reliability,
              fig_qualitative, fig_dups]:
        try:
            f(); print("ok", f.__name__)
        except Exception as ex:
            import traceback; traceback.print_exc(); print("FAIL", f.__name__, ex)
