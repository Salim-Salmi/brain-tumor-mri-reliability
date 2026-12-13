"""Additional manuscript figures (v2 presentation pass), built ONLY from cached outputs.

Inputs (all pre-existing, read-only):
  results*/analysis/signals_*.pkl, results*/scores/*_test.npz (cached logits, perturbed logits, Grad-CAMs),
  results*/analysis/failure_detection.csv, results*/data/manifest.csv,
  results/supplementary/{decision_level,duplicate_structure}.csv,
  $MRI_CACHE_SARTAJ/test_224.pt and $MRI_CACHE_COMBINED/test_224.pt (cached 224x224 test images).
No model is trained and no score is recomputed. The only re-generated quantity is the perturbed
*input image* shown in fig_qualitative_v2, obtained by replaying the seeded perturbation RNG of
scripts/score.py (seed 1000+s, batch size 4, T=10). Its fidelity is checked against the cached
perturbed logits by verify_replay() (forward pass of the displayed images only).

python -I scripts/make_figures_v2.py   -> writes PDF+PNG to manuscript/figures/
"""
import os, sys, pickle, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import torch, torch.nn.functional as F

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#7a7a7a"
OUT = os.environ.get("MRI_FIG_OUT", "manuscript/figures"); AC = "results/combined/analysis"; AS = "results/sartaj/analysis"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
                     "grid.color": "#e3e3e3", "grid.linewidth": 0.5, "pdf.fonttype": 42, "axes.axisbelow": True})
DCOL = 7.16; COL = 3.45
NAMES = ["glioma", "meningioma", "no tumor", "pituitary"]
CAMMAP = "inferno"


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig); print("ok", name)


def load(tag, a=AC):
    return pickle.load(open(f"{a}/signals_{tag}.pkl", "rb"))


def pool(d):
    r = d["raw"]; out = {}
    for k, v in r["cal"].items():
        if isinstance(v, np.ndarray) and len(v) == len(r["cal"]["y"]):
            out[k] = np.concatenate([v, r["test"][k]])
    return out


def cam_up(c):
    c = F.interpolate(torch.from_numpy(np.asarray(c, np.float32))[None, None], size=(224, 224),
                      mode="bilinear", align_corners=False)[0, 0].numpy()
    return (c - c.min()) / (c.max() - c.min() + 1e-12)


def clean_ax(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def softmax(z):
    z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)


XC = torch.load(os.path.join(os.environ.get("MRI_CACHE_COMBINED", "data/cache/combined"), "test_224.pt"))          # Combined-7153 test images
XS = torch.load(os.path.join(os.environ.get("MRI_CACHE_SARTAJ", "data/cache/sartaj"), "test_224.pt"))                   # SARTAJ test images
DC = load("resnet18_s0")["raw"]["test"]
NPZ = np.load("results/combined/scores/resnet18_s0_test.npz")
assert np.array_equal(DC["y"], NPZ["y"]) and len(DC["y"]) == XC.shape[0]


# ---------------------------------------------------------------- dataset overview
def fig_dataset_overview():
    mc = pd.read_csv("results/combined/data/manifest.csv"); ms = pd.read_csv("results/sartaj/data/manifest.csv")
    ys = ms[ms.partition == "test"].label.values; assert len(ys) == XS.shape[0]
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(DCOL, 4.6))
    gs = GridSpec(4, 8, figure=fig, height_ratios=[1, 1, 0.3, 1.35], hspace=0.1, wspace=0.06)
    for r_, (X, y, lab) in enumerate([(XC, DC["y"], "Combined-7153"), (XS, ys, "SARTAJ")]):
        for c in range(4):
            idx = rng.choice(np.where(y == c)[0], 2, replace=False)
            for k, i in enumerate(idx):
                ax = fig.add_subplot(gs[r_, 2 * c + k]); ax.imshow(X[i, 0].numpy(), cmap="gray"); clean_ax(ax)
                if r_ == 0 and k == 0:
                    ax.set_title(NAMES[c], loc="left", fontsize=8)
                if c == 0 and k == 0:
                    ax.set_ylabel(lab, fontsize=7.5)
    # (b) class counts per partition
    ax = fig.add_subplot(gs[3, 0:4])
    parts = ["train", "val", "cal", "test"]; w = 0.2
    ct = pd.crosstab(mc.cls, mc.partition).reindex(columns=parts)
    clsorder = ["glioma", "meningioma", "notumor", "pituitary"]
    for j, p in enumerate(parts):
        v = ct.loc[clsorder, p].values
        ax.bar(np.arange(4) + (j - 1.5) * w, v, w * 0.92, color=C[j], label=p)
    ax.set_xticks(range(4)); ax.set_xticklabels(NAMES); ax.set_ylabel("Images")
    ax.set_title("(b) Combined-7153: class counts per partition", loc="left")
    ax.legend(ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.02), handlelength=1); ax.set_ylim(0, ct.values.max() * 1.25)
    ax.grid(axis="y")
    # (c) duplicate structure
    ax = fig.add_subplot(gs[3, 5:8])
    ds = pd.read_csv("results/supplementary/duplicate_structure.csv")
    for j, (dname, cl) in enumerate([("Combined-7153", clsorder),
                                     ("SARTAJ", ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"])]):
        sub = ds[ds.dataset == dname].set_index("cls").loc[cl]
        x = np.arange(4) + (j - 0.5) * 0.36
        ax.bar(x, 100 * sub.frac_in_dup_group.values, 0.33, color=C[j], label=dname,
               hatch=None if j == 0 else "////", edgecolor="white", linewidth=0.3)
        for xx, v, g in zip(x, sub.frac_in_dup_group.values, sub.median_group_size_if_dup.values):
            ax.text(xx, 100 * v + 1.5, f"{int(g)}", ha="center", fontsize=5.5, color="#333")
    ax.set_xticks(range(4)); ax.set_xticklabels(["glioma", "mening.", "no tumor", "pituitary"]); ax.set_ylim(0, 108)
    ax.set_ylabel("% of images in a\nnear-duplicate group"); ax.grid(axis="y")
    ax.set_title("(c) Duplicate-group membership by class", loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=6.5)
    fig.text(0.125, 0.92, "(a) Representative test images (random, fixed seed)", fontsize=8)
    save(fig, "fig_dataset_overview")


# ---------------------------------------------------------------- correct / incorrect examples with Grad-CAM
def fig_examples():
    d = DC; cams = NPZ["cams"]; conf = 1 - d["msp"]; rng = np.random.default_rng(11)
    fig, axes = plt.subplots(2, 8, figsize=(DCOL, 2.35), gridspec_kw={"wspace": 0.04, "hspace": 0.55})
    for r_, (lab, want_err) in enumerate([("Correct", 0), ("Misclassified", 1)]):
        for c in range(4):
            idx = np.where((d["y"] == c) & (d["err"] == want_err))[0]
            i = int(rng.choice(idx))
            img = XC[i, 0].numpy() / 255
            a0, a1 = axes[r_, 2 * c], axes[r_, 2 * c + 1]
            a0.imshow(img, cmap="gray"); a1.imshow(img, cmap="gray")
            a1.imshow(cam_up(cams[i, 0]), cmap=CAMMAP, alpha=0.5, vmin=0, vmax=1)
            clean_ax(a0); clean_ax(a1)
            col = "#1a1a1a" if want_err == 0 else C[7]
            a0.set_title(f"true: {NAMES[c]}\npred: {NAMES[d['pred'][i]]}  (p={conf[i]:.2f})", fontsize=6.3,
                         loc="left", color=col)
        axes[r_, 0].set_ylabel(lab, fontsize=7.5)
    save(fig, "fig_examples")


# ---------------------------------------------------------------- perturbation replay (exact RNG of score.py)
from mri_reliability.common import perturb


def replay_perturbed(indices, x_all, seed=0, T=10, bs=4, sigma=(0.02, 1.0)):
    """Replay the torch.Generator stream of score.py for the test partition and return the
    perturbed copies (T, 1, 224, 224) of the requested images."""
    gen = torch.Generator().manual_seed(1000 + seed); want = set(indices); out = {}
    N = x_all.shape[0]
    for i in range(0, N, bs):
        xb = x_all[i:i + bs].float() / 255; b = xb.shape[0]
        hit = [j for j in range(i, i + b) if j in want]
        copies = []
        for _ in range(T):
            if hit:
                copies.append(perturb(xb, "default", sigma, gen))
            else:  # consume exactly the same random numbers without computing the blur
                torch.randn(xb.shape, generator=gen); torch.rand(b, generator=gen)
        for j in hit:
            out[j] = torch.stack([cp[j - i] for cp in copies])
        if len(out) == len(want) and i > max(want):
            break
    return out


def verify_replay(pert, tag="resnet18_s0"):
    os.environ.setdefault("MRI_RESULTS", "results/combined")
    from mri_reliability.common import build_model, to_input
    m = build_model("resnet18", drop_rate=0.2, pretrained=False)
    m.load_state_dict(torch.load(f"results/combined/models/{tag}.pt", map_location="cpu")); m.eval()
    worst = 0.0
    with torch.no_grad():
        for i, xp in pert.items():
            lg = m(to_input(xp)).numpy()
            worst = max(worst, float(np.abs(lg - NPZ["pert_logits"][i]).max()))
    return worst


def qual_picks():
    """Same selection rule and seed as the round-1 qualitative figure."""
    d = DC; e = d["err"]; s = d["S_var"]; lo, hi = np.quantile(s, 0.2), np.quantile(s, 0.8)
    rng = np.random.default_rng(3); picks = []
    for lab, m in [("stable, correct", (e == 0) & (s <= lo)), ("unstable, correct", (e == 0) & (s >= hi)),
                   ("stable, misclassified", (e == 1) & (s <= np.median(s))),
                   ("unstable, misclassified", (e == 1) & (s >= hi))]:
        picks.append((lab, int(rng.choice(np.where(m)[0]))))
    return picks


def fig_qualitative_v2():
    d = DC; cams = NPZ["cams"]; P = softmax(NPZ["pert_logits"]); conf = 1 - d["msp"]
    picks = qual_picks(); pert = replay_perturbed([i for _, i in picks], XC)
    err = verify_replay(pert)
    json.dump({"max_abs_logit_diff_replay_vs_cached": err}, open(f"{OUT}/replay_check.json", "w"))
    print("replay max |logit diff|:", err); assert err < 1e-2, "perturbation replay does not match cached logits"
    show = [1, 2, 3]   # perturbed copies #1-#3 (no cherry-picking; same columns as round 1)
    fig, axes = plt.subplots(4, 7, figsize=(DCOL, 4.95), gridspec_kw={"wspace": 0.05, "hspace": 0.3,
                                                                      "width_ratios": [1.25, 1, 1, 1, 1, 1, 1]})
    heads = ["", "Input", "Perturbed #1", "Grad-CAM\nclean", "Grad-CAM\npert. #1", "Grad-CAM\npert. #2", "Grad-CAM\npert. #3"]
    def tag(ax, k, i):
        pk = int(P[i, k - 1].argmax()); fl = pk != d["pred"][i]
        ax.text(0.03, 0.04, f"{'→ ' if fl else ''}{NAMES[pk]} {P[i, k - 1].max():.2f}", transform=ax.transAxes,
                fontsize=5.0, color="white", va="bottom",
                bbox=dict(boxstyle="square,pad=0.12", fc=C[7] if fl else "#000000", ec="none", alpha=0.75))
    for r_, (lab, i) in enumerate(picks):
        img = XC[i, 0].numpy() / 255; flips = int((P[i].argmax(1) != d["pred"][i]).sum())
        t = axes[r_, 0]; t.axis("off")
        t.text(0.0, 0.92, lab.replace(", ", ",\n"), fontsize=7.2, weight="bold", va="top", transform=t.transAxes)
        t.text(0.0, 0.52, f"true: {NAMES[d['y'][i]]}\npred: {NAMES[d['pred'][i]]}\n"
                          f"MSP {conf[i]:.2f}\n$U$ {d['U'][i]:.3f}\n$S_{{var}}$ {d['S_var'][i]:.4f}\n"
                          f"flips {flips}/10", fontsize=6.2, va="top", linespacing=1.25, transform=t.transAxes,
               color=C[7] if d["err"][i] else "#1a1a1a")
        axes[r_, 1].imshow(img, cmap="gray", vmin=0, vmax=1)
        axes[r_, 2].imshow(pert[i][0, 0].numpy(), cmap="gray", vmin=0, vmax=1); tag(axes[r_, 2], 1, i)
        axes[r_, 3].imshow(img, cmap="gray"); axes[r_, 3].imshow(cam_up(cams[i, 0]), cmap=CAMMAP, alpha=0.5, vmin=0, vmax=1)
        for c_, k in enumerate(show):
            ax = axes[r_, 4 + c_]; ax.imshow(img, cmap="gray")
            ax.imshow(cam_up(cams[i, k]), cmap=CAMMAP, alpha=0.5, vmin=0, vmax=1); tag(ax, k, i)
        for ax in axes[r_, 1:]:
            clean_ax(ax)
    for c_, h in enumerate(heads):
        axes[0, c_].set_title(h, fontsize=6.8)
    cax = fig.add_axes([0.915, 0.35, 0.008, 0.3])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=CAMMAP), cax=cax); cb.set_label("Grad-CAM (min–max)", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    save(fig, "fig_qualitative_v2")


# ---------------------------------------------------------------- signal distributions
def fig_signals():
    d = pool(load("resnet18_s0")); e = d["err"] == 1; conf = 1 - d["msp"]
    fd = pd.read_csv(f"{AC}/failure_detection.csv"); fd = fd[fd.tag == "resnet18_s0"].set_index("score")
    fig, axes = plt.subplots(1, 4, figsize=(DCOL, 2.0), gridspec_kw={"wspace": 0.5})
    specs = [("msp", 1 - conf, "1 − MSP (log)", True), ("U", d["U"], "$U$ (log)", True),
             ("S_var", d["S_var"], "$S_{var}$ (log)", True)]
    for ax, (k, v, xl, lg) in zip(axes[:3], specs):
        v = np.clip(v, 1e-6, None); bins = np.logspace(np.log10(v.min()), np.log10(v.max()), 30)
        wc = np.full((~e).sum(), 100 / (~e).sum()); we = np.full(e.sum(), 100 / e.sum())
        ax.hist(v[~e], bins=bins, weights=wc, histtype="stepfilled", color=C[0], alpha=0.35, label=f"correct ({(~e).sum()})")
        ax.hist(v[~e], bins=bins, weights=wc, histtype="step", color=C[0], lw=1)
        ax.hist(v[e], bins=bins, weights=we, histtype="step", color=C[1], lw=1.4, ls="--", label=f"error ({e.sum()})")
        ax.grid(axis="y")
        ax.set_xscale("log"); ax.set_xlabel(xl)
        r = fd.loc[k]; ax.set_title(f"AUROC {r.auroc:.3f} [{r.auroc_lo:.3f}, {r.auroc_hi:.3f}]", fontsize=6.6)
    axes[0].set_ylabel("% of group per bin"); axes[1].legend(frameon=False, fontsize=6, loc="upper right")
    # (d) error rate by confidence quintile, split by S_var (pool median)
    ax = axes[3]; q = pd.qcut(conf, 5, labels=False, duplicates="drop"); hiS = d["S_var"] > np.median(d["S_var"])
    nq = int(q.max()) + 1; xs = np.arange(nq)
    for j, (m, lab) in enumerate([(~hiS, "$S_{var}$ ≤ median"), (hiS, "$S_{var}$ > median")]):
        rate = [100 * e[(q == b) & m].mean() if ((q == b) & m).any() else np.nan for b in xs]
        ax.bar(xs + (j - 0.5) * 0.38, rate, 0.36, color=C[j * 2], label=lab, hatch=None if j == 0 else "////",
               edgecolor="white", linewidth=0.3)
    ax.set_xticks(xs); ax.set_xticklabels([f"Q{b + 1}" for b in xs]); ax.set_xlabel("MSP quintile (Q1 = least confident)")
    ax.set_ylabel("Error rate (%)"); ax.set_ylim(0, 31); ax.legend(frameon=False, fontsize=5.8, loc="upper right"); ax.grid(axis="y")
    ax.set_title("Error rate by confidence stratum", fontsize=6.6)
    for ax, t in zip(axes, "abcd"):
        ax.text(-0.02, 1.13, f"({t})", transform=ax.transAxes, fontsize=8, va="bottom", ha="right")
    save(fig, "fig_signals")


# ---------------------------------------------------------------- decision-level comparison
def fig_decision():
    q = pd.read_csv("results/supplementary/decision_level.csv")
    models = [("Combined-7153", "resnet18_s0", "C · RN18-s0"), ("Combined-7153", "resnet18_s1", "C · RN18-s1"),
              ("Combined-7153", "efficientnet_b0_s0", "C · EffNet-B0"), ("SARTAJ", "resnet18_s0", "S · RN18-s0"),
              ("SARTAJ", "resnet18_s1", "S · RN18-s1"), ("SARTAJ", "resnet18_s2", "S · RN18-s2")]
    alts = [("LR_MSP_U_S", "LR(MSP,$U$,$S$)", "o"), ("CF_MSP_U_S", "cross-fitted LR", "s"),
            ("U", "$U$", "^"), ("S_var", "$S_{var}$", "D")]
    covs = sorted(q.coverage.unique())
    fig, axes = plt.subplots(1, len(covs), figsize=(DCOL, 2.45), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, cv in zip(axes, covs):
        for j, (a, lab, mk) in enumerate(alts):
            for r_, (ds, t, _) in enumerate(models):
                row = q[(q.dataset == ds) & (q.model == t) & (q.coverage == cv) & (q.alt == a)]
                if row.empty:
                    continue
                row = row.iloc[0]; y = r_ + (j - 1.5) * 0.17
                sig = row.delta_ci_lo > 0 or row.delta_ci_hi < 0
                ax.plot([row.delta_ci_lo, row.delta_ci_hi], [y, y], color=C[j], lw=1)
                ax.plot(row.delta_per_1000, y, mk, ms=3.6, color=C[j], mfc=C[j] if sig else "white", mew=0.9,
                        label=lab if r_ == 0 else None)
        ax.axvline(0, color="#333", lw=0.7); ax.grid(axis="x")
        ax.set_title(f"coverage {cv:.0%}", fontsize=7.5)
    axes[0].set_yticks(range(len(models))); axes[0].set_yticklabels([m[2] for m in models]); axes[0].invert_yaxis()
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=C[j], marker=mk, ms=4, lw=1, label=lab) for j, (_, lab, mk) in enumerate(alts)]
    h += [Line2D([], [], color=GREY, marker="o", ms=4, lw=0, mfc="white", label="open: 95% CI includes 0")]
    fig.supxlabel("Δ errors deferred vs. MSP, per 1000 cases (paired bootstrap 95% CI)", fontsize=7.5, y=-0.04)
    fig.legend(handles=h, frameon=False, fontsize=6.5, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.17))
    save(fig, "fig_decision_level")


# ---------------------------------------------------------------- confident errors
def fig_confident_errors():
    SH = ["glioma", "mening.", "no tumor", "pituit."]
    from matplotlib.gridspec import GridSpecFromSubplotSpec as SGS
    fig = plt.figure(figsize=(DCOL, 3.3))
    outer = GridSpec(1, 2, figure=fig, width_ratios=[1.25, 4.3], wspace=0.22)
    gl = SGS(2, 1, subplot_spec=outer[0], hspace=0.85); gr = SGS(2, 4, subplot_spec=outer[1], hspace=0.12, wspace=0.05)
    for k, (a, tag, title) in enumerate([(AC, "resnet18_s0", "Combined-7153"), (AS, "resnet18_s0", "SARTAJ")]):
        d = pool(load(tag, a)); conf = 1 - d["msp"]; m = (d["err"] == 1) & (conf >= 0.9)
        M = np.zeros((4, 4), int)
        for yy, pp in zip(d["y"][m], d["pred"][m]):
            M[yy, pp] += 1
        ax = fig.add_subplot(gl[k]); ax.imshow(M, cmap="Oranges", vmin=0, vmax=max(M.max(), 1))
        for i in range(4):
            for j in range(4):
                ax.text(j, i, "–" if i == j else M[i, j], ha="center", va="center", fontsize=6.5,
                        color="white" if M[i, j] > 0.6 * M.max() else "#1a1a1a")
        ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels(SH, fontsize=5.6, rotation=35, ha="right")
        ax.set_yticklabels(SH, fontsize=5.6); ax.set_ylabel("true", fontsize=6.5); ax.set_xlabel("predicted", fontsize=6.3, labelpad=0)
        ax.set_title(f"({'ab'[k]}) {title} pool: errors with\nMSP ≥ 0.9 ({m.sum()} of {int(d['err'].sum())} errors)",
                     fontsize=6.6, loc="left")
        for s_ in ax.spines.values():
            s_.set_visible(True)
    # gallery: Combined test meningioma->pituitary errors with MSP >= 0.9; one image per near-duplicate group,
    # 4 groups drawn at random (fixed seed)
    d = DC; conf = 1 - d["msp"]; cams = NPZ["cams"]
    mc = pd.read_csv("results/combined/data/manifest.csv"); grp = mc[mc.partition == "test"].group.values
    idx = np.where((d["y"] == 1) & (d["pred"] == 3) & (conf >= 0.9))[0]
    rng = np.random.default_rng(5); first = {}
    for i in rng.permutation(idx):
        first.setdefault(grp[i], int(i))
    sel = sorted(list(first.values())[:4])
    for n, i in enumerate(sel):
        img = XC[i, 0].numpy() / 255
        a0 = fig.add_subplot(gr[0, n]); a1 = fig.add_subplot(gr[1, n])
        a0.imshow(img, cmap="gray"); a1.imshow(img, cmap="gray")
        a1.imshow(cam_up(cams[i, 0]), cmap=CAMMAP, alpha=0.5, vmin=0, vmax=1); clean_ax(a0); clean_ax(a1)
        a0.set_title(f"p(pituitary) = {conf[i]:.2f}", fontsize=6.2)
        a1.set_xlabel(f"$U$={d['U'][i]:.3f}  $S_{{var}}$={d['S_var'][i]:.4f}", fontsize=5.6, labelpad=1.5)
    gx = fig.axes[2].get_position().x0
    fig.text(gx, 0.99, f"(c) Combined-7153 test: true meningioma → predicted pituitary, MSP ≥ 0.9 "
                       f"({len(idx)} images, {len(set(grp[idx]))} groups)", fontsize=6.6, va="bottom")
    save(fig, "fig_confident_errors")


if __name__ == "__main__":
    for f in [fig_dataset_overview, fig_examples, fig_qualitative_v2, fig_signals, fig_decision, fig_confident_errors]:
        f()
