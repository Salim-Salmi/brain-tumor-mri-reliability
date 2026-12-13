"""Perturbation-validity study (Concern 3) and U-sensitivity study (Concern 2).

python -I scripts/pert_study.py --tag resnet18_s0 --mode families   # with Grad-CAM, test partition
python -I scripts/pert_study.py --tag resnet18_s0 --mode sensitivity  # forward-only, test partition

families: for each perturbation family/magnitude, K=5 random draws per test image. Records
accuracy under perturbation, prediction-flip rate w.r.t. the clean prediction, U computed
from the clean + K perturbed outputs, and CAM Spearman similarity to the clean CAM.

sensitivity: U (default family) under (i) number of perturbations T in {2,5,10,20,30},
(ii) noise sigma_eta in {0.01,0.02,0.05,0.1} and blur sigma_max in {0.5,1,2},
(iii) the V1 code-path bug: perturbing the ImageNet-normalised tensor and clamping it to
[0,1] (as in the original repository's MRIPerturbation), (iv) different perturbation seeds.
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from scipy.stats import rankdata
from mri_reliability.common import RESULTS, load_partition, to_input, build_model, cam_layer, perturb, GradCAM, MEAN, STD

FAMILIES = [("noise", [0.01, 0.02, 0.05, 0.10]), ("blur", [0.5, 1.0, 2.0, 3.0]),
            ("brightness", [0.05, 0.10, 0.20]), ("contrast", [0.10, 0.20, 0.40]),
            ("gamma", [0.10, 0.25, 0.50]), ("downsample", [0.75, 0.50, 0.25])]


def load(tag):
    arch, seed = tag.rsplit("_s", 1)
    m = build_model(arch, drop_rate=0.2, pretrained=False)
    m.load_state_dict(torch.load(f"{RESULTS}/models/{tag}.pt", map_location="cpu")); m.eval()
    return m, arch


def subsample(x, y):
    """Optional fixed random subset of the test partition (env PERT_N) to bound CPU cost."""
    n = int(os.environ.get("PERT_N", 0))
    if n and n < len(y):
        idx = torch.from_numpy(np.sort(np.random.default_rng(0).choice(len(y), n, replace=False)))
        return x[idx], y[idx]
    return x, y


def families(tag, K=5, bs=8):
    model, arch = load(tag); gc = GradCAM(model, cam_layer(model, arch))
    x, y, _ = load_partition("test"); x, y = subsample(x, y); N = len(y)
    rows = []
    with torch.no_grad():
        lc = torch.cat([model(to_input(x[i:i + 64].float() / 255)) for i in range(0, N, 64)])
    pc = softmax(lc.numpy(), 1); pred = pc.argmax(1)
    # clean CAMs
    cam0 = []
    for i in range(0, N, 32):
        _, c = gc(to_input(x[i:i + 32].float() / 255), torch.from_numpy(pred[i:i + 32])); cam0.append(c)
    cam0 = torch.cat(cam0).flatten(1).numpy()
    for fam, mags in FAMILIES:
        for mag in mags:
            t0 = time.time(); gen = torch.Generator().manual_seed(99)
            P = np.zeros((N, K, 4)); R = np.zeros((N, K))
            for i in range(0, N, bs):
                xb = x[i:i + bs].float() / 255; b = len(xb)
                xp = torch.cat([perturb(xb, fam, mag, gen) for _ in range(K)])
                tg = torch.from_numpy(pred[i:i + b]).repeat(K)
                lg, cm = gc(to_input(xp), tg)
                P[i:i + b] = softmax(lg.view(K, b, 4).permute(1, 0, 2).numpy(), -1)
                cm = cm.view(K, b, -1).permute(1, 0, 2).numpy()
                for j in range(b):
                    base = cam0[i + j]; rb = rankdata(base)
                    for k in range(K):
                        c = cm[j, k]
                        R[i + j, k] = np.corrcoef(rb, rankdata(c))[0, 1] if base.std() > 0 and c.std() > 0 else 0
            allp = np.concatenate([pc[:, None], P], 1)
            U = allp.var(1).sum(1)
            rows.append(dict(family=fam, magnitude=mag, acc=float((P.argmax(-1) == y.numpy()[:, None]).mean()),
                             clean_acc=float((pred == y.numpy()).mean()),
                             flip_rate=float((P.argmax(-1) != pred[:, None]).mean()),
                             frac_images_any_flip=float((P.argmax(-1) != pred[:, None]).any(1).mean()),
                             mean_U=float(U.mean()), median_U=float(np.median(U)),
                             cam_spearman_mean=float(np.nanmean(R)), cam_spearman_median=float(np.nanmedian(R)),
                             sec=time.time() - t0))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(f"{RESULTS}/analysis/perturbation_families_{tag}.csv", index=False)


def sensitivity(tag, bs=32):
    model, arch = load(tag)
    x, y, _ = load_partition("test"); x, y = subsample(x, y); N = len(y); yy = y.numpy()

    def run(fn, T, seed):
        gen = torch.Generator().manual_seed(seed); P = np.zeros((N, T, 4))
        with torch.no_grad():
            for i in range(0, N, bs):
                xb = x[i:i + bs].float() / 255; b = len(xb)
                for t in range(T):  # one perturbation at a time (memory-bounded)
                    P[i:i + b, t] = softmax(model(fn(xb, gen)).numpy(), -1)
        return P
    with torch.no_grad():
        pc = softmax(torch.cat([model(to_input(x[i:i + 64].float() / 255)) for i in range(0, N, 64)]).numpy(), 1)
    err = (pc.argmax(1) != yy).astype(int)
    from sklearn.metrics import roc_auc_score
    rows = []; Us = {}

    def rec(name, P, **kw):
        allp = np.concatenate([pc[:, None], P], 1); U = allp.var(1).sum(1); Us[name] = U
        rows.append(dict(config=name, auroc=roc_auc_score(err, U), mean_U=float(U.mean()),
                         flip_rate=float((P.argmax(-1) != pc.argmax(1)[:, None]).mean()), **kw))
        print(rows[-1], flush=True)
    dflt = lambda s_eta, s_max: (lambda xb, g: to_input(perturb(xb, "default", (s_eta, s_max), g)))
    P30 = run(dflt(0.02, 1.0), 30, 1)
    for T in [2, 5, 10, 20, 30]:
        rec(f"T={T}", P30[:, :T], T=T, sigma_eta=0.02, sigma_max=1.0)
    for s in [2, 3]:
        rec(f"T=10,seed={s}", run(dflt(0.02, 1.0), 10, s), T=10, sigma_eta=0.02, sigma_max=1.0, seed=s)
    for se in [0.01, 0.05, 0.10]:
        rec(f"sigma_eta={se}", run(dflt(se, 1.0), 10, 1), T=10, sigma_eta=se, sigma_max=1.0)
    for sm_ in [0.5, 2.0]:
        rec(f"sigma_max={sm_}", run(dflt(0.02, sm_), 10, 1), T=10, sigma_eta=0.02, sigma_max=sm_)

    def v1_bug(xb, g):  # perturb normalised tensor, then clamp to [0,1] (original repo behaviour)
        z = to_input(xb)
        z = (z * (0.9 + 0.2 * torch.rand(len(z), 1, 1, 1, generator=g))).clamp(0, 1)
        z = (z + 0.05 * torch.rand(len(z), 1, 1, 1, generator=g) * torch.randn(z.shape, generator=g)).clamp(0, 1)
        from mri_reliability.common import gaussian_blur
        k = torch.randint(0, 3, (len(z),), generator=g) * 2 + 3  # kernel 3/5/7 as torchvision default sigma
        sig = 0.3 * ((k.float() - 1) * 0.5 - 1) + 0.8
        z = torch.cat([gaussian_blur(z[:, c:c + 1], sig) for c in range(3)], 1)
        return z
    rec("V1_repo_normalised_space_clamp", run(v1_bug, 10, 1), T=10)
    # stability of U ranking across seeds / T
    keys = list(Us)
    from scipy.stats import spearmanr
    rk = pd.DataFrame([[spearmanr(Us[a], Us[b])[0] for b in keys] for a in keys], index=keys, columns=keys)
    rk.to_csv(f"{RESULTS}/analysis/U_rank_agreement_{tag}.csv")
    pd.DataFrame(rows).to_csv(f"{RESULTS}/analysis/U_sensitivity_{tag}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="resnet18_s0")
    ap.add_argument("--mode", default="families"); a = ap.parse_args()
    os.makedirs(f"{RESULTS}/analysis", exist_ok=True)
    families(a.tag) if a.mode == "families" else sensitivity(a.tag)
