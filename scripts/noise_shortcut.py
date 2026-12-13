"""Where does noise sensitivity come from? (follow-up to the perturbation study)

python -I scripts/noise_shortcut.py --tag resnet18_s0   (with MRI_RESULTS etc. set)
Adds N(0, sigma^2) noise (sigma=0.01 and 0.02) either to the whole image, only to the
background (pixels with intensity <= 0.02 in the clean image), or only to the foreground,
5 draws per test image (500-image subset, PERT_N). Records accuracy, flip rate and the
confusion of clean prediction -> perturbed prediction.
"""
import argparse, os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, pandas as pd
from scipy.special import softmax
from mri_reliability.common import RESULTS, load_partition, to_input, build_model, CLASS_NAMES
from pert_study import subsample

ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="resnet18_s0"); a = ap.parse_args()
arch, _ = a.tag.rsplit("_s", 1)
m = build_model(arch, drop_rate=0.2, pretrained=False)
m.load_state_dict(torch.load(f"{RESULTS}/models/{a.tag}.pt", map_location="cpu")); m.eval()
x, y, _ = load_partition("test"); x, y = subsample(x, y); y = y.numpy(); N = len(y)
with torch.no_grad():
    pc = np.concatenate([softmax(m(to_input(x[i:i + 50].float() / 255)).numpy(), 1) for i in range(0, N, 50)])
pred = pc.argmax(1)
rows, conf = [], {}
for sigma in [0.01, 0.02]:
    for region in ["whole", "background", "foreground"]:
        g = torch.Generator().manual_seed(7); P = []
        with torch.no_grad():
            for k in range(5):
                out = []
                for i in range(0, N, 50):
                    xb = x[i:i + 50].float() / 255
                    bg = (xb <= 0.02).float()
                    mask = {"whole": torch.ones_like(xb), "background": bg, "foreground": 1 - bg}[region]
                    xn = (xb + sigma * torch.randn(xb.shape, generator=g) * mask).clamp(0, 1)
                    out.append(m(to_input(xn)).argmax(1).numpy())
                P.append(np.concatenate(out))
        P = np.stack(P, 1)
        flips = P != pred[:, None]
        cm = np.zeros((4, 4), int)
        for i in range(N):
            for k in range(5):
                if flips[i, k]:
                    cm[pred[i], P[i, k]] += 1
        conf[f"{sigma}_{region}"] = cm.tolist()
        rows.append(dict(sigma=sigma, region=region, acc=float((P == y[:, None]).mean()), clean_acc=float((pred == y).mean()),
                         flip_rate=float(flips.mean()), frac_bg=float((x.float() / 255 <= 0.02).float().mean()),
                         flips_to=dict(zip(CLASS_NAMES, cm.sum(0).tolist())), flips_from=dict(zip(CLASS_NAMES, cm.sum(1).tolist()))))
        print(rows[-1], flush=True)
os.makedirs(f"{RESULTS}/analysis", exist_ok=True)
pd.DataFrame(rows).to_csv(f"{RESULTS}/analysis/noise_shortcut_{a.tag}.csv", index=False)
json.dump(conf, open(f"{RESULTS}/analysis/noise_shortcut_confusion_{a.tag}.json", "w"), indent=1)
