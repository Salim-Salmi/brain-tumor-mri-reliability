"""Faithfulness vs stability of Grad-CAM (Concern 4), test partition.

python -I scripts/faithfulness.py --tag resnet18_s0
For each test image: occlude (replace by a heavily blurred copy) the top-q fraction of pixels
ranked by the clean Grad-CAM, vs. q-fraction random 8x8-pixel patches (5 draws), and record
the drop in the predicted-class probability. Faithfulness gap = drop(CAM) - mean drop(random).
Also a model-randomisation sanity check (Adebayo et al. 2018): re-initialise layer4 / conv_head
weights and measure Spearman similarity between trained and randomised-model CAMs.
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy.special import softmax
from scipy.stats import rankdata
from mri_reliability.common import RESULTS, load_partition, to_input, build_model, cam_layer, GradCAM, gaussian_blur


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="resnet18_s0"); a = ap.parse_args()
    arch, seed = a.tag.rsplit("_s", 1)
    model = build_model(arch, drop_rate=0.2, pretrained=False)
    model.load_state_dict(torch.load(f"{RESULTS}/models/{a.tag}.pt", map_location="cpu")); model.eval()
    gc = GradCAM(model, cam_layer(model, arch))
    x, y, _ = load_partition("test"); N = len(y); H = x.shape[-1]
    g = torch.Generator().manual_seed(5)
    rows = []
    for i in range(0, N, 16):
        xb = x[i:i + 16].float() / 255; b = len(xb)
        with torch.no_grad():
            p0 = softmax(model(to_input(xb)).numpy(), 1)
        pred = torch.from_numpy(p0.argmax(1))
        _, cam = gc(to_input(xb), pred)
        camu = F.interpolate(cam[:, None], size=(H, H), mode="bilinear", align_corners=False)[:, 0]
        blurred = gaussian_blur(xb, torch.full((b,), 10.0))
        res = {}
        for q in [0.05, 0.10, 0.20]:
            thr = torch.quantile(camu.flatten(1), 1 - q, dim=1).view(-1, 1, 1)
            mask = (camu >= thr).float()[:, None]
            xo = xb * (1 - mask) + blurred * mask
            with torch.no_grad():
                pc = softmax(model(to_input(xo)).numpy(), 1)
            dc = p0[np.arange(b), pred] - pc[np.arange(b), pred]
            dr = []
            for _ in range(5):
                m = (torch.rand(b, 1, H // 8, H // 8, generator=g) < q).float()
                m = F.interpolate(m, size=(H, H), mode="nearest")
                xr = xb * (1 - m) + blurred * m
                with torch.no_grad():
                    pr = softmax(model(to_input(xr)).numpy(), 1)
                dr.append(p0[np.arange(b), pred] - pr[np.arange(b), pred])
            res[q] = (dc, np.mean(dr, 0))
        for j in range(b):
            r = dict(idx=i + j, y=int(y[i + j]), pred=int(pred[j]), correct=int(pred[j] == y[i + j]),
                     p_pred=float(p0[j, pred[j]]))
            for q, (dc, dr) in res.items():
                r[f"drop_cam_{q}"] = float(dc[j]); r[f"drop_rand_{q}"] = float(dr[j])
                r[f"faith_gap_{q}"] = float(dc[j] - dr[j])
            rows.append(r)
    df = pd.DataFrame(rows)
    # model-randomisation sanity check
    cams_tr = []
    for i in range(0, N, 32):
        xb = x[i:i + 32].float() / 255
        with torch.no_grad():
            pr = model(to_input(xb)).argmax(1)
        cams_tr.append(gc(to_input(xb), pr)[1])
    cams_tr = torch.cat(cams_tr).flatten(1).numpy()
    rmodel = build_model(arch, drop_rate=0.2, pretrained=False)
    rmodel.load_state_dict(torch.load(f"{RESULTS}/models/{a.tag}.pt", map_location="cpu")); rmodel.eval()
    torch.manual_seed(0)
    for mod in cam_layer(rmodel, arch).modules():
        if hasattr(mod, "reset_parameters"):
            mod.reset_parameters()
    rgc = GradCAM(rmodel, cam_layer(rmodel, arch)); cams_r = []
    for i in range(0, N, 32):
        xb = x[i:i + 32].float() / 255
        with torch.no_grad():
            pr = model(to_input(xb)).argmax(1)
        cams_r.append(rgc(to_input(xb), pr)[1])
    cams_r = torch.cat(cams_r).flatten(1).numpy()
    sims = [np.corrcoef(rankdata(a_), rankdata(b_))[0, 1] if a_.std() > 0 and b_.std() > 0 else 0.0
            for a_, b_ in zip(cams_tr, cams_r)]
    df["rand_layer_cam_spearman"] = sims
    df.to_csv(f"{RESULTS}/analysis/faithfulness_{a.tag}.csv", index=False)
    print(df.describe().T[["mean", "50%"]])


if __name__ == "__main__":
    main()
