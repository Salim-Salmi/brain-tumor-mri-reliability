"""Compute raw reliability signals for one trained model on val/cal/test partitions.

python -I scripts/score.py --tag resnet18_s0 --T 10 --mc 30
Saves results/sartaj/scores/<tag>_<part>.npz with:
  y, logits_clean (N,K), mc_logits (M,N,K) [last-layer MC dropout],
  pert_logits (N,T,K) [T perturbed copies, 'default' family], cams (N,T+1,h,w)
  [raw Grad-CAM for clean (index 0) and perturbed inputs, target = clean prediction].
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as F
from mri_reliability.common import load_partition, to_input, build_model, cam_layer, perturb, GradCAM, RESULTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--T", type=int, default=10)
    ap.add_argument("--mc", type=int, default=30)
    ap.add_argument("--sigma_eta", type=float, default=0.02)
    ap.add_argument("--sigma_max", type=float, default=1.0)
    ap.add_argument("--parts", default="val,cal,test")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--models", default=f"{RESULTS}/models")
    ap.add_argument("--out", default=f"{RESULTS}/scores")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    arch, seed = a.tag.rsplit("_s", 1)
    model = build_model(arch, drop_rate=0.2, pretrained=False)
    model.load_state_dict(torch.load(os.path.join(a.models, a.tag + ".pt"), map_location="cpu"))
    model.eval()
    gc = GradCAM(model, cam_layer(model, arch))
    head = model.get_classifier()
    p_drop = 0.2
    for part in a.parts.split(","):
        x, y, _ = load_partition(part)
        N, T = len(y), a.T
        gen = torch.Generator().manual_seed(1000 + int(seed))
        logits_clean = np.zeros((N, 4), np.float32)
        mc = np.zeros((a.mc, N, 4), np.float32)
        pert = np.zeros((N, T, 4), np.float32)
        cams = None
        t0 = time.time()
        for i in range(0, N, a.bs):
            xb = x[i:i + a.bs].float() / 255; b = xb.shape[0]
            with torch.no_grad():
                feats = model.forward_head(model.forward_features(to_input(xb)), pre_logits=True)
                lc = head(feats)
                for t in range(a.mc):  # genuine stochastic passes through the dropout layer
                    mc[t, i:i + b] = head(F.dropout(feats, p_drop, training=True)).numpy()
            pred = lc.argmax(1)
            # T perturbed copies of each image (shared by U and S)
            xp = torch.cat([perturb(xb, "default", (a.sigma_eta, a.sigma_max), gen) for _ in range(T)])  # (T*b)
            allx = torch.cat([xb, xp])
            tgt = pred.repeat(T + 1)
            lg, cm = gc(to_input(allx), tgt)
            lg = lg.view(T + 1, b, 4); cm = cm.view(T + 1, b, *cm.shape[-2:])
            if cams is None:
                cams = np.zeros((N, T + 1, *cm.shape[-2:]), np.float32)
            logits_clean[i:i + b] = lc.numpy()
            pert[i:i + b] = lg[1:].permute(1, 0, 2).numpy()
            cams[i:i + b] = cm.permute(1, 0, 2, 3).numpy()
            assert torch.allclose(lg[0], lc, atol=1e-3), "clean logits mismatch"
        np.savez_compressed(os.path.join(a.out, f"{a.tag}_{part}.npz"), y=y.numpy(),
                            logits_clean=logits_clean, mc_logits=mc, pert_logits=pert, cams=cams)
        print(part, N, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
