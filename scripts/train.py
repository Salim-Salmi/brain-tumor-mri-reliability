"""Fine-tune an ImageNet-pretrained backbone on the leakage-aware train partition.

python -I scripts/train.py --arch resnet18 --seed 0 --epochs 8 --out results/sartaj/models
Model selection: lowest validation cross-entropy (val partition only).
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as F
from mri_reliability.common import set_seed, load_partition, to_input, build_model, RESULTS


def augment(xb, gen):
    """Training augmentation in [0,1] space: h-flip, rotation +/-10 deg, scale 0.9-1.1."""
    n = xb.shape[0]
    flip = torch.rand(n, generator=gen) < 0.5
    xb = torch.where(flip.view(-1, 1, 1, 1), xb.flip(-1), xb)
    ang = (torch.rand(n, generator=gen) * 20 - 10) * np.pi / 180
    sc = 0.9 + 0.2 * torch.rand(n, generator=gen)
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, torch.zeros(n)], 1),
                         torch.stack([sin, cos, torch.zeros(n)], 1)], 1)
    grid = F.affine_grid(theta, xb.shape, align_corners=False)
    return F.grid_sample(xb, grid, align_corners=False, padding_mode="zeros")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--out", default=f"{RESULTS}/models")
    a = ap.parse_args()
    set_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.arch}_s{a.seed}"
    xtr, ytr, _ = load_partition("train"); xva, yva, _ = load_partition("val")
    model = build_model(a.arch, drop_rate=a.drop)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * int(np.ceil(len(ytr) / a.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    gen = torch.Generator().manual_seed(a.seed)
    best, log = 1e9, []
    for ep in range(a.epochs):
        model.train(); t0 = time.time()
        perm = torch.randperm(len(ytr), generator=gen)
        tl, tc = 0.0, 0
        for i in range(0, len(ytr), a.bs):
            idx = perm[i:i + a.bs]
            xb = augment(xtr[idx].float() / 255, gen); yb = ytr[idx]
            out = model(to_input(xb)); loss = F.cross_entropy(out, yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tl += loss.item() * len(idx); tc += (out.argmax(1) == yb).sum().item()
        model.eval()
        with torch.no_grad():
            lv = torch.cat([model(to_input(xva[i:i + 64].float() / 255)) for i in range(0, len(yva), 64)])
        vl = F.cross_entropy(lv, yva).item(); va = (lv.argmax(1) == yva).float().mean().item()
        rec = dict(epoch=ep + 1, train_loss=tl / len(ytr), train_acc=tc / len(ytr), val_loss=vl,
                   val_acc=va, sec=time.time() - t0)
        log.append(rec); print(json.dumps(rec), flush=True)
        if vl < best:
            best = vl; torch.save(model.state_dict(), os.path.join(a.out, tag + ".pt"))
    json.dump(dict(args=vars(a), log=log, best_val_loss=best),
              open(os.path.join(a.out, tag + "_trainlog.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
