"""Derive per-sample reliability signals from the raw outputs saved by score.py."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import softmax
from scipy.stats import rankdata

EPS = 1e-12


def entropy(p):
    return -(p * np.log(np.clip(p, EPS, 1))).sum(-1)


def _minmax(m):
    """Per-map min-max normalisation to [0,1]; constant maps -> zeros (flagged)."""
    lo = m.amin(dim=(-2, -1), keepdim=True); hi = m.amax(dim=(-2, -1), keepdim=True)
    rng = hi - lo
    out = torch.where(rng > 1e-12, (m - lo) / rng.clamp_min(1e-12), torch.zeros_like(m))
    return out, (rng <= 1e-12).squeeze(-1).squeeze(-1)


def _ssim(a, b, win=7, sigma=1.5):
    """SSIM (Wang et al. 2004) between maps in [0,1]; a,b: (M,1,H,W). Returns (M,)."""
    t = torch.arange(win, dtype=a.dtype) - win // 2
    g = torch.exp(-t ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    w = (g[:, None] * g[None, :]).view(1, 1, win, win)
    f = lambda x: F.conv2d(x, w)
    mu_a, mu_b = f(a), f(b)
    saa = f(a * a) - mu_a ** 2; sbb = f(b * b) - mu_b ** 2; sab = f(a * b) - mu_a * mu_b
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (saa + sbb + C2))
    return s.mean(dim=(1, 2, 3))


def cam_signals(cams, up=56, topq=0.8):
    """cams: (N, T+1, h, w) raw Grad-CAM, index 0 = clean input.

    Returns dict of per-sample explanation-instability scores (higher = less stable):
      S_var      : V1 definition - mean over pixels of the variance (over the T+1 maps) of
                   min-max normalised, upsampled maps.
      S_var_raw  : same without min-max normalisation (raw CAM scale).
      S_var_sum  : same with maps normalised to unit sum (scale-free, keeps relative mass).
      S_rho      : 1 - mean Spearman correlation between clean map and each perturbed map
                   (native h x w resolution, no interpolation).
      S_pearson  : 1 - mean Pearson correlation (native resolution).
      S_ssim     : 1 - mean SSIM(clean, perturbed) on min-max normalised upsampled maps.
      S_iou      : 1 - mean IoU of top-(1-topq) pixel sets (upsampled maps).
      S_dice     : 1 - mean Dice of the same sets.
      S_com      : mean centre-of-mass displacement (in units of image width).
      degenerate : fraction of the T+1 maps that are identically zero (ReLU-dead).
    """
    c = torch.from_numpy(cams).float()
    N, T1, h, w = c.shape
    deg = (c.flatten(2).amax(-1) <= 1e-12).float().mean(1).numpy()
    cu = F.interpolate(c.view(N * T1, 1, h, w), size=(up, up), mode="bilinear",
                       align_corners=False).view(N, T1, up, up)
    mm, _ = _minmax(cu)
    out = {}
    out["S_var"] = mm.var(dim=1, unbiased=False).mean(dim=(1, 2)).numpy()
    out["S_var_raw"] = cu.var(dim=1, unbiased=False).mean(dim=(1, 2)).numpy()
    sm = cu / cu.sum(dim=(2, 3), keepdim=True).clamp_min(1e-12)
    out["S_var_sum"] = (sm.var(dim=1, unbiased=False).mean(dim=(1, 2)) * up * up).numpy()
    # native-resolution correlations
    flat = c.flatten(2).numpy()  # (N,T1,hw)
    rho, pr = np.zeros(N), np.zeros(N)
    for i in range(N):
        base = flat[i, 0]
        rb = rankdata(base)
        rs, ps = [], []
        for t in range(1, T1):
            x = flat[i, t]
            if base.std() < 1e-12 or x.std() < 1e-12:
                rs.append(0.0); ps.append(0.0); continue
            rs.append(np.corrcoef(rb, rankdata(x))[0, 1]); ps.append(np.corrcoef(base, x)[0, 1])
        rho[i] = 1 - np.mean(rs); pr[i] = 1 - np.mean(ps)
    out["S_rho"] = rho; out["S_pearson"] = pr
    a = mm[:, :1].expand(-1, T1 - 1, -1, -1).reshape(-1, 1, up, up)
    b = mm[:, 1:].reshape(-1, 1, up, up)
    out["S_ssim"] = (1 - _ssim(a, b).view(N, T1 - 1).mean(1)).numpy()
    thr = torch.quantile(cu.flatten(2), topq, dim=-1)[..., None, None]
    top = cu > thr  # top 20% pixels (ties excluded)
    ta = top[:, :1]; tb = top[:, 1:]
    inter = (ta & tb).flatten(2).sum(-1).float(); uni = (ta | tb).flatten(2).sum(-1).float()
    sa = ta.flatten(2).sum(-1).float(); sb = tb.flatten(2).sum(-1).float()
    iou = torch.where(uni > 0, inter / uni.clamp_min(1), torch.ones_like(inter))
    dice = torch.where(sa + sb > 0, 2 * inter / (sa + sb).clamp_min(1), torch.ones_like(inter))
    out["S_iou"] = (1 - iou.mean(1)).numpy(); out["S_dice"] = (1 - dice.mean(1)).numpy()
    yy, xx = torch.meshgrid(torch.arange(up).float(), torch.arange(up).float(), indexing="ij")
    tot = cu.sum(dim=(2, 3)).clamp_min(1e-12)
    cy = (cu * yy).sum(dim=(2, 3)) / tot; cx = (cu * xx).sum(dim=(2, 3)) / tot
    d = torch.sqrt((cy[:, 1:] - cy[:, :1]) ** 2 + (cx[:, 1:] - cx[:, :1]) ** 2) / up
    out["S_com"] = d.mean(1).numpy()
    out["degenerate"] = deg
    return out


def derive(npz, T_use=None, temperature=1.0):
    """Return dict of arrays for one model/partition."""
    d = np.load(npz)
    y = d["y"]; lc = d["logits_clean"]
    p = softmax(lc, 1); pred = p.argmax(1); err = (pred != y).astype(int)
    pt = softmax(lc / temperature, 1)
    mc = softmax(d["mc_logits"], -1)  # (M,N,K)
    pm = mc.mean(0)
    pert = softmax(d["pert_logits"], -1)  # (N,T,K)
    cams = d["cams"]
    if T_use is not None:
        pert = pert[:, :T_use]; cams = cams[:, :T_use + 1]
    allp = np.concatenate([p[:, None], pert], 1)  # (N,T+1,K) clean + perturbed
    pbar = allp.mean(1)
    s = dict(y=y, pred=pred, err=err, p=p, p_ts=pt, p_mc=pm, p_tta=pbar)
    s["msp"] = 1 - p.max(1)                      # higher = riskier
    s["msp_ts"] = 1 - pt.max(1)
    s["margin"] = -(np.sort(p, 1)[:, -1] - np.sort(p, 1)[:, -2])
    s["entropy"] = entropy(p)
    s["mc_msp"] = 1 - pm.max(1)
    s["mc_entropy"] = entropy(pm)
    s["mc_mi"] = entropy(pm) - entropy(mc).mean(0)
    s["mc_var"] = mc.var(0).sum(1)
    s["U"] = allp.var(1).sum(1)                  # V1 definition: sum_k Var_t p_t,k (ddof=0)
    s["U_flip"] = (pert.argmax(-1) != pred[:, None]).mean(1)
    s["tta_entropy"] = entropy(pbar)
    s["tta_msp"] = 1 - pbar.max(1)
    s["tta_mi"] = entropy(pbar) - entropy(allp).mean(1)
    s.update(cam_signals(cams))
    s["mc_pred_err"] = (pm.argmax(1) != y).astype(int)
    s["tta_pred_err"] = (pbar.argmax(1) != y).astype(int)
    return s
