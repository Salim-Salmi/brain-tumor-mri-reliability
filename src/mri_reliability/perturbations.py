"""Input perturbations used for perturbation sensitivity U and explanation instability S
(moved verbatim from the original ``code/common.py``)."""
import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- perturbations
def gaussian_blur(x, sigma):
    """Per-sample Gaussian blur; sigma: tensor (N,) (sigma<=0 -> identity)."""
    out = x.clone()
    for i, s in enumerate(sigma.tolist()):
        if s <= 1e-3:
            continue
        k = int(2 * round(3 * s) + 1)
        t = torch.arange(k, dtype=x.dtype) - k // 2
        g = torch.exp(-t ** 2 / (2 * s * s)); g = g / g.sum()
        xi = x[i:i + 1]
        xi = F.conv2d(F.pad(xi, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k))
        xi = F.conv2d(F.pad(xi, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1))
        out[i:i + 1] = xi
    return out


def perturb(x01, family, mag, gen):
    """Apply one random perturbation of a given family/magnitude to a batch in [0,1].

    family: 'default' (noise sigma_eta=mag[0] + blur sigma~U[0.1,mag[1]], as in the
    manuscript), 'noise', 'blur', 'brightness', 'contrast', 'gamma', 'downsample'.
    Output is clipped to [0,1].
    """
    n = x01.shape[0]
    if family == "default":
        s_eta, s_max = mag
        x = x01 + s_eta * torch.randn(x01.shape, generator=gen)
        sig = 0.1 + (s_max - 0.1) * torch.rand(n, generator=gen)
        x = gaussian_blur(x, sig)
    elif family == "noise":
        x = x01 + mag * torch.randn(x01.shape, generator=gen)
    elif family == "blur":
        x = gaussian_blur(x01, torch.full((n,), float(mag)))
    elif family == "brightness":  # additive shift of +/- mag (random sign)
        sgn = torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0).view(-1, 1, 1, 1)
        x = x01 + sgn * mag
    elif family == "contrast":  # scale around image mean by factor in {1-mag, 1+mag}
        sgn = torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0).view(-1, 1, 1, 1)
        mu = x01.mean(dim=(2, 3), keepdim=True)
        x = mu + (1 + sgn * mag) * (x01 - mu)
    elif family == "gamma":
        sgn = torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0).view(-1, 1, 1, 1)
        x = x01.clamp(1e-6, 1) ** torch.exp(sgn * np.log(1 + mag))
    elif family == "downsample":  # factor mag in (0,1]: down then up (resolution loss)
        H = x01.shape[-1]; h = max(8, int(round(H * mag)))
        x = F.interpolate(F.interpolate(x01, size=(h, h), mode="area"), size=(H, H),
                          mode="bilinear", align_corners=False)
    elif family == "none":
        x = x01
    else:
        raise ValueError(family)
    return x.clamp(0, 1)
