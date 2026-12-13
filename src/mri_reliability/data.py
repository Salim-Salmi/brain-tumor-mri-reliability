"""Data loading and input normalisation (moved from the original ``code/common.py``)."""
import os, random
import numpy as np
import pandas as pd
import torch
from PIL import Image

from .config import ROOT, MANIFEST, RES, CACHE

CLASS_NAMES = ["glioma", "meningioma", "no tumor", "pituitary"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def load_partition(part, res=RES, cache_dir=CACHE):
    """Return uint8 grayscale tensor (N,1,res,res), labels (N,), manifest rows.

    Images are converted to grayscale (all SARTAJ images are visually grayscale even
    though stored as RGB) and resized with bilinear interpolation to res x res.
    Intensity range is [0,1]; ImageNet normalisation is applied *after* any perturbation.
    """
    os.makedirs(cache_dir, exist_ok=True)
    m = pd.read_csv(MANIFEST)
    m = m[m.partition == part].reset_index(drop=True)
    cf = os.path.join(cache_dir, f"{part}_{res}.pt")
    if os.path.exists(cf):
        x = torch.load(cf)
    else:
        arr = np.stack([np.asarray(Image.open(os.path.join(ROOT, p)).convert("L")
                                   .resize((res, res), Image.BILINEAR)) for p in m.path])
        x = torch.from_numpy(arr).unsqueeze(1).contiguous()
        torch.save(x, cf)
    y = torch.tensor(m.label.values, dtype=torch.long)
    return x, y, m


def to_input(x01):
    """(N,1,H,W) float in [0,1] -> normalised 3-channel network input."""
    return (x01.expand(-1, 3, -1, -1) - MEAN) / STD
