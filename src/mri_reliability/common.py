"""Backwards-compatible namespace used by the pipeline scripts.

The original project kept these utilities in a single ``code/common.py``; they now live in
``config``, ``data``, ``models``, ``perturbations`` and ``explainability`` and are re-exported
here unchanged. Importing this module sets the torch CPU thread count (``NTHREADS``), exactly
as the original module did.
"""
import torch

from .config import ROOT, MANIFEST, RESULTS, RES, NTHREADS
from .data import CLASS_NAMES, MEAN, STD, set_seed, load_partition, to_input
from .models import WEIGHTS, build_model, cam_layer
from .perturbations import gaussian_blur, perturb
from .explainability import GradCAM

torch.set_num_threads(NTHREADS)

__all__ = ["ROOT", "MANIFEST", "RESULTS", "RES", "CLASS_NAMES", "MEAN", "STD", "set_seed", "load_partition",
           "to_input", "WEIGHTS", "build_model", "cam_layer", "gaussian_blur", "perturb", "GradCAM"]
