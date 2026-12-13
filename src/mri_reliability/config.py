"""Run-time configuration.

All paths are read from environment variables so that the same code serves both datasets.
Relative defaults are resolved against the current working directory, so scripts are meant to be
run from the repository root. ``configs/sartaj.env`` and ``configs/combined.env`` set every variable
used in the published experiments.

MRI_ROOT        root folder of the raw images (paths in the manifest are relative to it)
MRI_MANIFEST    manifest CSV produced by scripts/data_prep.py (image -> label, duplicate group, partition)
MRI_RESULTS     per-dataset output folder (models/, scores/, analysis/)
MRI_CACHE       folder for cached 224x224 uint8 image tensors
MRI_WEIGHTS_DIR folder with the ImageNet-pretrained timm weight files (see docs/MODELS.md)
MRI_RES         input resolution (default 224)
NTHREADS        torch CPU threads (default 2, as in the original runs)
"""
import os

ROOT = os.environ.get("MRI_ROOT", "data/raw/sartaj")
MANIFEST = os.environ.get("MRI_MANIFEST", "results/sartaj/data/manifest.csv")
RESULTS = os.environ.get("MRI_RESULTS", "results/sartaj")
CACHE = os.environ.get("MRI_CACHE", "data/cache/sartaj")
WEIGHTS_DIR = os.environ.get("MRI_WEIGHTS_DIR", "weights")
RES = int(os.environ.get("MRI_RES", 224))
NTHREADS = int(os.environ.get("NTHREADS", 2))
