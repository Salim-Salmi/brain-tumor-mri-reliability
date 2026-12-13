#!/usr/bin/env bash
# Regenerate the manuscript figures into manuscript/figures (override with MRI_FIG_OUT).
# Requires the raw datasets (scripts/download_data.sh) for the image panels; the cached
# 224x224 test tensors are created on first use. Figure 10 additionally needs the Combined-7153
# ResNet-18 s0 checkpoint (docs/MODELS.md) to verify its replayed perturbations.
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/common.env
for DS in sartaj combined; do   # build the image caches if missing
  ( source configs/$DS.env
    python -I -c "from mri_reliability.data import load_partition; load_partition('test')" )
done
python -I scripts/make_figures.py
( source configs/combined.env; python -I scripts/make_figures_v2.py )
python -I scripts/verify_numbers_v2.py
