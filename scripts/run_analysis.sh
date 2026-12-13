#!/usr/bin/env bash
# Recompute all statistics, tables and number checks from the RELEASED per-image outputs
# (results/*/scores/*.npz). No model, image or GPU is needed. Several minutes on a laptop CPU
# (the 1,000 random calibration/test re-splits dominate).
# Overwrites results/*/analysis, results/simulation, results/supplementary and manuscript/tables
# with recomputed versions; with the pinned environment they should be identical (git diff).
set -euo pipefail
cd "$(dirname "$0")/.."
for DS in sartaj combined; do
  ( source configs/$DS.env
    python -I scripts/analyze.py --tags "$MRI_TAGS" --splits 1000 )
done
( source configs/sartaj.env; python -I scripts/ensemble.py )
python -I scripts/sim_risk_control.py --reps 1000
python -I scripts/supplementary_analysis.py
python -I scripts/make_tables.py
python -I scripts/verify_numbers.py
