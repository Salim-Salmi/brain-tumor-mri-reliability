#!/usr/bin/env bash
# COMPUTE-HEAVY: fine-tunes and scores all six models, then runs the perturbation, faithfulness and
# noise studies. Original run logs on a 2-vCPU CPU machine: training 0.3-0.7 h and scoring
# 0.35-0.75 h per model, plus about 2 h for the Combined-7153 studies (about 10 h in total).
# Not needed to reproduce the statistics, tables or most figures: the per-image outputs of these
# steps are released in results/*/scores and results/combined/analysis.
# Re-training on another machine will not give bit-identical weights (CPU non-determinism);
# the released checkpoints (docs/MODELS.md) are the reference.
# Usage: bash scripts/run_training_and_scoring.sh {sartaj|combined}
set -euo pipefail
cd "$(dirname "$0")/.."
DS=${1:?usage: $0 sartaj|combined}
source configs/$DS.env
mkdir -p "$MRI_RESULTS/logs"
if [ ! -f "$MRI_MANIFEST" ]; then   # the released manifest is reused; data_prep is deterministic
  python -I scripts/data_prep.py --root "$MRI_ROOT" --out "$MRI_RESULTS/data"
fi
for TAG in ${MRI_TAGS//,/ }; do
  ARCH=${TAG%_s*}; SEED=${TAG##*_s}
  python -I scripts/train.py --arch "$ARCH" --seed "$SEED" --epochs "$MRI_EPOCHS" > "$MRI_RESULTS/logs/train_$TAG.log" 2>&1
  python -I scripts/score.py --tag "$TAG" > "$MRI_RESULTS/logs/score_$TAG.log" 2>&1
done
if [ "$DS" = combined ]; then       # studies run on the Combined-7153 primary model (and EfficientNet-B0 for U)
  PERT_N=500 python -I scripts/pert_study.py --tag resnet18_s0 --mode sensitivity
  PERT_N=500 python -I scripts/pert_study.py --tag resnet18_s0 --mode families
  PERT_N=500 python -I scripts/pert_study.py --tag efficientnet_b0_s0 --mode sensitivity
  python -I scripts/faithfulness.py --tag resnet18_s0
  python -I scripts/noise_shortcut.py --tag resnet18_s0
fi
