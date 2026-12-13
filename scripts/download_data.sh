#!/usr/bin/env bash
# Download the two public datasets at the exact commits used in the paper and verify them
# against the released manifests (MD5 of every file).
# The images are NOT part of this repository: check each source's licence before use (docs/DATA.md).
set -euo pipefail
cd "$(dirname "$0")/.."
D=${MRI_DATA_DIR:-data/raw}; mkdir -p "$D"
fetch() {  # url dir commit
  if [ ! -d "$D/$2/.git" ]; then git clone --quiet "$1" "$D/$2"; fi
  git -C "$D/$2" checkout --quiet "$3"
  echo "$2 at $(git -C "$D/$2" rev-parse HEAD)"
}
fetch https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet sartaj 3ea9f4eae54c67e5bddbf6f7a73582967a5f5f79
fetch https://github.com/tombackert/brain-tumor combined f82798c9ba21b42b7503eaa3c42cba716aec6aee
python scripts/verify_data.py --root "$D/sartaj" --manifest results/sartaj/data/manifest.csv
python scripts/verify_data.py --root "$D/combined/brain-tumor-mri-dataset" --manifest results/combined/data/manifest.csv
