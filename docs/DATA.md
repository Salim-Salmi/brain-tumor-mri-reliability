# Data

## Sources

| Dataset | Repository and commit used | Layout | Images |
|---|---|---|---|
| SARTAJ | https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet @ `3ea9f4eae54c67e5bddbf6f7a73582967a5f5f79` | `Training/` and `Testing/` (official split), each with `glioma_tumor/`, `meningioma_tumor/`, `no_tumor/`, `pituitary_tumor/` | 3,264 |
| Combined-7153 | https://github.com/tombackert/brain-tumor @ `f82798c9ba21b42b7503eaa3c42cba716aec6aee`, folder `brain-tumor-mri-dataset/` | `glioma/`, `meningioma/`, `notumor/`, `pituitary/` (no official split) | 7,153 |

`scripts/download_data.sh` clones both repositories at these commits into `data/raw/`. It then runs `scripts/verify_data.py`, which compares every file with the MD5 stored in the released manifest. This was tested for this release: 0 missing files and 0 mismatches in both datasets.

The datasets used in Version 1 of the manuscript (the Nickparvar Kaggle dataset and figshare) were not reachable from the compute environment and are not used.

## Licences and attribution

The images are **not** included in this repository. Users must obtain them from the sources and respect the sources' terms.

- **SARTAJ** (Bhuvaji, Kadam, Bhumkar, Dedge, Kanchan, "Brain Tumor Classification (MRI)", Kaggle 2020, doi:10.34740/KAGGLE/DSV/1183165).
  - The authors' Hugging Face dataset card and the Combined-7153 README give the licence as MIT.
  - At least one mirror lists CC0.
  - Check the current terms on the original page before reuse.
- **Combined-7153** is a compilation. Its README states that each image keeps the licence of its original source:
  - figshare brain tumour dataset (J. Cheng; CC BY 4.0; Cheng et al., PLoS ONE 10(10): e0140381, 2015);
  - SARTAJ (MIT);
  - Br35H (A. Hamada, Kaggle 2020). Br35H has no explicit licence; rights remain with the original authors. Images from it must therefore not be redistributed.

The repository releases only derived metadata: file paths, image sizes, MD5 checksums, duplicate-group ids, partitions, near-duplicate pairs and per-image model outputs. No pixel data are included.

## Integrity audit and splits (`scripts/data_prep.py`)

For every image, `data_prep.py` computes:

1. the MD5 of the file bytes, and the MD5 of the decoded grey-scale pixels after resizing to 256×256 (exact duplicates);
2. a 64-bit pHash and a 64-bit dHash of the grey-scale image.

Two images are linked as near-duplicates when **both** Hamming distances are within threshold (pHash ≤ 6 and dHash ≤ 8). Exact pixel duplicates are always linked. Linked images are merged into duplicate groups with union–find.

Groups that contain more than one class label are excluded from all partitions (`partition = excluded_conflict`). The remaining groups are split, stratified by class, into train / val / cal / test with fractions 60/10/15/15 and seed 2026, so that no group crosses partitions. This is verified by `groups_crossing_partitions = 0` and `neardup_pairs_crossing_partitions = 0` in `data_audit.json`, and by `tests/test_data_integrity.py`.

| Partition | SARTAJ | Combined-7153 |
|---|---|---|
| train | 1,921 | 4,192 |
| val | 325 | 705 |
| cal | 483 | 1,056 |
| test | 489 | 1,049 |
| excluded (label conflicts) | 46 | 151 |

Thresholds were not validated pixel by pixel. Hash similarity can link different slices that look alike, which makes the grouping conservative. Duplicate grouping is not patient grouping: no patient identifiers exist in either source.

## Released files (`results/<dataset>/data/`)

- **`manifest.csv`**, one row per image:
  - `path` (relative to the dataset root), `official_split`, `label` (0–3), `cls` (folder name);
  - `md5_bytes`, `width`, `height`, `mode`, `md5_pix`;
  - `group` (duplicate-group id), `partition`.
- **`neardup_pairs.csv`**: every linked pair, with paths, labels and both Hamming distances.
- **`data_audit.json`**: summary counts (duplicates, groups, cross-split pairs, label conflicts, partition counts, crossing checks, thresholds).

Class indices follow the folder order in `MRI_CLASSES`: 0 glioma, 1 meningioma, 2 no tumour, 3 pituitary.
