# Reproducibility

## Artefact availability

| Artefact | In this repository? | How to obtain | Needed for |
|---|---|---|---|
| Code (library, scripts, tests) | yes | – | everything |
| Per-image outputs (`results/*/scores/*.npz`) and derived signals (`signals_*.pkl`) | yes (≈ 26 MB + 3 MB) | – | all statistics, tables, number checks, most figures |
| All analysis CSV/JSON, simulation, supplementary analyses | yes | – | tables, figures, number checks |
| Manifests, duplicate pairs, audit summaries | yes | – | splits, data verification |
| Raw images | **no** (third-party licences) | `scripts/download_data.sh` (pinned commits, MD5-verified) | figures with images, re-scoring, retraining |
| Cached 224×224 test tensors | **no** (derived from images) | built automatically from the raw images (identical to the original caches; verified) | figures with images |
| Fine-tuned checkpoints (6 files, ≈ 230 MB) | **no** (size); SHA-256 released | authors' release/archive (docs/MODELS.md) | re-scoring, perturbation/faithfulness/noise studies, Fig. 10 replay check |
| ImageNet-pretrained timm weights | **no** (third-party) | timm releases (docs/MODELS.md, SHA-256 given) | retraining only |
| Version-1 results | **no** | not reproducible: no outputs exist, and the Version-1 code did not implement the described method | – |

## Determinism

| Step | Deterministic? |
|---|---|
| Data audit and split | Yes (hashes, seed 2026). The released manifest is reused rather than regenerated. |
| Training | Seeded (data order, augmentation, head initialisation), but CPU convolution backward passes are not bit-reproducible across machines or library builds. The released checkpoints are the reference. |
| Scoring | Deterministic given a checkpoint: MC-dropout and perturbation generators are seeded (perturbation seed 1000+s, batch size 4). The perturbed inputs can be replayed exactly; `make_figures_v2.py` checks this (max abs logit difference 1.9·10⁻⁶). |
| Statistics, simulation, supplementary analysis, tables, figures | Deterministic (fixed bootstrap, re-split and simulation seeds). |

## Verified in this repository (27 Nov 2026)

| Check | Outcome |
|---|---|
| `pytest` (no data or weights needed) | all passed |
| `verify_numbers.py` | 67/67 manuscript numbers reproduced from the released files |
| `verify_numbers_v2.py` | 22/22 |
| `make_tables.py` | all 8 `.tex` tables and `numbers.json` byte-identical to the released ones |
| `analyze.py` for Combined-7153 ResNet-18 s0, from the released `.npz` (20 re-splits for speed) | `failure_detection.csv` and `incremental.csv` rows identical to the released ones (max abs diff 0, bootstrap CIs included) |
| `download_data.sh` into a fresh folder | both repositories at the pinned commits; 3,264 + 7,153 files; 0 missing; 0 MD5 mismatches |
| `run_figures.sh` from the fresh download | caches identical to the original ones; all 15 figures pixel-identical to `manuscript/figures` |
| LaTeX build of `manuscript/` | 20 pages; text identical to `manuscript/manuscript.pdf` |

## Not re-run in this repository

These steps were executed in the original project, which produced the released files. They were not repeated here, to respect the no-retraining constraint and keep validation lightweight:
- `analyze.py` with 1,000 re-splits for all six models;
- `ensemble.py`, `sim_risk_control.py` and `supplementary_analysis.py`;
- training, scoring and the perturbation, faithfulness and noise studies.

## Environment of the original runs

- Python 3.13, CPU only (2 vCPU, 7 GB RAM, no GPU).
- torch 2.9.1, timm 1.0.31, numpy 2.5.3, scipy 1.18.1, scikit-learn 1.9.1, statsmodels 0.15.0, pandas 3.0.5, matplotlib 3.11.2, ImageHash 4.3.2, Pillow 12.3.0.
- LaTeX: TeX Live 2023, IEEEtran 1.8b.
