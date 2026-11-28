# Does Explanation Instability Add to Confidence?

**A leakage-audited evaluation of reliability signals and risk-controlled selective classification for brain tumour MRI.**

Salim Salmi and Lahcen Oughdir, Sidi Mohamed Ben Abdellah University, Fez, Morocco.

This repository contains the implementation and the released results of the manuscript *"Does Explanation Instability Add to Confidence? A Leakage-Audited Evaluation of Reliability Signals and Certified Selective Classification for Brain Tumor MRI"* (submitted for review).

All statistical analyses can be re-run from the released per-image signal tables, without the MRI images or model weights.

> **Scope.** This is a methodological study on public 2-D slice collections without patient identifiers. It is not a clinical tool.

## Research objectives

The study asks three questions, comparing two candidate reliability signals against plain softmax confidence (MSP):
- **perturbation sensitivity U**: how much predictions change under small input perturbations;
- **Grad-CAM explanation instability S**: how much the explanation map changes under the same perturbations.

1. **Failure detection.** Do U and S detect a classifier's errors better than MSP, or add information to it?
2. **Decisions.** Do statistically detectable gains change which cases would be deferred to a human reader?
3. **Risk control.** Can deferral carry a valid finite-sample guarantee on the error rate of accepted cases, and which errors remain?

## Methodological components

| Component | Implementation |
|---|---|
| Duplicate-aware splits | MD5 + pHash/dHash near-duplicate detection, union–find groups, group-aware stratified 60/10/15/15 split (`src/data/prepare_splits.py`) |
| Classifiers | ResNet-18 and EfficientNet-B0 (timm, ImageNet initialisation), AdamW, OneCycle schedule, dropout head, checkpoint selected by validation NLL (`src/classification/`) |
| Confidence and uncertainty | MSP, temperature scaling, entropy, margin, last-layer MC dropout, test-time perturbation sensitivity U (`src/uncertainty/`) |
| Explanation stability | Grad-CAM; stability family S_var (Version 1), Spearman, Pearson, SSIM, IoU, Dice, centre-of-mass shift; occlusion faithfulness and randomisation checks (`src/explainability/`) |
| Failure detection | Error-detection AUROC/AUPRC/AURC, stratified bootstrap CIs, paired DeLong tests with Holm correction, nested likelihood-ratio tests, 5-fold CV (`src/failure_detection/`, `src/evaluation/analyze.py`) |
| Selective prediction | Risk–coverage curves; Version-1 threshold rule, plug-in rule and Learn-then-Test certification; 1,000 random calibration/test re-splits; simulation with known ground truth (`src/selective_prediction/`) |
| Further analyses | Deep ensemble, perturbation validity, background vs. foreground noise, decision-level comparison and high-confidence errors (`src/evaluation/`, `src/uncertainty/perturbation_study.py`) |

## Datasets

| Dataset | Source (pinned commit) | Images |
|---|---|---|
| SARTAJ | [SartajBhuvaji/Brain-Tumor-Classification-DataSet](https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet) @ `3ea9f4e` (Kaggle doi:10.34740/KAGGLE/DSV/1183165) | 3,264 |
| Combined-7153 | [tombackert/brain-tumor](https://github.com/tombackert/brain-tumor) @ `f82798c`, folder `brain-tumor-mri-dataset/` (figshare + SARTAJ + Br35H) | 7,153 |

Both have four classes: glioma, meningioma, no tumour and pituitary tumour.

The images are not redistributed here. Download instructions, licences and the format of the released split files are in [data/README.md](data/README.md).

## Repository structure

```text
├── README.md, LICENSE, CITATION.cff, requirements.txt, .gitignore
├── src/
│   ├── config.py                      paths and settings from environment variables
│   ├── data/                          loading.py, prepare_splits.py, verify_data.py
│   ├── classification/                backbones.py, train.py, score.py
│   ├── uncertainty/                   signals.py, calibration.py, perturbations.py, perturbation_study.py
│   ├── explainability/                gradcam.py, stability.py, faithfulness.py
│   ├── failure_detection/             metrics.py
│   ├── selective_prediction/          risk_control.py, simulation.py
│   └── evaluation/                    analyze.py, ensemble.py, supplementary_analysis.py, noise_shortcut.py, signal_tables.py
├── tests/                             41 tests (no images or weights needed)
├── data/
│   ├── README.md
│   └── splits/                        released manifests, near-duplicate pairs, audit summaries
└── results/
    ├── per_image/                     per-image signals of all six models (val/cal/test)
    ├── tables/                        released analysis results: sartaj/, combined/, supplementary/, simulation/
    └── figures/                       six result figures from the manuscript
```

## Installation

```bash
git clone https://github.com/<user>/brain-tumor-mri-reliability.git
cd brain-tumor-mri-reliability
python -m venv .venv && source .venv/bin/activate          # Python >= 3.10 (results used 3.13)
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu   # optional CPU-only wheel
pip install -r requirements.txt
python -m pytest -q
```

Run all commands from the repository root, as modules (`python -m src...`). Outputs are written to `outputs/`, which is git-ignored.

## Usage

### 1. Re-run the analyses from the released per-image signals (no images, no weights)

```bash
MRI_RESULTS=outputs/sartaj   python -m src.evaluation.analyze --tags resnet18_s0,resnet18_s1,resnet18_s2 \
       --splits 1000 --from-signals results/per_image/sartaj
MRI_RESULTS=outputs/combined python -m src.evaluation.analyze --tags resnet18_s0,resnet18_s1,efficientnet_b0_s0 \
       --splits 1000 --from-signals results/per_image/combined
MRI_RESULTS=outputs/sartaj   python -m src.evaluation.ensemble --from-signals results/per_image/sartaj
python -m src.evaluation.supplementary_analysis            # needs the two analyze runs above
python -m src.selective_prediction.simulation --reps 1000  # synthetic risk-control validation
```

These commands regenerate:
- failure detection, incremental-value tests, correlations, calibration, class-wise results;
- risk control on the official split and on 1,000 re-splits;
- simulated triage, the ensemble and the decision-level analyses.

Each output file can be compared with the corresponding file in `results/tables/`. On a 2-vCPU CPU, `analyze` takes about 10–13 min per dataset and the supplementary analysis about 10 min.

Quick look at one model in Python:

```python
from src.evaluation.signal_tables import load_signals
from src.failure_detection.metrics import auroc_err
import numpy as np
raw, T, coefs = load_signals("results/per_image/combined_resnet18_s0")
pool = {k: np.concatenate([raw["cal"][k], raw["test"][k]]) for k in ["msp", "U", "S_var", "err"]}
print({s: round(auroc_err(pool[s], pool["err"]), 3) for s in ["msp", "U", "S_var"]})   # error-detection AUROC
```

### 2. With the images: verify the data and rebuild the splits

Follow [data/README.md](data/README.md) to download and verify the images. Then rebuild the splits:

```bash
MRI_CLASSES=glioma_tumor,meningioma_tumor,no_tumor,pituitary_tumor \
  python -m src.data.prepare_splits --root data/raw/sartaj --out outputs/sartaj/data
MRI_CLASSES=glioma,meningioma,notumor,pituitary \
  python -m src.data.prepare_splits --root data/raw/combined/brain-tumor-mri-dataset --out outputs/combined/data
```

### 3. With images and weights: training, scoring and model-based studies

ImageNet-pretrained timm weights are expected in `weights/`:

| File | SHA-256 starts with |
|---|---|
| `resnet18_a1_0.pth` (`resnet18.a1_in1k`) | `d63eafa0` |
| `efficientnet_b0_ra-3dd342df.pth` (`efficientnet_b0.ra_in1k`) | `3dd342df` |

Set the dataset (Combined-7153 shown):

```bash
export MRI_ROOT=data/raw/combined/brain-tumor-mri-dataset MRI_MANIFEST=data/splits/combined_manifest.csv.gz \
       MRI_RESULTS=outputs/combined MRI_CACHE=data/cache/combined
# SARTAJ: MRI_ROOT=data/raw/sartaj MRI_MANIFEST=data/splits/sartaj_manifest.csv.gz MRI_RESULTS=outputs/sartaj MRI_CACHE=data/cache/sartaj
```

Then run:

```bash
python -m src.classification.train --arch resnet18 --seed 0 --epochs 6     # 8 epochs for SARTAJ
python -m src.classification.score --tag resnet18_s0                        # logits, MC dropout, perturbations, Grad-CAM
python -m src.evaluation.analyze --tags resnet18_s0                         # from the new score files
PERT_N=500 python -m src.uncertainty.perturbation_study --tag resnet18_s0 --mode families   # or --mode sensitivity
python -m src.explainability.faithfulness --tag resnet18_s0
python -m src.evaluation.noise_shortcut --tag resnet18_s0
```

The published runs took about 0.3–0.7 h to train and 0.35–0.75 h to score per model on 2 CPU cores.

## What can and cannot be reproduced

| Reproducible from this repository alone | Needs external artefacts |
|---|---|
| All statistics behind the manuscript's tables: failure detection, DeLong and LRT tests, CV gains, calibration, risk control (official split and 1,000 re-splits), triage, ensemble, decision-level analyses, simulation | **Images** (public sources above): data verification, split construction, image-based figures |
| Unit tests of every metric, perturbation, Grad-CAM and stability function | **Images + pretrained timm weights**: retraining. Not bit-identical across machines because of CPU non-determinism |
| | **Fine-tuned checkpoints** (not included): re-scoring the released models; perturbation-validity, U-sensitivity, faithfulness and noise studies (their released outputs are in `results/tables/combined/`) |

The released per-image tables are an exact, lossless export of the signals the published analyses used; this is checked bit for bit. Re-running the analyses from them reproduces the released tables byte for byte (see "Validation" below).

## Main findings

All values are recomputed from the files given in the Source column. "Pool" = calibration ∪ test partitions; "primary model" = Combined-7153 ResNet-18 seed 0.

| Finding | Value | Source |
|---|---|---|
| Combined-7153 images in a near-duplicate group | 63% (91.5% of "no tumour") | `data/splits/combined_data_audit.json`, `results/tables/supplementary/duplicate_structure.csv` |
| SARTAJ official test images with a near-duplicate in the official training folder | 69% | `data/splits/sartaj_data_audit.json` |
| Error-detection AUROC of MSP, 6 models | 0.810–0.937 (primary model 0.872) | `results/tables/*/failure_detection.csv` |
| U vs. MSP | lower in every model, by 0.055–0.198 | same |
| Version-1 joint score J vs. MSP | lower in every model, by 0.032–0.166 | same |
| Adding S to MSP and U | nested LRT significant in 5/6 models; CV AUROC gain 0.006–0.017 (Combined), 0.008–0.050 (SARTAJ) | `results/tables/*/incremental.csv` |
| Fused LR(MSP,U,S) at 80/90/95% coverage, Combined-7153 | 0–2 more errors deferred than MSP (none significant) | `results/tables/supplementary/decision_level.csv` |
| Foreground noise σ = 0.01, primary model | flips 8.0% of predictions; 195 of 200 flips go to "pituitary" | `results/tables/combined/noise_shortcut_resnet18_s0.csv` |
| Risk control at α = 0.02, 1,000 re-splits | Version-1 rule violates the target in 99.9% of re-splits; Learn-then-Test in 9.1% (δ = 0.1), mean coverage 37% | regenerated by `analyze` (`risk_control_splits.csv`) |
| Learn-then-Test in simulation (27 settings) | true violation rate ≤ 8.0% | `results/tables/simulation/sim_risk_control.csv` |
| High-confidence errors (MSP ≥ 0.9), primary model | 37 of 98 pool errors; 20 of them meningioma → pituitary | `results/per_image/combined_resnet18_s0.*` |

**Summary.** Grad-CAM instability carries small, model-dependent information beyond confidence, but this rarely changes which cases are deferred. Most of the remaining risk comes from confident errors that confidence-based deferral cannot catch.

### Figures

| | |
|---|---|
| ![AUROC forest](results/figures/fig_auroc_forest.png) Error-detection AUROC vs. MSP | ![Decision level](results/figures/fig_decision_level.png) Extra errors deferred vs. MSP at fixed coverage |
| ![Signals](results/figures/fig_signals.png) Signal distributions for correct vs. wrong predictions | ![Risk-coverage](results/figures/fig_risk_coverage.png) Risk–coverage curves |
| ![Risk control](results/figures/fig_risk_control.png) Version-1 rule vs. Learn-then-Test | ![Perturbations](results/figures/fig_perturbation_families.png) Perturbation validity |

The figures that show MRI images (data overview, Grad-CAM examples, error gallery) are in the manuscript and are not included here, because some source images have no redistribution licence.

## Validation

The following checks were run on this repository:

| Check | Result |
|---|---|
| `python -m pytest -q` | 41 tests passed. Includes recomputing AUROC and bootstrap CIs of MSP, U and S_var for all six models from the per-image tables, matching the released tables |
| Per-image tables vs. the original signal files | identical bit for bit, for all six models |
| Full re-run from the per-image tables (Usage §1: `analyze` for all six models with 1,000 re-splits, `ensemble`, `supplementary_analysis`) | every output byte-identical to the released results, including the 1,000-re-split risk-control file (not shipped here for size) |
| Split construction from freshly downloaded images (`prepare_splits`, both datasets) | manifests, near-duplicate pairs and audit summaries identical to `data/splits/` |
| Data verification (`verify_data`) | 3,264 + 7,153 files, 0 missing, 0 checksum mismatches |

Not re-run for this release: the simulation, training, scoring and the checkpoint-based studies.

## Limitations

- **No patient identifiers.** Grouping near-duplicates reduces leakage but cannot guarantee patient-level separation. There is no independent external test site.
- **Compiled, overlapping sources** can induce source shortcuts. The pituitary noise effect is consistent with one, but a causal link is not established.
- **Small model set.** There are 3 models per dataset with short CPU training, and the seed-to-seed variation is comparable to the effects studied.
- **Narrow methods.** Grad-CAM is the only attribution method, and all data are 2-D single slices. The triage analysis uses a simulated reader.
- **Risk guarantees** assume exchangeable calibration and deployment data; at α = 0.02 the certified coverage is low.

## Citation

Please cite the article (details will be updated after publication); see [CITATION.cff](CITATION.cff).

```bibtex
@unpublished{salmi2026explanation,
  author = {Salmi, Salim and Oughdir, Lahcen},
  title  = {Does Explanation Instability Add to Confidence? A Leakage-Audited Evaluation of Reliability
            Signals and Certified Selective Classification for Brain Tumor {MRI}},
  note   = {Manuscript submitted for publication},
  year   = {2026}
}
```

## Licence and acknowledgements

Code and derived result files are released under the MIT licence ([LICENSE](LICENSE)). Datasets and pretrained weights keep their own licences.

We thank the creators of the datasets: Bhuvaji et al. (SARTAJ), Cheng et al. (figshare), Hamada (Br35H) and T. Backert (compilation). The work builds on PyTorch and timm.
