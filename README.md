# Does Explanation Instability Add to Confidence?

**Code, released results and manuscript for a leakage-audited evaluation of reliability signals and risk-controlled selective classification for brain tumour MRI.**

Salim Salmi and Lahcen Oughdir, Sidi Mohamed Ben Abdellah University, Fez, Morocco.

This repository accompanies the manuscript *"Does Explanation Instability Add to Confidence? A Leakage-Audited Evaluation of Reliability Signals and Certified Selective Classification for Brain Tumor MRI"* (submitted for review; PDF in [`manuscript/manuscript.pdf`](manuscript/manuscript.pdf)).

It includes:
- all analysis code;
- the per-image model outputs, which are enough to recompute every statistic, table and figure without the images or the model weights;
- an automatic trace from each number in the paper to the file it comes from.

> **Scope.** The study uses 2-D slices from two overlapping public collections that have no patient identifiers, and a simulated reader. Nothing here is a clinical tool or evidence of clinical benefit.

---

## 1. Research question and contributions

Deep classifiers for brain tumour MRI often report high accuracy. Version 1 of this project proposed to flag unreliable predictions by combining two signals:
- **perturbation sensitivity U**: how much the prediction changes under small input perturbations;
- **Grad-CAM explanation instability S**: how much the explanation map changes under the same perturbations.

This revision tests that proposal rigorously. It asks three questions:

1. Do U and S detect a classifier's errors better than, or in addition to, plain softmax confidence (MSP)?
2. Do statistically detectable gains change which cases would be deferred to a human?
3. Can deferral be given a valid finite-sample risk guarantee, and which errors remain?

Contributions:

1. **Leakage audit.** Exact duplicates are found by MD5 and near-duplicates by pHash + dHash. Near-duplicate pairs are linked into groups with union–find, and the splits are made group-aware. Duplication turns out to be large and class-dependent, and the official SARTAJ split leaks test images into training.
2. **Controlled comparison of reliability signals.** The signals compared are:
   - MSP, temperature scaling, entropy and margin;
   - last-layer MC dropout and a deep ensemble;
   - U and its flip rate;
   - a family of Grad-CAM stability metrics;
   - equal-weight and fitted fusions.

   The comparison covers six models and two datasets, using paired DeLong tests with Holm correction, stratified bootstrap CIs, nested likelihood-ratio tests and cross-validation.
3. **Perturbation validity and a shortcut.** The perturbations Version 1 assumed to be harmless change about one prediction in ten. Faint foreground noise pushes predictions almost exclusively towards "pituitary".
4. **Correct risk control.** The Version 1 deferral threshold controls the false-deferral rate, not the error rate among accepted cases. It is replaced by Learn-then-Test (LTT) certification and checked both in simulation and on 1,000 random re-splits.
5. **Decision-level and error analysis.** The analysis tests whether the gains change deferral decisions, and describes the high-confidence errors that remain.

## 2. Main validated findings

Every number below is recomputed from the released files by [`scripts/verify_numbers.py`](scripts/verify_numbers.py) (67/67 checks) and [`scripts/verify_numbers_v2.py`](scripts/verify_numbers_v2.py) (22/22). The full list is in [`results/reports/`](results/reports/). Unless stated otherwise, "primary model" means Combined-7153 ResNet-18 seed 0, and the evaluation set is the held-out pool (calibration ∪ test).

| Finding | Value | Source |
|---|---|---|
| Combined-7153 images in a near-duplicate group | 63% (91.5% of "no tumor") | `results/combined/data/data_audit.json`, `results/supplementary/duplicate_structure.csv` |
| SARTAJ official test images with a near-duplicate in the official training folder | 69% | `results/sartaj/data/data_audit.json` |
| Error-detection AUROC of MSP (6 models) | 0.810–0.937 (primary model: 0.872) | `results/*/analysis/failure_detection.csv` |
| U is below MSP in every model | by 0.055–0.198 (Holm-significant in 5/6) | same |
| Version 1 joint score J is below MSP in every model | by 0.032–0.166 | same |
| Adding S to MSP and U (nested LRT) | significant in 5/6 models; 5-fold CV AUROC gain 0.006–0.017 (Combined), 0.008–0.050 (SARTAJ) | `results/*/analysis/incremental.csv` |
| Fused LR(MSP,U,S) at fixed coverage, Combined-7153 | defers 0–2 more errors than MSP at 80/90/95% coverage (none significant) | `results/supplementary/decision_level.csv` |
| Foreground noise σ = 0.01 (primary model) | flips 8.0% of predictions; 195 of the 200 flips go to "pituitary" | `results/combined/analysis/noise_shortcut_resnet18_s0.csv` |
| Risk control at α = 0.02, 1,000 re-splits | Version 1 rule violates the target in 99.9% of re-splits; LTT in 9.1% (δ = 0.1), mean coverage 37% | `results/*/analysis/risk_control_splits.csv` |
| LTT in simulation (27 settings) | true violation ≤ 8.0% | `results/simulation/sim_risk_control.csv` |
| High-confidence errors (MSP ≥ 0.9), primary model | 37 of 98 errors; 20 of them are meningioma → pituitary | `results/combined/analysis/signals_resnet18_s0.pkl` |

**In one sentence:** Grad-CAM instability carries small, model-dependent information beyond confidence that rarely changes deferral decisions, while the main residual risk comes from confident errors that confidence-based deferral cannot catch.

## 3. Repository structure

```text
brain-tumor-mri-reliability/
├── README.md                  this file
├── LICENSE                    MIT licence (code and derived results)
├── LICENSE_SCOPE.md           what the MIT licence covers and does not cover
├── CITATION.cff               citation metadata (validated with cffconvert)
├── pyproject.toml             installable package `mri-reliability`
├── requirements.txt           exact versions used for the published results
├── environment.yml            conda environment wrapping requirements.txt
├── configs/                   environment files that define every path and setting per dataset
│   ├── common.env  sartaj.env  combined.env
├── src/mri_reliability/       reusable library code
│   ├── config.py              paths/settings from environment variables
│   ├── data.py                partition loading, normalisation, seeding
│   ├── models.py              timm backbones, Grad-CAM layers
│   ├── perturbations.py       perturbation families (noise, blur, brightness, contrast, gamma, resolution)
│   ├── explainability.py      batched Grad-CAM
│   ├── signals.py             per-image reliability signals (MSP ... U, S family)
│   ├── calibration.py         ECE, NLL, Brier, temperature scaling
│   ├── failure_detection.py   error-detection AUROC/AUPRC, paired DeLong, bootstrap CIs
│   ├── selective_prediction.py risk–coverage, AURC, Version-1 rule, plug-in rule, Learn-then-Test
│   └── common.py, metrics.py  compatibility namespaces used by the pipeline scripts
├── scripts/                   pipeline steps (one script per stage) and shell drivers
├── tests/                     39 lightweight tests (no images or weights needed)
├── results/                   released outputs of the original runs
│   ├── sartaj/  combined/     data/ (manifests, audit), scores/ (per-image outputs), analysis/, models/ (train logs, SHA-256)
│   ├── simulation/            synthetic validation of risk control
│   ├── supplementary/         decision-level and error analyses from stored outputs
│   └── reports/               number traces and numbers.json
├── manuscript/                LaTeX source, tables, figures and PDF of the manuscript
├── docs/                      DATA, MODELS, PIPELINE, REPRODUCIBILITY, REPOSITORY_AUDIT
└── data/                      empty; raw images and caches are downloaded here (git-ignored)
```

There are no notebooks: every analysis is a script that writes files traced by the verification scripts.

## 4. Datasets

The images are **not** redistributed. [`scripts/download_data.sh`](scripts/download_data.sh) clones each source at the exact commit used and checks every file against the MD5 checksums in the released manifests. See [docs/DATA.md](docs/DATA.md) for details and licences.

| Name in paper | Source (pinned commit) | Images | Classes | Licence (as stated by the sources) |
|---|---|---|---|---|
| **SARTAJ** | [SartajBhuvaji/Brain-Tumor-Classification-DataSet](https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet) @ `3ea9f4e` | 3,264 | glioma, meningioma, no tumour, pituitary | MIT according to the authors' dataset card; one mirror lists CC0. Verify before reuse |
| **Combined-7153** | [tombackert/brain-tumor](https://github.com/tombackert/brain-tumor) @ `f82798c`, folder `brain-tumor-mri-dataset/` | 7,153 | same | A compilation of figshare (Cheng et al., CC BY 4.0), SARTAJ (MIT) and Br35H (no explicit licence; rights remain with the authors) |

The two collections overlap (Combined-7153 contains SARTAJ images), and neither provides patient identifiers. Duplicate grouping is therefore used as a proxy for patient grouping; it is not a substitute.

## 5. Method in brief

- **Splits.** For each dataset, group-aware stratified train / val / cal / test partitions (60/10/15/15, seed 2026). No duplicate group crosses partitions. Groups whose members carry conflicting labels are excluded.
- **Models.** Fine-tuned from ImageNet weights via timm:

  | Dataset | Models | Epochs |
  |---|---|---|
  | SARTAJ | ResNet-18 seeds 0, 1, 2 | 8 |
  | Combined-7153 | ResNet-18 seeds 0, 1; EfficientNet-B0 seed 0 | 6 |

  Training uses AdamW (lr 3·10⁻⁴, weight decay 10⁻⁴), a OneCycle schedule, a dropout head (p = 0.2) and light augmentation. The checkpoint is selected by validation NLL.
- **Signals** (`scripts/score.py`, `src/mri_reliability/signals.py`):
  - Confidence-based: MSP, temperature-scaled MSP, entropy, margin.
  - Last-layer MC dropout (30 passes).
  - U: summed predictive variance over the clean input plus T = 10 perturbed copies (Gaussian noise σ = 0.02 plus random blur, applied in [0,1] space), and its flip rate.
  - Grad-CAM stability for the clean prediction: S_var (Version 1), S_ρ, Pearson, S_SSIM, S_IoU, Dice, S_CoM, and raw-map and unit-sum variants of S_var.
  - Fusions: equal weights (J) and logistic fusions fitted on validation data.
  - A 3-seed deep ensemble.
- **Evaluation** (`scripts/analyze.py`), on the pool (cal ∪ test) unless stated:
  - error-detection AUROC/AUPRC/AURC with stratified bootstrap CIs;
  - paired DeLong tests with Holm correction;
  - nested likelihood-ratio tests and 5-fold CV AUROC;
  - Spearman and partial Spearman correlations;
  - calibration (ECE, NLL, Brier, reliability diagrams);
  - class-wise analysis.
- **Risk control.** The Version 1 quantile rule, a naive plug-in rule and LTT fixed-sequence binomial testing (δ = 0.1) are compared on the official splits and on 1,000 random calibration/test re-splits. They are also validated on synthetic data with known ground truth (`scripts/sim_risk_control.py`).
- **Additional studies:**
  - perturbation validity across six families;
  - sensitivity of U to T, magnitude and seed;
  - Grad-CAM faithfulness (occlusion) and a model-randomisation sanity check;
  - background vs. foreground noise;
  - simulated triage;
  - decision-level analysis.

## 6. Installation

Requires Python ≥ 3.10; the published results used Python 3.13 on CPU.

```bash
git clone <this-repository-url> brain-tumor-mri-reliability
cd brain-tumor-mri-reliability
python -m venv .venv && source .venv/bin/activate
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu   # CPU wheel (optional)
pip install -r requirements.txt
pip install -e .
pytest -q                      # 39 tests, a few seconds
```

Alternatively, with conda: `conda env create -f environment.yml && conda activate mri-reliability && pip install -e .`

Run every command from the repository root. Paths are relative and are set by `configs/*.env`.

## 7. Reproducing the results

There are four levels, from cheapest to most expensive. Each level needs only the artefacts listed; see [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

| Level | What it reproduces | Needs | Command | Time (2-vCPU CPU) |
|---|---|---|---|---|
| **A. Verify** | Every number quoted in the manuscript; all 8 LaTeX tables | this repository only | `python -I scripts/verify_numbers.py`<br>`python -I scripts/verify_numbers_v2.py`<br>`python -I scripts/make_tables.py` | seconds |
| **B. Recompute statistics** | `results/*/analysis`, simulation, supplementary analyses, tables | this repository only (per-image outputs in `results/*/scores`) | `bash scripts/run_analysis.sh` | ≈ 40 min (estimated from the original run logs) |
| **C. Figures** | All 15 manuscript figures | raw images (`bash scripts/download_data.sh`); for Fig. 10, the Combined-7153 ResNet-18 s0 checkpoint | `bash scripts/run_figures.sh` | < 1 min after download |
| **D. Retrain and rescore** | Checkpoints, per-image outputs, perturbation and faithfulness studies | raw images, ImageNet-pretrained timm weights ([docs/MODELS.md](docs/MODELS.md)) | `bash scripts/run_training_and_scoring.sh sartaj`<br>`bash scripts/run_training_and_scoring.sh combined` | ≈ 10 h (from the original run logs) |

Level D is not bit-exact across machines, because of CPU non-determinism in convolution backward passes. The released checkpoints and per-image outputs are the reference.

### Manuscript figures and tables

| Item | Producing script | Main inputs |
|---|---|---|
| Fig. 1 (pipeline) | TikZ in `manuscript/sections/fig_pipeline.tex` | – |
| Fig. 2 (data overview) | `make_figures_v2.py` | manifests, cached test images, `results/supplementary/duplicate_structure.csv` |
| Fig. 3 (duplicate examples) | `make_figures.py` | `results/sartaj/data/neardup_pairs.csv`, SARTAJ images |
| Fig. 4 (AUROC forest), Fig. 5 (risk–coverage), Fig. 8 (U–S scatter), Fig. 9 (perturbation validity), Fig. 12 (risk control), Fig. 13 (triage), Fig. 15 (reliability diagrams) | `make_figures.py` | `results/*/analysis/*`, `results/simulation/*` |
| Fig. 6 (signal distributions), Fig. 7 (decision level), Fig. 10 (qualitative), Fig. 11 (high-confidence errors), Fig. 14 (examples) | `make_figures_v2.py` | `results/*/analysis/signals_*.pkl`, `results/*/scores/*_test.npz`, `results/supplementary/decision_level.csv`, cached test images |
| Tables I–VIII | `make_tables.py` | `results/*/analysis/*`, `results/simulation/*` |

`make_figures.py` also writes `fig_qualitative`, the qualitative figure from round 1. It is superseded by Fig. 10 (`fig_qualitative_v2`) and is not used in the current manuscript.

To build the PDF: `cd manuscript && pdflatex main && bibtex main && pdflatex main && pdflatex main`.

## 8. Validation performed for this release

All checks below were run on the repository as it appears here; details are in [docs/REPOSITORY_AUDIT.md](docs/REPOSITORY_AUDIT.md).

| Check | Result |
|---|---|
| Unit and regression tests | `pytest`: 39/39 passed |
| Number traces | 67/67 and 22/22 checks OK |
| Tables (`make_tables.py`) | `manuscript/tables/*.tex` and `results/reports/numbers.json` byte-identical to the released versions |
| Statistics pipeline (`analyze.py`, primary model, from the released scores) | AUROC, bootstrap CIs, AURC, AUPRC and nested-model statistics identical to the released files (max abs difference 0) |
| Data download and verification (`download_data.sh`) | both sources cloned at the pinned commits; 3,264 + 7,153 files, 0 missing, 0 checksum mismatches |
| Figures (`run_figures.sh`, from the freshly downloaded data) | all 15 figures pixel-identical to `manuscript/figures`; perturbation replay matches the stored logits (max abs diff 1.9·10⁻⁶) |
| Manuscript | compiles from `manuscript/` to the same 20-page text as `manuscript/manuscript.pdf` |

The full statistics run (level B with 1,000 re-splits for all models), the supplementary analysis and level D were **not** re-run inside this repository. They were run in the original project, which produced the released files.

## 9. Limitations

- **No patient identifiers.** Grouping near-duplicates reduces leakage but cannot guarantee patient-level separation. There is also no external, independent test site.
- **Overlapping, compiled sources.** Combined-7153 merges sources whose classes come from different origins. This permits source shortcuts; the pituitary noise effect is consistent with one, but a causal link is not established.
- **Limited scale.** There are 3 models per dataset with short CPU training (6–8 epochs), and seed-to-seed variation is comparable to the incremental effects studied. Only Grad-CAM is used as an attribution method. The data are 2-D single slices.
- **Simulated reader.** The triage analysis uses a simulated reader and is illustrative only.
- **Risk guarantees** assume exchangeability between calibration and deployment data. At α = 0.02 the certified coverage is often low.

## 10. Citation and licence

If you use this code or the released results, please cite the article (see [`CITATION.cff`](CITATION.cff); GitHub's "Cite this repository" button reads it). The bibliographic details will be updated after publication.

- **Code and derived result files:** MIT licence ([LICENSE](LICENSE)); scope in [LICENSE_SCOPE.md](LICENSE_SCOPE.md).
- **Manuscript, figures and PDF** (`manuscript/`): remain the authors' copyright and may become subject to the publisher's policy.
- **Datasets and pretrained weights:** keep their own licences.

**Acknowledgements.** We thank the creators of the source datasets:
- Bhuvaji et al. (SARTAJ);
- Cheng et al. (figshare);
- Hamada (Br35H);
- T. Backert (the Combined-7153 compilation).

The work builds on PyTorch, timm (pretrained weights) and the scientific Python stack.
