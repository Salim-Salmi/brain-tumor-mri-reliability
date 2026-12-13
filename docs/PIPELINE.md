# Pipeline

Run every step from the repository root after `source configs/<dataset>.env`, which sets `MRI_ROOT`, `MRI_MANIFEST`, `MRI_RESULTS` and the other variables. `<R>` below stands for `$MRI_RESULTS` (`results/sartaj` or `results/combined`).

| # | Script | Purpose | Inputs | Outputs | Cost |
|---|---|---|---|---|---|
| 0 | `download_data.sh`, `verify_data.py` | Fetch both datasets at pinned commits; check MD5 against the manifests | internet | `data/raw/` | minutes |
| 1 | `data_prep.py --root $MRI_ROOT --out <R>/data` | Duplicate audit (MD5, pHash+dHash, union–find), group-aware 60/10/15/15 split (seed 2026) | raw images | `manifest.csv`, `neardup_pairs.csv`, `data_audit.json` | minutes (pairwise hashing) |
| 2 | `train.py --arch A --seed s --epochs E` | Fine-tune timm backbone; select epoch by validation NLL | images, ImageNet weights | `<R>/models/A_sS.pt`, `*_trainlog.json` | 0.3–0.7 h per model (2 vCPU) |
| 3 | `score.py --tag A_sS` | Per-image raw outputs for val/cal/test: clean logits, 30 MC-dropout passes, T=10 perturbed copies (generator seed 1000+s), Grad-CAM of the clean prediction for clean + perturbed inputs | checkpoint, images | `<R>/scores/A_sS_{val,cal,test}.npz` (`y`, `logits_clean`, `mc_logits`, `pert_logits`, `cams`) | 0.35–0.75 h per model |
| 4 | `analyze.py --tags ... --splits 1000` | Derive all signals; temperature scaling and fusions fitted on val; failure detection with bootstrap CIs, DeLong+Holm, nested LRT and 5-fold CV; correlations; calibration; class-wise metrics; risk control (official split + 1,000 re-splits); simulated triage | `<R>/scores/*.npz` | `<R>/analysis/`: `signals_<tag>.pkl`, `failure_detection.csv`, `incremental.csv`, `correlation.csv`, `calibration.csv`, `classwise.csv`, `risk_control_single.csv`, `risk_control_splits.csv`, `workflow.csv`, `summary.json` | ≈10–14 min per dataset |
| 5 | `ensemble.py` (SARTAJ) | 3-seed deep ensemble on the pool | `results/sartaj/scores/resnet18_s{0,1,2}_*.npz` | `ensemble.csv`, `ensemble_calibration.json` | seconds |
| 6 | `pert_study.py --mode families\|sensitivity` (`PERT_N=500`) | Perturbation validity (6 families × magnitudes, 5 draws) and sensitivity of U (T, magnitude, seed, Version-1 code path) | checkpoint, images | `perturbation_families_<tag>.csv`, `U_sensitivity_<tag>.csv`, `U_rank_agreement_<tag>.csv` | ≈1 h (families ≈ 40 min) |
| 7 | `faithfulness.py` | Occlusion faithfulness of Grad-CAM, model-randomisation sanity check | checkpoint, images | `faithfulness_<tag>.csv` | < 1 h |
| 8 | `noise_shortcut.py` | Background vs. foreground noise, prediction-flip confusion | checkpoint, images | `noise_shortcut_<tag>.csv`, `noise_shortcut_confusion_<tag>.json` | < 1 h |
| 9 | `sim_risk_control.py --reps 1000` | Synthetic validation of the Version-1, plug-in and LTT rules with known ground truth (seed 7) | none | `results/simulation/sim_risk_control.csv`, `sim_config.json` | minutes |
| 10 | `supplementary_analysis.py` | Decision-level comparison, stability×correctness quadrants, flip-conditional AUROC, paired ΔAUROC, redundancy, fusion coefficients, LTT-accepted errors, duplicate structure, seed/architecture variability | `signals_*.pkl`, manifests, analysis CSVs | `results/supplementary/*.csv` | ≈10 min |
| 11 | `make_tables.py` | Tables I–VIII | analysis, simulation | `manuscript/tables/*.tex`, `results/reports/numbers.json` | seconds |
| 12 | `make_figures.py`, `make_figures_v2.py` | Figures 2–15 (see README §7) | analysis, scores, supplementary, cached test images; Combined RN18-s0 checkpoint for the replay check | `manuscript/figures/*.{pdf,png}`, `replay_check.json` | < 1 min |
| 13 | `verify_numbers.py`, `verify_numbers_v2.py` | Recompute every number quoted in the text and compare with the manuscript value | results | `results/reports/NUMBER_TRACE*.md` | seconds |

## Shell drivers

| Script | Runs |
|---|---|
| `scripts/run_training_and_scoring.sh {sartaj,combined}` | steps 1 (only if the manifest is missing) and 2–3 for every tag in `MRI_TAGS`; for Combined-7153 also steps 6–8 |
| `scripts/run_analysis.sh` | steps 4, 5, 9, 10, 11, 13 |
| `scripts/run_figures.sh` | builds the image caches, then steps 12–13 |

The original runs used exactly these steps and settings. They were executed by machine-specific queue scripts that are not included (see `docs/REPOSITORY_AUDIT.md`).

## Library ↔ script map

| Library module | Used by |
|---|---|
| `data`, `models`, `explainability`, `perturbations` (via `common`) | `train`, `score`, `pert_study`, `faithfulness`, `noise_shortcut`, `make_figures*` |
| `signals` | `analyze`, `ensemble` |
| `calibration`, `failure_detection`, `selective_prediction` (via `metrics`) | `analyze`, `ensemble`, `sim_risk_control`, `make_figures` |
| `perturbations` directly (via `common.perturb`) | `make_figures_v2` (replay of the perturbed input in Fig. 10) |
