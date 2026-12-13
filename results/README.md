# results/

These are the outputs of the original experimental runs. They are not regenerated for this release; they are the files the manuscript was written from. `scripts/verify_numbers*.py` traces every number in the text to them (67/67 and 22/22 checks).

| Path | Content | Produced by |
|---|---|---|
| `<ds>/data/manifest.csv`, `neardup_pairs.csv`, `data_audit.json` | Image list with checksums, duplicate groups and partitions; linked pairs; audit summary (docs/DATA.md) | `data_prep.py` |
| `<ds>/models/*_trainlog.json`, `SHA256SUMS.txt` | Training arguments and per-epoch metrics; checksums of the checkpoints (weights not in git, docs/MODELS.md) | `train.py` |
| `<ds>/scores/<tag>_{val,cal,test}.npz` | Per-image raw outputs: `y`, `logits_clean` (N,4), `mc_logits` (30,N,4), `pert_logits` (N,10,4), `cams` (N,11,h,w), raw Grad-CAM for clean + 10 perturbed inputs | `score.py` |
| `<ds>/analysis/signals_<tag>.pkl` | All derived per-image signals for val/cal/test (`raw`), fitted temperature (`T`), fusion coefficients (`coefs`) | `analyze.py` |
| `<ds>/analysis/failure_detection.csv` | AUROC/AUPRC/AURC/E-AURC, selective risk at 80/90% coverage, coverage at risk ≤2/5%, bootstrap CIs, per score and model | `analyze.py` |
| `<ds>/analysis/incremental.csv` | Nested LRTs, 5-fold CV AUROC, paired DeLong (Holm) results | `analyze.py` |
| `<ds>/analysis/correlation.csv` | Spearman / partial Spearman / Pearson between U, S and MSP (overall, within correct, within errors) | `analyze.py` |
| `<ds>/analysis/calibration.csv`, `classwise.csv` | Accuracy, ECE (with CI), NLL, Brier per predictive distribution; class-wise metrics | `analyze.py` |
| `<ds>/analysis/risk_control_single.csv`, `risk_control_splits.csv` | Version-1, plug-in and LTT rules on the official split; and on 1,000 random cal/test re-splits | `analyze.py` |
| `<ds>/analysis/workflow.csv` | Simulated triage (reader accuracy × correlation β × deferral fraction) | `analyze.py` |
| `<ds>/analysis/summary.json` | Per-model accuracies, temperatures, fusion coefficients | `analyze.py` |
| `sartaj/analysis/ensemble*.{csv,json}` | 3-seed deep ensemble | `ensemble.py` |
| `combined/analysis/perturbation_families_*`, `U_sensitivity_*`, `U_rank_agreement_*` | Perturbation validity and U sensitivity (500 test images) | `pert_study.py` |
| `combined/analysis/faithfulness_*` | Occlusion faithfulness and randomisation check | `faithfulness.py` |
| `combined/analysis/noise_shortcut_*` | Background vs. foreground noise flips and their confusion | `noise_shortcut.py` |
| `simulation/` | Synthetic risk-control validation and its configuration | `sim_risk_control.py` |
| `supplementary/` | Decision-level comparison, quadrants, flip-conditional AUROC, paired ΔAUROC, redundancy, fusion coefficients, LTT-accepted errors, duplicate structure, seed/architecture variability | `supplementary_analysis.py` |
| `reports/NUMBER_TRACE.md`, `NUMBER_TRACE_V2.md`, `numbers.json` | Number traces of the manuscript text; all table values | `verify_numbers*.py`, `make_tables.py` |

`<ds>` is `sartaj` or `combined`. Tags: `resnet18_s{0,1,2}` (SARTAJ), and `resnet18_s{0,1}` and `efficientnet_b0_s0` (Combined-7153). The held-out pool used for most statistics is cal ∪ test.

## Provenance

- **Same day as the original runs (25–26 Nov 2026):** scores, analysis, simulation and data files.
- **Computed from those files on 27 Nov 2026** for the revised manuscript, without any new training or inference: `supplementary/` and `reports/NUMBER_TRACE_V2.md`.
