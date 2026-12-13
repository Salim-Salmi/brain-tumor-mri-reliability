"""mri_reliability: reliability signals, explanation stability and risk-controlled selective
classification for brain-tumour MRI classifiers.

Modules
-------
config                Paths and settings taken from environment variables (see ``configs/*.env``).
data                  Partition loading, input normalisation, seeding.
models                Backbone construction (timm) and Grad-CAM target layers.
perturbations         Input perturbation families used for U and S.
explainability        Batched Grad-CAM.
signals               Per-image reliability signals (MSP, entropy, MC dropout, U, S family).
calibration           ECE, NLL, Brier score, temperature scaling.
failure_detection     Error-detection AUROC/AUPRC, paired DeLong test, bootstrap CIs.
selective_prediction  Risk-coverage curves, AURC, Version-1 rule, plug-in rule, Learn-then-Test.
common, metrics       Backwards-compatible aggregations used by the original pipeline scripts.
"""
__version__ = "2.0.0"
