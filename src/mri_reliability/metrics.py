"""Backwards-compatible namespace: the original ``code/metrics.py`` split into
``calibration``, ``failure_detection`` and ``selective_prediction`` (function bodies unchanged)."""
from .calibration import ece, classwise_ece, nll, brier, fit_temperature
from .failure_detection import auroc_err, auprc_err, _midrank, delong_paired, bootstrap_ci
from .selective_prediction import (risk_coverage, aurc, eaurc, risk_at_coverage, coverage_at_risk,
                                   original_v1_threshold, ltt_selective_threshold, plugin_threshold,
                                   selective_stats)

__all__ = ["ece", "classwise_ece", "nll", "brier", "fit_temperature", "auroc_err", "auprc_err", "delong_paired",
           "bootstrap_ci", "risk_coverage", "aurc", "eaurc", "risk_at_coverage", "coverage_at_risk",
           "original_v1_threshold", "ltt_selective_threshold", "plugin_threshold", "selective_stats"]
