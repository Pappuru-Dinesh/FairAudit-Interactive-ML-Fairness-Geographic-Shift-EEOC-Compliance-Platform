"""FairAudit: ML Fairness, Calibration, and EEOC / NYC Local Law 144 Auditing Engine."""

from .metrics import (
    bootstrap_audit_cis,
    compute_calibration_curve,
    compute_classification_metrics,
    compute_subgroup_audit,
    threshold_sweep,
)
from .mitigation import (
    apply_group_thresholds,
    compute_reweighing_weights,
    fit_fair_group_thresholds,
)

__all__ = [
    "apply_group_thresholds",
    "bootstrap_audit_cis",
    "compute_calibration_curve",
    "compute_classification_metrics",
    "compute_reweighing_weights",
    "compute_subgroup_audit",
    "fit_fair_group_thresholds",
    "threshold_sweep",
]
