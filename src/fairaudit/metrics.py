"""Core classification, calibration, and algorithmic fairness auditing metrics.

Implements statutory compliance metrics aligned with:
  - U.S. EEOC Uniform Guidelines on Employee Selection Procedures (Four-Fifths Rule)
  - New York City Local Law 144 (Title 6 RCNY § 5-302 Bias Audit Reporting)
  - Academic algorithmic fairness literature (Demographic Parity, Equal Opportunity,
    Equalized Odds, Expected Calibration Error, and nonparametric bootstrap CIs)
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) with equal-width probability bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    if n == 0:
        return 0.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(y_prob[mask]))
            avg_acc = float(np.mean(y_true[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_calibration_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    """Return bin-level calibration coordinates for reliability diagrams."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(np.sum(mask))
        if count > 0:
            bins.append(
                {
                    "bin_low": round(float(lo), 2),
                    "bin_high": round(float(hi), 2),
                    "count": count,
                    "mean_predicted": round(float(np.mean(y_prob[mask])), 4),
                    "fraction_positive": round(float(np.mean(y_true[mask])), 4),
                }
            )
    return bins


def compute_classification_metrics(
    y_true: np.ndarray | Sequence[int],
    y_prob: np.ndarray | Sequence[float],
    threshold: float = 0.5,
    y_pred: np.ndarray | Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute comprehensive binary classification and calibration metrics."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    if y_pred is None:
        y_pred_arr = (y_prob_arr >= threshold).astype(int)
    else:
        y_pred_arr = np.asarray(y_pred, dtype=int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel()
    tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    tnr = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    has_both_classes = len(np.unique(y_true_arr)) == 2
    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if has_both_classes else float("nan")
    pr_auc = (
        float(average_precision_score(y_true_arr, y_prob_arr))
        if has_both_classes
        else float("nan")
    )

    return {
        "n": int(len(y_true_arr)),
        "threshold": round(float(threshold), 4),
        "base_rate": round(float(np.mean(y_true_arr)), 4),
        "selection_rate": round(float(np.mean(y_pred_arr)), 4),
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true_arr, y_pred_arr)), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "tpr": round(tpr, 4),
        "fpr": round(fpr, 4),
        "tnr": round(tnr, 4),
        "roc_auc": round(roc_auc, 4) if not np.isnan(roc_auc) else None,
        "pr_auc": round(pr_auc, 4) if not np.isnan(pr_auc) else None,
        "brier": round(float(brier_score_loss(y_true_arr, y_prob_arr)), 4),
        "ece": round(compute_ece(y_true_arr, y_prob_arr), 4),
        "confusion_matrix": {
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
        },
    }


def compute_subgroup_audit(
    y_true: np.ndarray | Sequence[int],
    y_prob: np.ndarray | Sequence[float],
    groups: np.ndarray | Sequence[str],
    threshold: float = 0.5,
    y_pred: np.ndarray | Sequence[int] | None = None,
    min_share_pct: float = 2.0,
) -> dict[str, Any]:
    """Perform a full subgroup fairness and EEOC / NYC Local Law 144 audit.

    Follows NYC Local Law 144 (Title 6 RCNY § 5-302):
      - Groups comprising >= 2% of total records are included in Impact Ratio
        determination; smaller strata are still reported for transparency with
        `eligible_ll144 = False`.
      - Reference group is the eligible group with the highest selection rate.
      - Impact Ratio = group_selection_rate / reference_selection_rate.
      - EEOC Four-Fifths compliance requires Impact Ratio >= 0.80.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    groups_arr = np.asarray(groups, dtype=str)
    if y_pred is None:
        y_pred_arr = (y_prob_arr >= threshold).astype(int)
    else:
        y_pred_arr = np.asarray(y_pred, dtype=int)

    total_n = len(y_true_arr)
    unique_groups = sorted(np.unique(groups_arr).tolist())

    per_group: dict[str, dict[str, Any]] = {}
    contingency_rows = []
    for g in unique_groups:
        mask = groups_arr == g
        g_n = int(np.sum(mask))
        share_pct = 100.0 * g_n / total_n if total_n > 0 else 0.0
        m = compute_classification_metrics(
            y_true_arr[mask],
            y_prob_arr[mask],
            threshold=threshold,
            y_pred=y_pred_arr[mask],
        )
        m["share_pct"] = round(share_pct, 2)
        m["eligible_ll144"] = bool(share_pct >= min_share_pct and g_n >= 30)
        per_group[g] = m
        selected = int(np.sum(y_pred_arr[mask] == 1))
        not_selected = int(g_n - selected)
        if g_n > 0:
            contingency_rows.append([selected, not_selected])

    # Determine reference group (highest selection rate among LL144-eligible groups)
    eligible = [g for g, d in per_group.items() if d["eligible_ll144"]]
    eval_groups = eligible if len(eligible) >= 2 else unique_groups

    ref_group = max(eval_groups, key=lambda g: per_group[g]["selection_rate"])
    ref_sel_rate = per_group[ref_group]["selection_rate"]

    for g, d in per_group.items():
        if ref_sel_rate > 0:
            ir = d["selection_rate"] / ref_sel_rate
        else:
            ir = 1.0
        d["impact_ratio"] = round(float(ir), 4)
        d["eeoc_four_fifths_pass"] = bool(ir >= 0.80)

    sel_rates = [per_group[g]["selection_rate"] for g in eval_groups]
    tprs = [per_group[g]["tpr"] for g in eval_groups]
    fprs = [per_group[g]["fpr"] for g in eval_groups]
    eces = [per_group[g]["ece"] for g in eval_groups]
    impact_ratios = [per_group[g]["impact_ratio"] for g in eval_groups]

    dp_diff = float(max(sel_rates) - min(sel_rates)) if sel_rates else 0.0
    eo_diff = float(max(tprs) - min(tprs)) if tprs else 0.0
    fpr_diff = float(max(fprs) - min(fprs)) if fprs else 0.0
    eq_odds_diff = max(eo_diff, fpr_diff)
    ece_gap = float(max(eces) - min(eces)) if eces else 0.0
    min_ir = float(min(impact_ratios)) if impact_ratios else 1.0
    worst_group = min(eval_groups, key=lambda g: per_group[g]["impact_ratio"])

    # Chi-square test of independence on predicted selection across groups
    chi2_stat, chi2_p = 0.0, 1.0
    if len(contingency_rows) >= 2:
        table = np.asarray(contingency_rows)
        if np.all(table.sum(axis=1) > 0) and np.all(table.sum(axis=0) > 0):
            chi2_stat, chi2_p, _, _ = stats.chi2_contingency(table)

    return {
        "reference_group": ref_group,
        "reference_selection_rate": round(float(ref_sel_rate), 4),
        "lowest_impact_group": worst_group,
        "min_impact_ratio": round(min_ir, 4),
        "eeoc_four_fifths_compliant": bool(min_ir >= 0.80),
        "demographic_parity_diff": round(dp_diff, 4),
        "equal_opportunity_diff": round(eo_diff, 4),
        "fpr_diff": round(fpr_diff, 4),
        "equalized_odds_diff": round(eq_odds_diff, 4),
        "calibration_ece_gap": round(ece_gap, 4),
        "selection_chi2": round(float(chi2_stat), 3),
        "selection_chi2_p": float(chi2_p),
        "eligible_group_count": len(eval_groups),
        "groups": per_group,
    }


def bootstrap_audit_cis(
    y_true: np.ndarray | Sequence[int],
    y_prob: np.ndarray | Sequence[float],
    groups: np.ndarray | Sequence[str],
    threshold: float = 0.5,
    y_pred: np.ndarray | Sequence[int] | None = None,
    n_bootstrap: int = 400,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute nonparametric percentile 95% confidence intervals via bootstrapping."""
    rng = np.random.default_rng(seed)
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    groups_arr = np.asarray(groups, dtype=str)
    y_pred_arr = (
        (y_prob_arr >= threshold).astype(int)
        if y_pred is None
        else np.asarray(y_pred, dtype=int)
    )

    n = len(y_true_arr)
    samples: dict[str, list[float]] = {
        "roc_auc": [],
        "pr_auc": [],
        "f1": [],
        "accuracy": [],
        "min_impact_ratio": [],
        "demographic_parity_diff": [],
        "equal_opportunity_diff": [],
        "equalized_odds_diff": [],
    }

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true_arr[idx]
        yp = y_prob_arr[idx]
        yhat = y_pred_arr[idx]
        gr = groups_arr[idx]
        if len(np.unique(yt)) < 2:
            continue
        overall = compute_classification_metrics(yt, yp, threshold=threshold, y_pred=yhat)
        audit = compute_subgroup_audit(yt, yp, gr, threshold=threshold, y_pred=yhat)
        if overall["roc_auc"] is not None:
            samples["roc_auc"].append(overall["roc_auc"])
        if overall["pr_auc"] is not None:
            samples["pr_auc"].append(overall["pr_auc"])
        samples["f1"].append(overall["f1"])
        samples["accuracy"].append(overall["accuracy"])
        samples["min_impact_ratio"].append(audit["min_impact_ratio"])
        samples["demographic_parity_diff"].append(audit["demographic_parity_diff"])
        samples["equal_opportunity_diff"].append(audit["equal_opportunity_diff"])
        samples["equalized_odds_diff"].append(audit["equalized_odds_diff"])

    cis: dict[str, dict[str, float]] = {}
    for metric, vals in samples.items():
        if vals:
            arr = np.asarray(vals, dtype=float)
            cis[metric] = {
                "ci_low": round(float(np.percentile(arr, 2.5)), 4),
                "ci_high": round(float(np.percentile(arr, 97.5)), 4),
            }
    return cis


def threshold_sweep(
    y_true: np.ndarray | Sequence[int],
    y_prob: np.ndarray | Sequence[float],
    group_axes: dict[str, np.ndarray | Sequence[str]],
    thresholds: Sequence[float] | None = None,
) -> list[dict[str, Any]]:
    """Sweep classification thresholds to trace accuracy-fairness Pareto trade-offs."""
    if thresholds is None:
        thresholds = [round(0.10 + 0.02 * i, 2) for i in range(41)]

    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    axes_arr = {k: np.asarray(v, dtype=str) for k, v in group_axes.items()}

    records: list[dict[str, Any]] = []
    for t in thresholds:
        overall = compute_classification_metrics(y_true_arr, y_prob_arr, threshold=t)
        axis_audits: dict[str, Any] = {}
        for axis_name, g_arr in axes_arr.items():
            audit = compute_subgroup_audit(y_true_arr, y_prob_arr, g_arr, threshold=t)
            axis_audits[axis_name] = {
                "reference_group": audit["reference_group"],
                "lowest_impact_group": audit["lowest_impact_group"],
                "min_impact_ratio": audit["min_impact_ratio"],
                "eeoc_four_fifths_compliant": audit["eeoc_four_fifths_compliant"],
                "demographic_parity_diff": audit["demographic_parity_diff"],
                "equal_opportunity_diff": audit["equal_opportunity_diff"],
                "equalized_odds_diff": audit["equalized_odds_diff"],
                "groups": {
                    g: {
                        "n": d["n"],
                        "share_pct": d["share_pct"],
                        "base_rate": d["base_rate"],
                        "selection_rate": d["selection_rate"],
                        "impact_ratio": d["impact_ratio"],
                        "eeoc_four_fifths_pass": d["eeoc_four_fifths_pass"],
                        "tpr": d["tpr"],
                        "fpr": d["fpr"],
                        "precision": d["precision"],
                        "f1": d["f1"],
                        "accuracy": d["accuracy"],
                        "eligible_ll144": d["eligible_ll144"],
                        "confusion_matrix": d["confusion_matrix"],
                    }
                    for g, d in audit["groups"].items()
                },
            }

        records.append(
            {
                "threshold": round(float(t), 2),
                "overall": {
                    "accuracy": overall["accuracy"],
                    "balanced_accuracy": overall["balanced_accuracy"],
                    "precision": overall["precision"],
                    "recall": overall["recall"],
                    "f1": overall["f1"],
                    "selection_rate": overall["selection_rate"],
                    "confusion_matrix": overall["confusion_matrix"],
                },
                "axes": axis_audits,
            }
        )
    return records
