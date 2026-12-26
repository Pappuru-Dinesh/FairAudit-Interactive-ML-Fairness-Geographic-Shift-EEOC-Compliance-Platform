"""Fairness mitigation strategies (Pre-Processing Reweighing & Post-Processing Thresholds).

All mitigation parameters (weights and per-group thresholds) are fitted strictly
on training or validation partitions to preserve zero test-set leakage.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import f1_score


def compute_reweighing_weights(
    y_train: np.ndarray | Sequence[int],
    groups_train: np.ndarray | Sequence[str],
) -> np.ndarray:
    """Compute Kamiran & Calders (2012) pre-processing reweighing sample weights.

    W(g, y) = [P(G = g) * P(Y = y)] / P(G = g, Y = y)
    Balances positive/negative label prevalence across demographic groups in training
    without altering labels or discarding records.
    """
    y = np.asarray(y_train, dtype=int)
    g = np.asarray(groups_train, dtype=str)
    n = len(y)
    weights = np.ones(n, dtype=float)

    for grp in np.unique(g):
        g_mask = g == grp
        p_g = float(np.mean(g_mask))
        for cls in (0, 1):
            y_mask = y == cls
            p_y = float(np.mean(y_mask))
            gy_mask = g_mask & y_mask
            p_gy = float(np.mean(gy_mask))
            if p_gy > 0:
                weights[gy_mask] = (p_g * p_y) / p_gy

    weights = weights / np.mean(weights)
    return weights


def fit_fair_group_thresholds(
    y_val: np.ndarray | Sequence[int],
    y_prob_val: np.ndarray | Sequence[float],
    groups_val: np.ndarray | Sequence[str],
    target_impact_ratio: float = 0.88,
    grid_step: float = 0.01,
) -> dict[str, float]:
    """Fit per-group decision thresholds on a validation set to satisfy EEOC 4/5ths.

    Uses empirical quantile intervals per group so even low-base-rate intersectional
    groups reliably reach the target selection-rate band [target_impact_ratio * ref_sr, ref_sr]
    while maximizing overall F1-score. A validation safety margin (e.g., 0.88 vs. statutory 0.80)
    helps preserve EEOC compliance under finite-sample test variance.
    """
    y = np.asarray(y_val, dtype=int)
    p = np.asarray(y_prob_val, dtype=float)
    g = np.asarray(groups_val, dtype=str)
    unique_groups = sorted(np.unique(g).tolist())

    global_base_rate = float(np.mean(y))
    candidate_ref_srs = np.linspace(
        max(0.20, global_base_rate - 0.12),
        min(0.75, global_base_rate + 0.18),
        16,
    )

    best_combo: dict[str, float] = {grp: 0.50 for grp in unique_groups}
    best_combo_f1 = -1.0
    fallback_combo: dict[str, float] = {grp: 0.50 for grp in unique_groups}
    fallback_ir = -1.0

    for ref_sr in candidate_ref_srs:
        min_sr = target_impact_ratio * ref_sr
        candidate_thresholds: dict[str, float] = {}
        preds = np.zeros_like(y)

        for grp in unique_groups:
            mask = g == grp
            p_g = p[mask]
            y_g = y[mask]

            # Exact quantile bounds achieving selection rate in [min_sr, ref_sr]
            t_low = float(np.quantile(p_g, max(0.0, 1.0 - ref_sr)))
            t_high = float(np.quantile(p_g, min(1.0, 1.0 - min_sr)))
            if t_low > t_high:
                t_low, t_high = t_high, t_low

            # Search thresholds inside [t_low, t_high] to maximize group F1
            cand_ts = np.unique(np.concatenate([np.linspace(t_low, t_high, 15), [t_low, t_high]]))
            best_t_g = t_low
            best_f1_g = -1.0
            for t in cand_ts:
                score = float(f1_score(y_g, (p_g >= t).astype(int), zero_division=0))
                if score > best_f1_g:
                    best_f1_g = score
                    best_t_g = float(t)

            candidate_thresholds[grp] = round(best_t_g, 4)
            preds[mask] = (p_g >= best_t_g).astype(int)

        srs = [float(np.mean(preds[g == grp])) for grp in unique_groups]
        actual_ir = min(srs) / max(srs) if max(srs) > 0 else 0.0
        overall_f1 = float(f1_score(y, preds, zero_division=0))

        if actual_ir > fallback_ir:
            fallback_ir = actual_ir
            fallback_combo = candidate_thresholds

        if actual_ir >= target_impact_ratio - 0.01 and overall_f1 > best_combo_f1:
            best_combo_f1 = overall_f1
            best_combo = candidate_thresholds

    return best_combo if best_combo_f1 >= 0 else fallback_combo


def apply_group_thresholds(
    y_prob: np.ndarray | Sequence[float],
    groups: np.ndarray | Sequence[str],
    thresholds: dict[str, float],
    default_threshold: float = 0.50,
) -> np.ndarray:
    """Apply fitted per-group thresholds to predicted probabilities."""
    p = np.asarray(y_prob, dtype=float)
    g = np.asarray(groups, dtype=str)
    preds = np.zeros(len(p), dtype=int)
    for grp in np.unique(g):
        mask = g == grp
        t = thresholds.get(str(grp), default_threshold)
        preds[mask] = (p[mask] >= t).astype(int)
    return preds
