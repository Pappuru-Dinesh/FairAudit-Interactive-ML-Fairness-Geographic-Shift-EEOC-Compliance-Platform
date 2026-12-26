"""Unit tests for the FairAudit metrics, mitigation, and CLI modules."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from fairaudit.cli import main as cli_main
from fairaudit.metrics import (
    bootstrap_audit_cis,
    compute_classification_metrics,
    compute_ece,
    compute_subgroup_audit,
    threshold_sweep,
)
from fairaudit.mitigation import (
    apply_group_thresholds,
    compute_reweighing_weights,
    fit_fair_group_thresholds,
)


def test_classification_metrics_exact_confusion_matrix() -> None:
    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_prob = np.array([0.9, 0.4, 0.8, 0.1, 0.7, 0.2])
    m = compute_classification_metrics(y_true, y_prob, threshold=0.5)
    assert m["confusion_matrix"] == {"tp": 2, "fp": 1, "tn": 2, "fn": 1}
    assert m["accuracy"] == pytest.approx(4 / 6, abs=1e-4)
    assert m["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert 0.0 <= m["ece"] <= 1.0


def test_eeoc_four_fifths_rule_flags_adverse_impact() -> None:
    # Group A: 80% selection rate (40/50); Group B: 40% selection rate (20/50) -> IR = 0.50 < 0.80
    y_true = np.array([1] * 50 + [0] * 50)
    y_prob = np.concatenate([
        np.array([0.9] * 40 + [0.1] * 10),
        np.array([0.9] * 20 + [0.1] * 30),
    ])
    groups = np.array(["Group A"] * 50 + ["Group B"] * 50)

    audit = compute_subgroup_audit(y_true, y_prob, groups, threshold=0.5)
    assert audit["reference_group"] == "Group A"
    assert audit["min_impact_ratio"] == pytest.approx(0.50, abs=1e-4)
    assert audit["eeoc_four_fifths_compliant"] is False
    assert audit["demographic_parity_diff"] == pytest.approx(0.40, abs=1e-4)


def test_kamiran_calders_reweighing_balances_expectation() -> None:
    rng = np.random.default_rng(7)
    y = np.array([1] * 80 + [0] * 20 + [1] * 30 + [0] * 70)
    g = np.array(["A"] * 100 + ["B"] * 100)
    w = compute_reweighing_weights(y, g)
    assert np.mean(w) == pytest.approx(1.0, abs=1e-6)
    # Weighted positive rate should be identical across groups A and B
    pos_rate_a = np.sum(w[(g == "A") & (y == 1)]) / np.sum(w[g == "A"])
    pos_rate_b = np.sum(w[(g == "B") & (y == 1)]) / np.sum(w[g == "B"])
    assert pos_rate_a == pytest.approx(pos_rate_b, abs=1e-6)
    assert rng.random() >= 0


def test_post_processing_threshold_optimizer_achieves_eeoc() -> None:
    rng = np.random.default_rng(123)
    n = 600
    g = np.array(["High"] * 300 + ["Low"] * 300)
    p = np.concatenate([
        rng.uniform(0.35, 0.95, 300),
        rng.uniform(0.10, 0.70, 300),
    ])
    y = (p + rng.normal(0, 0.12, n) >= 0.5).astype(int)

    thresholds = fit_fair_group_thresholds(y, p, g, target_impact_ratio=0.84)
    preds = apply_group_thresholds(p, g, thresholds)
    audit = compute_subgroup_audit(y, p, g, y_pred=preds)
    assert audit["eeoc_four_fifths_compliant"] is True
    assert audit["min_impact_ratio"] >= 0.80


def test_threshold_sweep_and_bootstrap_cis() -> None:
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=120)
    p = np.clip(0.35 + 0.35 * y + rng.normal(0, 0.2, size=120), 0.01, 0.99)
    g = np.array(["M"] * 60 + ["F"] * 60)

    sweep = threshold_sweep(y, p, {"sex": g}, thresholds=[0.3, 0.5, 0.7])
    assert len(sweep) == 3
    assert sweep[0]["overall"]["selection_rate"] >= sweep[2]["overall"]["selection_rate"]

    cis = bootstrap_audit_cis(y, p, g, threshold=0.5, n_bootstrap=30, seed=42)
    assert cis["roc_auc"]["ci_low"] <= cis["roc_auc"]["ci_high"]


def test_cli_end_to_end(tmp_path: Path) -> None:
    csv_path = tmp_path / "preds.csv"
    out_path = tmp_path / "report.json"
    pd.DataFrame(
        {
            "y_true": [1, 1, 0, 0] * 20,
            "y_prob": [0.85, 0.75, 0.25, 0.15] * 20,
            "group": (["A", "A", "A", "A", "B", "B", "B", "B"] * 10),
        }
    ).to_csv(csv_path, index=False)

    rc = cli_main(
        [
            "--input",
            str(csv_path),
            "--group-col",
            "group",
            "--threshold",
            "0.5",
            "--bootstrap",
            "20",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    report = json.loads(out_path.read_text())
    assert report["subgroup_audit"]["eeoc_four_fifths_compliant"] is True
    assert compute_ece(np.array([0, 1]), np.array([0.0, 1.0])) == pytest.approx(0.0)
