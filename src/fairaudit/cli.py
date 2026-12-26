"""Command-line interface for running FairAudit on any binary classification CSV.

Example:
    PYTHONPATH=src .venv/bin/python -m fairaudit.cli \
        --input docs/data/sample_audit_predictions.csv \
        --label-col y_true \
        --prob-col y_prob \
        --group-col race_label \
        --threshold 0.50 \
        --out results/metrics/custom_audit.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .metrics import (
    bootstrap_audit_cis,
    compute_classification_metrics,
    compute_subgroup_audit,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fairaudit",
        description="Run an EEOC Four-Fifths / NYC Local Law 144 fairness audit on model predictions.",
    )
    parser.add_argument("--input", required=True, help="Path to CSV containing predictions.")
    parser.add_argument("--label-col", default="y_true", help="Ground-truth binary label column (0/1).")
    parser.add_argument("--prob-col", default="y_prob", help="Predicted probability column [0, 1].")
    parser.add_argument("--group-col", required=True, help="Demographic subgroup column to audit.")
    parser.add_argument("--threshold", type=float, default=0.50, help="Decision threshold (default: 0.50).")
    parser.add_argument("--bootstrap", type=int, default=200, help="Bootstrap resamples for 95% CIs (0 to disable).")
    parser.add_argument("--out", default=None, help="Optional path to write JSON audit report.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    df = pd.read_csv(args.input)

    for col in (args.label_col, args.prob_col, args.group_col):
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in {args.input}. Available: {list(df.columns)}")

    y_true = df[args.label_col].astype(int).to_numpy()
    y_prob = df[args.prob_col].astype(float).to_numpy()
    groups = df[args.group_col].astype(str).to_numpy()

    overall = compute_classification_metrics(y_true, y_prob, threshold=args.threshold)
    audit = compute_subgroup_audit(y_true, y_prob, groups, threshold=args.threshold)
    cis = (
        bootstrap_audit_cis(y_true, y_prob, groups, threshold=args.threshold, n_bootstrap=args.bootstrap)
        if args.bootstrap > 0
        else {}
    )

    report = {
        "input_file": str(args.input),
        "group_column": args.group_col,
        "overall": overall,
        "subgroup_audit": audit,
        "confidence_intervals_95": cis,
    }

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))

    status = "PASS (EEOC 4/5ths Compliant)" if audit["eeoc_four_fifths_compliant"] else "FAIL (Adverse Impact Detected)"
    print(f"FairAudit Report | {args.group_col} @ threshold={args.threshold:.2f}")
    print(f"  Overall: N={overall['n']:,} | ROC-AUC={overall['roc_auc']} | F1={overall['f1']} | Accuracy={overall['accuracy']}")
    print(f"  Compliance: {status} | Min Impact Ratio={audit['min_impact_ratio']:.4f} (Ref: {audit['reference_group']})")
    print(f"  Gaps: DP={audit['demographic_parity_diff']:.4f} | EO(TPR)={audit['equal_opportunity_diff']:.4f} | EqOdds={audit['equalized_odds_diff']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
