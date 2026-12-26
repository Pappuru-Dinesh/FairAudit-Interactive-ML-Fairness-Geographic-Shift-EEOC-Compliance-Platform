"""Generate publication-grade PNG visualizations from verified FairAudit JSON results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
METRICS_PATH = ROOT_DIR / "results" / "metrics" / "audit_results.json"
FIG_DIR = ROOT_DIR / "results" / "figures"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 180,
    }
)

PALETTE = {
    "navy": "#1B365D",
    "teal": "#0D9488",
    "amber": "#D97706",
    "coral": "#DC2626",
    "indigo": "#4F46E5",
    "slate": "#64748B",
    "emerald": "#059669",
}


def fig1_model_comparison(data: dict) -> None:
    keys = ["logreg", "rf", "hgb", "mlp", "hgb_reweighed", "hgb_postproc"]
    short_names = [
        "Logistic\nRegression",
        "Random\nForest",
        "HistGrad\nBoosting",
        "Neural Net\n(MLP)",
        "HGB +\nReweighing",
        "HGB + Fair\nThresholds",
    ]
    models = data["models"]

    f1s = [models[k]["il_test"]["overall"]["f1"] for k in keys]
    aucs = [models[k]["il_test"]["overall"]["roc_auc"] for k in keys]
    sex_ir = [models[k]["il_test"]["axes"]["sex"]["min_impact_ratio"] for k in keys]
    race_ir = [models[k]["il_test"]["axes"]["race"]["min_impact_ratio"] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    x = np.arange(len(keys))
    w = 0.36

    b1 = ax1.bar(x - w / 2, aucs, w, label="ROC-AUC", color=PALETTE["navy"], alpha=0.92)
    b2 = ax1.bar(x + w / 2, f1s, w, label="F1-Score", color=PALETTE["teal"], alpha=0.92)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, fontsize=8.8)
    ax1.set_ylim(0.50, 1.00)
    ax1.set_ylabel("Score (Held-Out IL Test Set)")
    ax1.set_title("A. Predictive Utility Across Model Families", fontweight="bold", pad=22)
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2, fontsize=8.8)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

    b3 = ax2.bar(x - w / 2, sex_ir, w, label="Sex Impact Ratio", color=PALETTE["indigo"], alpha=0.9)
    b4 = ax2.bar(x + w / 2, race_ir, w, label="Race Impact Ratio", color=PALETTE["amber"], alpha=0.9)
    ax2.axhline(0.80, color=PALETTE["coral"], linestyle="--", linewidth=1.8, label="EEOC 4/5ths Threshold (0.80)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, fontsize=8.8)
    ax2.set_ylim(0.0, 1.12)
    ax2.set_ylabel("Minimum Impact Ratio (Selection Rate / Ref)")
    ax2.set_title("B. EEOC Four-Fifths Compliance (Unaware vs. Mitigated)", fontweight="bold", pad=22)
    ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3, fontsize=8.0)
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    fig.suptitle(
        "FairAudit Benchmark: U.S. Census ACSIncome (Illinois Held-Out Test, N = 10,053)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(FIG_DIR / "01_model_performance_vs_fairness.png", bbox_inches="tight")
    plt.close(fig)


def fig2_threshold_pareto(data: dict) -> None:
    hgb_sw = data["threshold_sweeps"]["hgb"]["il_test"]
    rw_sw = data["threshold_sweeps"]["hgb_reweighed"]["il_test"]

    ts = [r["threshold"] for r in hgb_sw]
    hgb_f1 = [r["overall"]["f1"] for r in hgb_sw]
    hgb_sex_ir = [r["axes"]["sex"]["min_impact_ratio"] for r in hgb_sw]
    hgb_race_ir = [r["axes"]["race"]["min_impact_ratio"] for r in hgb_sw]
    rw_f1 = [r["overall"]["f1"] for r in rw_sw]
    rw_race_ir = [r["axes"]["race"]["min_impact_ratio"] for r in rw_sw]
    rw_sex_ir = [r["axes"]["sex"]["min_impact_ratio"] for r in rw_sw]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    ax1.plot(ts, hgb_f1, label="HGB F1-Score", color=PALETTE["navy"], linewidth=2.3)
    ax1.plot(ts, hgb_sex_ir, label="HGB Sex Impact Ratio", color=PALETTE["indigo"], linewidth=2.0, linestyle="-.")
    ax1.plot(ts, hgb_race_ir, label="HGB Race Impact Ratio", color=PALETTE["amber"], linewidth=2.0)
    ax1.axhline(0.80, color=PALETTE["coral"], linestyle="--", linewidth=1.6, label="EEOC 0.80 Cutoff")
    ax1.axvline(0.50, color=PALETTE["slate"], linestyle=":", linewidth=1.3, label="Default t = 0.50")
    ax1.set_xlabel("Decision Threshold (t)")
    ax1.set_ylabel("Metric Value")
    ax1.set_ylim(0.0, 1.05)
    ax1.set_title("A. Standard HistGradientBoosting Threshold Dynamics", fontweight="bold", pad=10)
    ax1.legend(frameon=False, fontsize=8.3, loc="lower left")

    ax2.plot(hgb_f1, hgb_race_ir, "o-", markersize=3.5, label="Standard HGB (Race IR)", color=PALETTE["amber"], linewidth=2.0)
    ax2.plot(rw_f1, rw_race_ir, "s-", markersize=3.5, label="Reweighed HGB (Race IR)", color=PALETTE["teal"], linewidth=2.0)
    ax2.plot(hgb_f1, hgb_sex_ir, "^--", markersize=3.2, label="Standard HGB (Sex IR)", color=PALETTE["indigo"], alpha=0.8)
    ax2.plot(rw_f1, rw_sex_ir, "d--", markersize=3.2, label="Reweighed HGB (Sex IR)", color=PALETTE["emerald"], alpha=0.85)
    ax2.axhline(0.80, color=PALETTE["coral"], linestyle="--", linewidth=1.6, label="EEOC 0.80 Cutoff")

    # Mark Post-Processed Fair Threshold operating point
    pp = data["models"]["hgb_postproc"]["il_test"]
    ax2.scatter(
        [pp["overall"]["f1"]],
        [pp["axes"]["race"]["min_impact_ratio"]],
        s=130,
        marker="*",
        color=PALETTE["coral"],
        zorder=6,
        label=f"Post-Proc Fair Thresholds (F1={pp['overall']['f1']:.3f}, Race IR={pp['axes']['race']['min_impact_ratio']:.2f})",
    )
    ax2.set_xlabel("Overall F1-Score")
    ax2.set_ylabel("Minimum Impact Ratio")
    ax2.set_xlim(0.45, 0.82)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_title("B. Accuracy–Fairness Pareto Frontier (IL Test)", fontweight="bold", pad=10)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1", fontsize=7.6, loc="upper left", bbox_to_anchor=(0.01, 0.99))

    fig.suptitle(
        "Threshold Sensitivity & Pareto Trade-Offs Under Fairness-Through-Unawareness vs. Mitigation",
        fontsize=12.2,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(FIG_DIR / "02_threshold_pareto_frontier.png", bbox_inches="tight")
    plt.close(fig)


def fig3_intersectional_ood_shift(data: dict) -> None:
    hgb_il = data["models"]["hgb"]["il_test"]["axes"]["intersectional"]["groups"]
    hgb_ny = data["models"]["hgb"]["ny_ood"]["axes"]["intersectional"]["groups"]
    pp_il = data["models"]["hgb_postproc"]["il_test"]["axes"]["intersectional"]["groups"]
    pp_ny = data["models"]["hgb_postproc"]["ny_ood"]["axes"]["intersectional"]["groups"]

    groups = sorted(hgb_il.keys())
    short_labels = [g.replace(" / African American", "").replace(" / Multiracial", "") for g in groups]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), sharey=True)
    y = np.arange(len(groups))
    h = 0.36

    il_std = [hgb_il[g]["impact_ratio"] for g in groups]
    il_pp = [pp_il[g]["impact_ratio"] for g in groups]
    ny_std = [hgb_ny[g]["impact_ratio"] for g in groups]
    ny_pp = [pp_ny[g]["impact_ratio"] for g in groups]

    ax1.barh(y - h / 2, il_std, h, label="Standard HGB (t=0.50)", color=PALETTE["slate"], alpha=0.88)
    ax1.barh(y + h / 2, il_pp, h, label="Post-Proc Fair Thresholds", color=PALETTE["teal"], alpha=0.92)
    ax1.axvline(0.80, color=PALETTE["coral"], linestyle="--", linewidth=1.8, label="EEOC 0.80 Cutoff")
    ax1.set_yticks(y)
    ax1.set_yticklabels(short_labels, fontsize=9)
    ax1.set_xlim(0.0, 1.15)
    ax1.set_xlabel("Intersectional Impact Ratio (NYC Local Law 144)")
    ax1.set_title("A. In-Distribution: Illinois Held-Out Test (N = 10,053)", fontweight="bold", pad=24)
    ax1.legend(frameon=False, fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3)
    for idx in range(len(groups)):
        ax1.text(il_std[idx] + 0.015, y[idx] - h / 2, f"{il_std[idx]:.2f}", va="center", fontsize=7.5)
        ax1.text(il_pp[idx] + 0.015, y[idx] + h / 2, f"{il_pp[idx]:.2f}", va="center", fontsize=7.5, fontweight="bold")

    ax2.barh(y - h / 2, ny_std, h, label="Standard HGB (t=0.50)", color=PALETTE["slate"], alpha=0.88)
    ax2.barh(y + h / 2, ny_pp, h, label="Post-Proc Fair Thresholds (IL-Fitted)", color=PALETTE["indigo"], alpha=0.92)
    ax2.axvline(0.80, color=PALETTE["coral"], linestyle="--", linewidth=1.8, label="EEOC 0.80 Cutoff")
    ax2.set_xlim(0.0, 1.15)
    ax2.set_xlabel("Intersectional Impact Ratio (NYC Local Law 144)")
    ax2.set_title("B. Geographic Shift (OOD): New York ACS (N = 103,021)", fontweight="bold", pad=24)
    ax2.legend(frameon=False, fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3)
    for idx in range(len(groups)):
        ax2.text(ny_std[idx] + 0.015, y[idx] - h / 2, f"{ny_std[idx]:.2f}", va="center", fontsize=7.5)
        ax2.text(ny_pp[idx] + 0.015, y[idx] + h / 2, f"{ny_pp[idx]:.2f}", va="center", fontsize=7.5, fontweight="bold")

    fig.suptitle(
        "NYC Local Law 144 Intersectional Audit (Sex × Race): In-Distribution vs. Geographic Distribution Shift",
        fontsize=12.2,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(FIG_DIR / "03_nycll144_intersectional_shift.png", bbox_inches="tight")
    plt.close(fig)


def fig4_proxy_and_calibration(data: dict) -> None:
    imp = data["permutation_importance"][:8][::-1]
    labels = [x["label"] for x in imp]
    means = [x["importance_mean"] for x in imp]
    stds = [x["importance_std"] for x in imp]

    cal_race = data["models"]["hgb"]["il_test"]["calibration"]["by_race"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    y = np.arange(len(labels))
    ax1.barh(y, means, xerr=stds, color=PALETTE["navy"], alpha=0.9, capsize=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.set_xlabel("Permutation Importance (Δ ROC-AUC on Held-Out IL Test)")
    ax1.set_title("A. Top Non-Sensitive Features Acting as Demographic Proxies", fontweight="bold", pad=10)

    ax2.plot([0, 1], [0, 1], "k--", linewidth=1.2, alpha=0.7, label="Perfect Calibration")
    race_colors = {
        "White": PALETTE["navy"],
        "Asian": PALETTE["teal"],
        "Black / African American": PALETTE["coral"],
        "Other / Multiracial": PALETTE["amber"],
    }
    for grp, bins in cal_race.items():
        xs = [b["mean_predicted"] for b in bins]
        ys = [b["fraction_positive"] for b in bins]
        ece = data["models"]["hgb"]["il_test"]["axes"]["race"]["groups"][grp]["ece"]
        ax2.plot(xs, ys, "o-", linewidth=2.0, markersize=4.5, color=race_colors.get(grp, PALETTE["slate"]), label=f"{grp} (ECE={ece:.3f})")

    ax2.set_xlabel("Mean Predicted Probability")
    ax2.set_ylabel("Observed Fraction Positive (>$50K)")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.set_title("B. Subgroup Probability Calibration (HistGradientBoosting, IL Test)", fontweight="bold", pad=10)
    ax2.legend(frameon=False, fontsize=8.2, loc="upper left")

    fig.suptitle(
        "Diagnostic Explainability: Proxy Variable Drivers & Subgroup Calibration Reliability",
        fontsize=12.2,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(FIG_DIR / "04_proxy_importance_and_calibration.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(METRICS_PATH.read_text())
    fig1_model_comparison(data)
    fig2_threshold_pareto(data)
    fig3_intersectional_ood_shift(data)
    fig4_proxy_and_calibration(data)
    print(f"Generated 4 publication-grade figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
