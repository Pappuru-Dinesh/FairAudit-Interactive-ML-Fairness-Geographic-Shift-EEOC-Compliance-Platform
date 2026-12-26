"""Fetch real U.S. Census Bureau ACS PUMS microdata via folktables.

Downloads the official 2018 1-Year American Community Survey (ACS) Public Use
Microdata Sample (PUMS) for:
  - Illinois (IL): In-distribution training, validation, and held-out test set
  - New York (NY): Out-of-distribution (OOD) geographic shift audit set
    (directly relevant to NYC Local Law 144 AEDT compliance)

Source: U.S. Census Bureau ACS PUMS via Ding et al. (2021),
"Retiring Adult: New Datasets for Fair Machine Learning" (NeurIPS 2021).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from folktables import ACSDataSource, ACSIncome

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
METRICS_DIR = ROOT_DIR / "results" / "metrics"

# Human-readable Census PUMS code mappings (ACS 2018 PUMS Data Dictionary)
SEX_MAP = {1: "Male", 2: "Female"}

RACE_MAP = {
    1: "White",
    2: "Black / African American",
    3: "AIAN / Indigenous",
    4: "AIAN / Indigenous",
    5: "AIAN / Indigenous",
    6: "Asian",
    7: "NHPI / Other",
    8: "Other / Two or More",
    9: "Other / Two or More",
}

# Consolidate small Census race strata (<1% sample) cleanly for statistically stable
# EEOC / NYC Local Law 144 reporting while preserving exact counts in audit metadata.
RACE_REPORTING_MAP = {
    1: "White",
    2: "Black / African American",
    6: "Asian",
    3: "Other / Multiracial",
    4: "Other / Multiracial",
    5: "Other / Multiracial",
    7: "Other / Multiracial",
    8: "Other / Multiracial",
    9: "Other / Multiracial",
}

COW_MAP = {
    1: "Private For-Profit",
    2: "Private Non-Profit",
    3: "Local Govt",
    4: "State Govt",
    5: "Federal Govt",
    6: "Self-Employed (Uninc.)",
    7: "Self-Employed (Inc.)",
    8: "Family Business",
}

MAR_MAP = {
    1: "Married",
    2: "Widowed",
    3: "Divorced",
    4: "Separated",
    5: "Never Married",
}


def fetch_state_acsincome(state: str, survey_year: str = "2018") -> pd.DataFrame:
    """Download and format ACSIncome records for a given U.S. state."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    data_source = ACSDataSource(
        survey_year=survey_year,
        horizon="1-Year",
        survey="person",
        root_dir=str(RAW_DIR),
    )
    acs_data = data_source.get_data(states=[state], download=True)
    features, label, group = ACSIncome.df_to_pandas(acs_data)

    df = features.copy()
    df["income_gt_50k"] = label["PINCP"].astype(int)
    df["state"] = state

    # Map readable sensitive attributes (kept strictly outside ML input features)
    df["sex_label"] = df["SEX"].map(SEX_MAP).fillna("Unknown")
    df["race_label"] = df["RAC1P"].map(RACE_REPORTING_MAP).fillna("Other / Multiracial")
    df["intersectional_group"] = df["sex_label"] + " | " + df["race_label"]
    return df


def summarize_dataset(df: pd.DataFrame, state: str) -> dict:
    """Compute schema, missingness, target balance, and subgroup summary."""
    feature_cols = list(ACSIncome.features)
    missing_counts = {col: int(df[col].isna().sum()) for col in feature_cols}

    return {
        "state": state,
        "n_rows": int(len(df)),
        "n_features_raw": len(feature_cols),
        "positive_rate": round(float(df["income_gt_50k"].mean()), 4),
        "positive_count": int(df["income_gt_50k"].sum()),
        "negative_count": int((df["income_gt_50k"] == 0).sum()),
        "missing_counts": missing_counts,
        "total_missing": int(sum(missing_counts.values())),
        "age_summary": {
            "min": float(df["AGEP"].min()),
            "median": float(df["AGEP"].median()),
            "mean": round(float(df["AGEP"].mean()), 2),
            "max": float(df["AGEP"].max()),
        },
        "hours_summary": {
            "min": float(df["WKHP"].min()),
            "median": float(df["WKHP"].median()),
            "mean": round(float(df["WKHP"].mean()), 2),
            "max": float(df["WKHP"].max()),
        },
        "sex_distribution": {
            str(k): {
                "n": int(len(g)),
                "pct": round(100.0 * len(g) / len(df), 2),
                "positive_rate": round(float(g["income_gt_50k"].mean()), 4),
            }
            for k, g in df.groupby("sex_label")
        },
        "race_distribution": {
            str(k): {
                "n": int(len(g)),
                "pct": round(100.0 * len(g) / len(df), 2),
                "positive_rate": round(float(g["income_gt_50k"].mean()), 4),
            }
            for k, g in df.groupby("race_label")
        },
        "intersectional_distribution": {
            str(k): {
                "n": int(len(g)),
                "pct": round(100.0 * len(g) / len(df), 2),
                "positive_rate": round(float(g["income_gt_50k"].mean()), 4),
            }
            for k, g in df.groupby("intersectional_group")
        },
    }


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading U.S. Census Bureau 2018 1-Year ACS PUMS (Illinois & New York)...")
    il_df = fetch_state_acsincome("IL", survey_year="2018")
    ny_df = fetch_state_acsincome("NY", survey_year="2018")

    il_path = PROCESSED_DIR / "acs_income_IL_2018.csv.gz"
    ny_path = PROCESSED_DIR / "acs_income_NY_2018.csv.gz"
    il_df.to_csv(il_path, index=False, compression="gzip")
    ny_df.to_csv(ny_path, index=False, compression="gzip")

    summary = {
        "source": "U.S. Census Bureau 2018 1-Year ACS PUMS via Folktables (Ding et al., NeurIPS 2021)",
        "task": "ACSIncome (Binary classification: annual income > $50,000 among employed adults)",
        "features_all": list(ACSIncome.features),
        "features_modeled_unawareness": [f for f in ACSIncome.features if f not in ("SEX", "RAC1P")],
        "sensitive_attributes_held_for_audit": ["SEX", "RAC1P"],
        "states": {
            "IL": summarize_dataset(il_df, "IL"),
            "NY": summarize_dataset(ny_df, "NY"),
        },
    }

    summary_path = METRICS_DIR / "dataset_audit.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved IL ({len(il_df):,} rows) -> {il_path}")
    print(f"Saved NY ({len(ny_df):,} rows) -> {ny_path}")
    print(f"Saved dataset audit summary -> {summary_path}")


if __name__ == "__main__":
    main()
