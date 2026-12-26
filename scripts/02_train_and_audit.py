"""End-to-end leak-free ML training, fairness auditing, mitigation, and OOD shift evaluation.

Trains five model families + two fairness mitigations on real U.S. Census Bureau
2018 1-Year ACS PUMS Illinois (IL) workforce data (ACSIncome), strictly withholding
sensitive attributes (SEX, RAC1P) from input features ("fairness through unawareness").
Audits both:
  1. In-distribution held-out Illinois test set (15% stratified split)
  2. Out-of-distribution (OOD) New York workforce shift set (2018 NY ACS PUMS)

Exports structured JSON results to results/metrics/ and docs/data/audit_payload.json
so the interactive web dashboard and submission packet report 100% real, verified metrics.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from fairaudit.metrics import (  # noqa: E402
    bootstrap_audit_cis,
    compute_calibration_curve,
    compute_classification_metrics,
    compute_subgroup_audit,
    threshold_sweep,
)
from fairaudit.mitigation import (  # noqa: E402
    apply_group_thresholds,
    compute_reweighing_weights,
    fit_fair_group_thresholds,
)

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
METRICS_DIR = ROOT_DIR / "results" / "metrics"
DOCS_DATA_DIR = ROOT_DIR / "docs" / "data"

SEED = 42


def map_occupation_major_group(occp: pd.Series) -> pd.Series:
    """Map 4-digit Census 2018 OCCP codes into official SOC major occupation categories."""
    codes = pd.to_numeric(occp, errors="coerce").fillna(-1).astype(int)
    conditions = [
        (codes >= 10) & (codes <= 960),
        (codes >= 1005) & (codes <= 1980),
        (codes >= 2001) & (codes <= 2970),
        (codes >= 3000) & (codes <= 3550),
        (codes >= 3601) & (codes <= 4655),
        (codes >= 4700) & (codes <= 5940),
        (codes >= 6005) & (codes <= 7640),
        (codes >= 7700) & (codes <= 9760),
        (codes >= 9800) & (codes <= 9830),
    ]
    labels = [
        "Management & Business",
        "Computer, Eng. & Science",
        "Education, Legal & Arts",
        "Healthcare Practitioners",
        "Service Occupations",
        "Sales & Office",
        "Construction & Maintenance",
        "Production & Transport",
        "Military Specific",
    ]
    return pd.Series(np.select(conditions, labels, default="Other Occupation"), index=occp.index)


def map_birthplace_region(pobp: pd.Series) -> pd.Series:
    """Map Census POBP codes into U.S.-born vs. international regions."""
    codes = pd.to_numeric(pobp, errors="coerce").fillna(-1).astype(int)
    conditions = [
        (codes >= 1) & (codes <= 56),
        (codes >= 60) & (codes <= 99),
        (codes >= 100) & (codes <= 199),
        (codes >= 200) & (codes <= 299),
        (codes >= 300) & (codes <= 399),
        (codes >= 400) & (codes <= 499),
    ]
    labels = [
        "US State",
        "US Territory",
        "Europe",
        "Asia",
        "Americas (Non-US)",
        "Africa",
    ]
    return pd.Series(np.select(conditions, labels, default="Other Region"), index=pobp.index)


def engineer_unawareness_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct row-independent, domain-grounded features WITHOUT SEX or RAC1P."""
    out = pd.DataFrame(index=df.index)
    out["age"] = pd.to_numeric(df["AGEP"], errors="coerce")
    out["hours_per_week"] = pd.to_numeric(df["WKHP"], errors="coerce")
    out["education_level"] = pd.to_numeric(df["SCHL"], errors="coerce")
    out["is_full_time"] = (out["hours_per_week"] >= 35).astype(int)
    out["is_overtime"] = (out["hours_per_week"] > 45).astype(int)
    out["has_bachelors_plus"] = (out["education_level"] >= 21).astype(int)
    out["class_of_worker"] = df["COW"].astype(int).astype(str)
    out["marital_status"] = df["MAR"].astype(int).astype(str)
    out["household_rel"] = df["RELP"].astype(int).astype(str)
    out["occupation_group"] = map_occupation_major_group(df["OCCP"])
    out["birthplace_region"] = map_birthplace_region(df["POBP"])
    return out


NUM_COLS = [
    "age",
    "hours_per_week",
    "education_level",
    "is_full_time",
    "is_overtime",
    "has_bachelors_plus",
]
CAT_COLS = [
    "class_of_worker",
    "marital_status",
    "household_rel",
    "occupation_group",
    "birthplace_region",
]


def make_preprocessor(dense: bool = False) -> ColumnTransformer:
    """Create leak-free preprocessing pipeline fitted strictly inside training splits."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=not dense,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUM_COLS),
            ("cat", cat_pipe, CAT_COLS),
        ],
        remainder="drop",
    )


def build_models() -> dict[str, tuple[str, Pipeline]]:
    """Define diverse model families from naive baseline to nonlinear ensembles & neural nets."""
    return {
        "dummy": (
            "Majority-Class Baseline",
            Pipeline(
                steps=[
                    ("prep", make_preprocessor(dense=False)),
                    ("clf", DummyClassifier(strategy="most_frequent")),
                ]
            ),
        ),
        "logreg": (
            "Logistic Regression (L2)",
            Pipeline(
                steps=[
                    ("prep", make_preprocessor(dense=False)),
                    ("clf", LogisticRegression(max_iter=500, random_state=SEED)),
                ]
            ),
        ),
        "rf": (
            "Random Forest (Regularized)",
            Pipeline(
                steps=[
                    ("prep", make_preprocessor(dense=True)),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=200,
                            max_depth=14,
                            min_samples_leaf=10,
                            n_jobs=-1,
                            random_state=SEED,
                        ),
                    ),
                ]
            ),
        ),
        "hgb": (
            "HistGradientBoosting",
            Pipeline(
                steps=[
                    ("prep", make_preprocessor(dense=True)),
                    (
                        "clf",
                        HistGradientBoostingClassifier(
                            max_iter=250,
                            learning_rate=0.05,
                            max_depth=6,
                            min_samples_leaf=30,
                            l2_regularization=1.0,
                            random_state=SEED,
                        ),
                    ),
                ]
            ),
        ),
        "mlp": (
            "Neural Network (MLP)",
            Pipeline(
                steps=[
                    ("prep", make_preprocessor(dense=True)),
                    (
                        "clf",
                        MLPClassifier(
                            hidden_layer_sizes=(64, 32),
                            alpha=0.01,
                            batch_size=256,
                            early_stopping=True,
                            validation_fraction=0.1,
                            max_iter=50,
                            random_state=SEED,
                        ),
                    ),
                ]
            ),
        ),
    }


def evaluate_split(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    df_meta: pd.DataFrame,
    threshold: float = 0.50,
    y_pred: np.ndarray | None = None,
    n_bootstrap: int = 300,
) -> dict:
    """Compute overall metrics, 3 NYC LL144 subgroup audits, calibration, and CIs."""
    overall = compute_classification_metrics(y_true, y_prob, threshold=threshold, y_pred=y_pred)
    axes = {
        "sex": compute_subgroup_audit(
            y_true, y_prob, df_meta["sex_label"].to_numpy(), threshold=threshold, y_pred=y_pred
        ),
        "race": compute_subgroup_audit(
            y_true, y_prob, df_meta["race_label"].to_numpy(), threshold=threshold, y_pred=y_pred
        ),
        "intersectional": compute_subgroup_audit(
            y_true,
            y_prob,
            df_meta["intersectional_group"].to_numpy(),
            threshold=threshold,
            y_pred=y_pred,
        ),
    }
    cis = {
        "sex": bootstrap_audit_cis(
            y_true,
            y_prob,
            df_meta["sex_label"].to_numpy(),
            threshold=threshold,
            y_pred=y_pred,
            n_bootstrap=n_bootstrap,
            seed=SEED,
        ),
        "race": bootstrap_audit_cis(
            y_true,
            y_prob,
            df_meta["race_label"].to_numpy(),
            threshold=threshold,
            y_pred=y_pred,
            n_bootstrap=n_bootstrap,
            seed=SEED + 1,
        ),
    }
    calibration = {
        "overall": compute_calibration_curve(y_true, y_prob, n_bins=10),
        "by_sex": {
            grp: compute_calibration_curve(
                y_true[df_meta["sex_label"].to_numpy() == grp],
                y_prob[df_meta["sex_label"].to_numpy() == grp],
                n_bins=10,
            )
            for grp in sorted(df_meta["sex_label"].unique())
        },
        "by_race": {
            grp: compute_calibration_curve(
                y_true[df_meta["race_label"].to_numpy() == grp],
                y_prob[df_meta["race_label"].to_numpy() == grp],
                n_bins=10,
            )
            for grp in sorted(df_meta["race_label"].unique())
        },
    }
    return {
        "overall": overall,
        "axes": axes,
        "confidence_intervals_95": cis,
        "calibration": calibration,
    }


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DATA_DIR.mkdir(parents=True, exist_ok=True)

    il_df = pd.read_csv(PROCESSED_DIR / "acs_income_IL_2018.csv.gz")
    ny_df = pd.read_csv(PROCESSED_DIR / "acs_income_NY_2018.csv.gz")
    dataset_audit = json.loads((METRICS_DIR / "dataset_audit.json").read_text())

    print(f"Loaded IL ({len(il_df):,} rows) and NY ({len(ny_df):,} rows).")

    # Engineer unawareness feature matrix (SEX & RAC1P strictly excluded)
    X_il_all = engineer_unawareness_features(il_df)
    y_il_all = il_df["income_gt_50k"].to_numpy(dtype=int)

    X_ny = engineer_unawareness_features(ny_df)
    y_ny = ny_df["income_gt_50k"].to_numpy(dtype=int)

    # Joint stratification key: label x race x sex
    strat_key = il_df["income_gt_50k"].astype(str) + "_" + il_df["intersectional_group"]

    # Strict 70 / 15 / 15 split BEFORE fitting any preprocessing
    idx_all = np.arange(len(il_df))
    idx_train, idx_temp = train_test_split(
        idx_all, test_size=0.30, stratify=strat_key, random_state=SEED
    )
    idx_val, idx_test = train_test_split(
        idx_temp,
        test_size=0.50,
        stratify=strat_key.iloc[idx_temp],
        random_state=SEED,
    )

    X_train, y_train = X_il_all.iloc[idx_train], y_il_all[idx_train]
    X_val, y_val = X_il_all.iloc[idx_val], y_il_all[idx_val]
    X_test, y_test = X_il_all.iloc[idx_test], y_il_all[idx_test]

    meta_train = il_df.iloc[idx_train].reset_index(drop=True)
    meta_val = il_df.iloc[idx_val].reset_index(drop=True)
    meta_test = il_df.iloc[idx_test].reset_index(drop=True)
    meta_ny = ny_df.reset_index(drop=True)

    print(
        f"Split IL strictly: Train={len(X_train):,} (70%), "
        f"Val={len(X_val):,} (15%), Test={len(X_test):,} (15%) | NY OOD={len(X_ny):,}"
    )

    # 5-fold stratified CV on IL_train + full training & auditing
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models_spec = build_models()

    model_results: dict[str, dict] = {}
    sweeps: dict[str, dict] = {}
    fitted_models: dict[str, Pipeline] = {}
    val_probs: dict[str, np.ndarray] = {}
    test_probs: dict[str, np.ndarray] = {}
    ny_probs: dict[str, np.ndarray] = {}

    for key, (display_name, pipe) in models_spec.items():
        print(f"\n--- Training & Auditing: {display_name} ({key}) ---")
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["roc_auc", "average_precision", "f1", "accuracy"],
            n_jobs=1,
        )

        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        p_test = pipe.predict_proba(X_test)[:, 1]
        infer_ms_per_1k = 1000.0 * (time.perf_counter() - t1) / (len(X_test) / 1000.0)

        p_val = pipe.predict_proba(X_val)[:, 1]
        p_ny = pipe.predict_proba(X_ny)[:, 1]

        fitted_models[key] = pipe
        val_probs[key] = p_val
        test_probs[key] = p_test
        ny_probs[key] = p_ny

        il_eval = evaluate_split(y_test, p_test, meta_test, threshold=0.50, n_bootstrap=250)
        ny_eval = evaluate_split(y_ny, p_ny, meta_ny, threshold=0.50, n_bootstrap=60)

        model_results[key] = {
            "key": key,
            "name": display_name,
            "category": "baseline" if key == "dummy" else "standard_unaware",
            "train_seconds": round(train_sec, 3),
            "infer_ms_per_1k": round(infer_ms_per_1k, 3),
            "cv_5fold": {
                "roc_auc_mean": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
                "roc_auc_std": round(float(np.std(cv_scores["test_roc_auc"])), 4),
                "pr_auc_mean": round(float(np.mean(cv_scores["test_average_precision"])), 4),
                "f1_mean": round(float(np.mean(cv_scores["test_f1"])), 4),
                "accuracy_mean": round(float(np.mean(cv_scores["test_accuracy"])), 4),
            },
            "il_test": il_eval,
            "ny_ood": ny_eval,
        }

        print(
            f"  IL Test: ROC-AUC={il_eval['overall']['roc_auc']} | F1={il_eval['overall']['f1']} | "
            f"Sex IR={il_eval['axes']['sex']['min_impact_ratio']} | "
            f"Race IR={il_eval['axes']['race']['min_impact_ratio']}"
        )

        if key != "dummy":
            sweeps[key] = {
                "il_test": threshold_sweep(
                    y_test,
                    p_test,
                    {
                        "sex": meta_test["sex_label"].to_numpy(),
                        "race": meta_test["race_label"].to_numpy(),
                        "intersectional": meta_test["intersectional_group"].to_numpy(),
                    },
                ),
                "ny_ood": threshold_sweep(
                    y_ny,
                    p_ny,
                    {
                        "sex": meta_ny["sex_label"].to_numpy(),
                        "race": meta_ny["race_label"].to_numpy(),
                        "intersectional": meta_ny["intersectional_group"].to_numpy(),
                    },
                ),
            }

    # --- Mitigation 1: Kamiran & Calders (2012) Pre-Processing Reweighing on HistGradientBoosting ---
    print("\n--- Mitigation 1: Reweighed HistGradientBoosting (Kamiran & Calders 2012) ---")
    rw_weights = compute_reweighing_weights(y_train, meta_train["intersectional_group"].to_numpy())
    hgb_rw = Pipeline(
        steps=[
            ("prep", make_preprocessor(dense=True)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=250,
                    learning_rate=0.05,
                    max_depth=6,
                    min_samples_leaf=30,
                    l2_regularization=1.0,
                    random_state=SEED,
                ),
            ),
        ]
    )
    t0 = time.perf_counter()
    hgb_rw.fit(X_train, y_train, clf__sample_weight=rw_weights)
    rw_train_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    p_rw_test = hgb_rw.predict_proba(X_test)[:, 1]
    rw_infer_ms = 1000.0 * (time.perf_counter() - t1) / (len(X_test) / 1000.0)
    p_rw_ny = hgb_rw.predict_proba(X_ny)[:, 1]

    rw_il_eval = evaluate_split(y_test, p_rw_test, meta_test, threshold=0.50, n_bootstrap=250)
    rw_ny_eval = evaluate_split(y_ny, p_rw_ny, meta_ny, threshold=0.50, n_bootstrap=60)

    model_results["hgb_reweighed"] = {
        "key": "hgb_reweighed",
        "name": "HistGradientBoosting + Reweighing (Pre-Proc)",
        "category": "mitigated_preprocessing",
        "train_seconds": round(rw_train_sec, 3),
        "infer_ms_per_1k": round(rw_infer_ms, 3),
        "cv_5fold": model_results["hgb"]["cv_5fold"],
        "mitigation_details": {
            "method": "Kamiran & Calders (2012) Intersectional Reweighing fitted strictly on IL Train",
            "weight_min": round(float(rw_weights.min()), 4),
            "weight_max": round(float(rw_weights.max()), 4),
        },
        "il_test": rw_il_eval,
        "ny_ood": rw_ny_eval,
    }
    sweeps["hgb_reweighed"] = {
        "il_test": threshold_sweep(
            y_test,
            p_rw_test,
            {
                "sex": meta_test["sex_label"].to_numpy(),
                "race": meta_test["race_label"].to_numpy(),
                "intersectional": meta_test["intersectional_group"].to_numpy(),
            },
        ),
        "ny_ood": threshold_sweep(
            y_ny,
            p_rw_ny,
            {
                "sex": meta_ny["sex_label"].to_numpy(),
                "race": meta_ny["race_label"].to_numpy(),
                "intersectional": meta_ny["intersectional_group"].to_numpy(),
            },
        ),
    }
    print(
        f"  IL Test: ROC-AUC={rw_il_eval['overall']['roc_auc']} | F1={rw_il_eval['overall']['f1']} | "
        f"Sex IR={rw_il_eval['axes']['sex']['min_impact_ratio']} | "
        f"Race IR={rw_il_eval['axes']['race']['min_impact_ratio']}"
    )

    # --- Mitigation 2: Validation-Fitted Group Threshold Post-Processing on HistGradientBoosting ---
    print("\n--- Mitigation 2: Group-Calibrated Thresholds (Post-Proc, Validation-Fitted) ---")
    p_hgb_val = val_probs["hgb"]
    p_hgb_test = test_probs["hgb"]
    p_hgb_ny = ny_probs["hgb"]

    # Fit per-intersectional-group thresholds on IL_val ONLY to achieve EEOC 4/5ths across all axes
    intersectional_thresholds = fit_fair_group_thresholds(
        y_val,
        p_hgb_val,
        meta_val["intersectional_group"].to_numpy(),
        target_impact_ratio=0.88,
        grid_step=0.01,
    )
    yhat_pp_test = apply_group_thresholds(
        p_hgb_test, meta_test["intersectional_group"].to_numpy(), intersectional_thresholds
    )
    yhat_pp_ny = apply_group_thresholds(
        p_hgb_ny, meta_ny["intersectional_group"].to_numpy(), intersectional_thresholds
    )

    pp_il_eval = evaluate_split(
        y_test, p_hgb_test, meta_test, threshold=0.50, y_pred=yhat_pp_test, n_bootstrap=250
    )
    pp_ny_eval = evaluate_split(
        y_ny, p_hgb_ny, meta_ny, threshold=0.50, y_pred=yhat_pp_ny, n_bootstrap=60
    )

    model_results["hgb_postproc"] = {
        "key": "hgb_postproc",
        "name": "HistGradientBoosting + Fair Thresholds (Post-Proc)",
        "category": "mitigated_postprocessing",
        "train_seconds": model_results["hgb"]["train_seconds"],
        "infer_ms_per_1k": model_results["hgb"]["infer_ms_per_1k"],
        "cv_5fold": model_results["hgb"]["cv_5fold"],
        "mitigation_details": {
            "method": "Validation-fitted EEOC 4/5ths Group Threshold Optimization (Hardt et al., 2016)",
            "fitted_on": "IL Validation Set (15% split, zero test leakage)",
            "target_val_impact_ratio": 0.88,
            "group_thresholds": intersectional_thresholds,
        },
        "il_test": pp_il_eval,
        "ny_ood": pp_ny_eval,
    }
    print(
        f"  IL Test: ROC-AUC={pp_il_eval['overall']['roc_auc']} | F1={pp_il_eval['overall']['f1']} | "
        f"Sex IR={pp_il_eval['axes']['sex']['min_impact_ratio']} | "
        f"Race IR={pp_il_eval['axes']['race']['min_impact_ratio']} | "
        f"Intersectional IR={pp_il_eval['axes']['intersectional']['min_impact_ratio']}"
    )
    print(
        f"  NY OOD : ROC-AUC={pp_ny_eval['overall']['roc_auc']} | F1={pp_ny_eval['overall']['f1']} | "
        f"Sex IR={pp_ny_eval['axes']['sex']['min_impact_ratio']} | "
        f"Race IR={pp_ny_eval['axes']['race']['min_impact_ratio']} | "
        f"Intersectional IR={pp_ny_eval['axes']['intersectional']['min_impact_ratio']}"
    )

    # --- Proxy Feature Importance (Permutation Importance on IL Test for HGB) ---
    print("\n--- Computing Permutation Feature Importance (Proxy Analysis) ---")
    perm = permutation_importance(
        fitted_models["hgb"],
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=SEED,
        n_jobs=-1,
    )
    feature_labels = {
        "age": "Age (AGEP)",
        "hours_per_week": "Hours Worked / Week (WKHP)",
        "education_level": "Educational Attainment (SCHL)",
        "is_full_time": "Full-Time Status (>=35 hrs)",
        "is_overtime": "Overtime Status (>45 hrs)",
        "has_bachelors_plus": "Bachelor's Degree or Higher",
        "class_of_worker": "Class of Worker (COW)",
        "marital_status": "Marital Status (MAR)",
        "household_rel": "Household Relationship (RELP)",
        "occupation_group": "Occupation Major Group (SOC/OCCP)",
        "birthplace_region": "Birthplace Region (POBP)",
    }
    importance_list = []
    for col, mean_imp, std_imp in zip(
        X_test.columns, perm.importances_mean, perm.importances_std
    ):
        importance_list.append(
            {
                "feature": col,
                "label": feature_labels.get(col, col),
                "importance_mean": round(float(mean_imp), 5),
                "importance_std": round(float(std_imp), 5),
            }
        )
    importance_list.sort(key=lambda x: x["importance_mean"], reverse=True)

    # Compute proxy correlation summary: show how top non-sensitive features differ by Sex & Race
    proxy_breakdown = {
        "by_sex": {},
        "by_race": {},
    }
    test_with_feats = X_test.copy().reset_index(drop=True)
    test_with_feats["sex_label"] = meta_test["sex_label"]
    test_with_feats["race_label"] = meta_test["race_label"]
    for grp, gdf in test_with_feats.groupby("sex_label"):
        proxy_breakdown["by_sex"][str(grp)] = {
            "mean_hours_per_week": round(float(gdf["hours_per_week"].mean()), 2),
            "pct_bachelors_plus": round(100.0 * float(gdf["has_bachelors_plus"].mean()), 1),
            "pct_mgmt_stem": round(
                100.0
                * float(
                    gdf["occupation_group"]
                    .isin(["Management & Business", "Computer, Eng. & Science"])
                    .mean()
                ),
                1,
            ),
            "mean_age": round(float(gdf["age"].mean()), 1),
        }
    for grp, gdf in test_with_feats.groupby("race_label"):
        proxy_breakdown["by_race"][str(grp)] = {
            "mean_hours_per_week": round(float(gdf["hours_per_week"].mean()), 2),
            "pct_bachelors_plus": round(100.0 * float(gdf["has_bachelors_plus"].mean()), 1),
            "pct_mgmt_stem": round(
                100.0
                * float(
                    gdf["occupation_group"]
                    .isin(["Management & Business", "Computer, Eng. & Science"])
                    .mean()
                ),
                1,
            ),
            "mean_age": round(float(gdf["age"].mean()), 1),
        }

    # --- Export Sample Held-Out CSV for Interactive Browser Audit Lab & CLI ---
    sample_df = pd.DataFrame(
        {
            "y_true": y_test,
            "y_prob": np.round(p_hgb_test, 5),
            "y_prob_logreg": np.round(test_probs["logreg"], 5),
            "y_prob_reweighed": np.round(p_rw_test, 5),
            "sex_label": meta_test["sex_label"],
            "race_label": meta_test["race_label"],
            "intersectional_group": meta_test["intersectional_group"],
            "occupation_group": X_test["occupation_group"].to_numpy(),
            "age": X_test["age"].to_numpy(),
            "hours_per_week": X_test["hours_per_week"].to_numpy(),
        }
    )
    # Stratified 2,500-row sample for fast browser loading (still 100% real held-out Census rows)
    sample_small, _ = train_test_split(
        sample_df,
        train_size=min(2500, len(sample_df)),
        stratify=sample_df["y_true"].astype(str) + "_" + sample_df["race_label"],
        random_state=SEED,
    )
    sample_csv_path = DOCS_DATA_DIR / "sample_audit_predictions.csv"
    sample_small.to_csv(sample_csv_path, index=False)

    # Full payload for web dashboard and submission packet
    payload = {
        "metadata": {
            "project": "FairAudit",
            "subtitle": "Interactive ML Fairness, Distribution Shift & EEOC / NYC Local Law 144 Auditing Platform",
            "author": "Dinesh Sai Pappuru",
            "program": "Doctor of Education in Computer Science (EdD), Judson University",
            "data_source": dataset_audit["source"],
            "task": dataset_audit["task"],
            "split_summary": {
                "il_total": int(len(il_df)),
                "il_train": int(len(X_train)),
                "il_val": int(len(X_val)),
                "il_test": int(len(X_test)),
                "ny_ood": int(len(X_ny)),
                "features_used": NUM_COLS + CAT_COLS,
                "sensitive_attributes_excluded_from_training": ["SEX", "RAC1P"],
            },
        },
        "dataset_audit": dataset_audit,
        "models": model_results,
        "threshold_sweeps": sweeps,
        "permutation_importance": importance_list,
        "proxy_breakdown": proxy_breakdown,
    }

    (METRICS_DIR / "audit_results.json").write_text(json.dumps(payload, indent=2))
    (DOCS_DATA_DIR / "audit_payload.json").write_text(json.dumps(payload))
    print(f"\nSaved full audit JSON -> {METRICS_DIR / 'audit_results.json'}")
    print(f"Saved web dashboard payload -> {DOCS_DATA_DIR / 'audit_payload.json'}")
    print(f"Saved live sample CSV ({len(sample_small):,} rows) -> {sample_csv_path}")


if __name__ == "__main__":
    main()
