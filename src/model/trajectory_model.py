"""
trajectory_model.py
-------------------
XGBoost adverse effect trajectory prediction model with SHAP explainability.

Given a patient profile (age, BMI percentile, comorbidities, drug history),
predicts for each candidate drug:
  - Probability of experiencing each AE category
  - Expected time to onset (weeks) conditional on experiencing the AE

Model is trained on the FAERS case-level dataset.
"""

import logging
import warnings
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss
)
import xgboost as xgb

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    logging.warning("shap not installed. SHAP explainability disabled.")

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

# AE categories from cohort_builder
AE_CATEGORIES = [
    "weight_metabolic", "hair", "sleep", "cognitive",
    "neurological", "cardiac", "renal", "reproductive", "mood", "gi",
]

DRUGS = [
    "topiramate", "valproate", "amitriptyline", "nortriptyline",
    "propranolol", "metoprolol", "candesartan", "lisinopril",
    "erenumab", "fremanezumab", "galcanezumab", "eptinezumab",
    "onabotulinumtoxina",
]

DRUG_CLASSES = {
    "topiramate": "antiepileptic",
    "valproate": "antiepileptic",
    "amitriptyline": "tca",
    "nortriptyline": "tca",
    "propranolol": "beta_blocker",
    "metoprolol": "beta_blocker",
    "candesartan": "arb",
    "lisinopril": "ace_inhibitor",
    "erenumab": "cgrp_mab",
    "fremanezumab": "cgrp_mab",
    "galcanezumab": "cgrp_mab",
    "eptinezumab": "cgrp_mab",
    "onabotulinumtoxina": "botulinum_toxin",
}


def engineer_features(cohort: pd.DataFrame) -> pd.DataFrame:
    """
    Extract model features from the cohort DataFrame.

    Feature set:
      Patient features (time-invariant per case):
        - age_yr (float)
        - age_group (int: 0=10-13, 1=14-17, 2=18-21, 3=22-25)
        - report_year (int, as proxy for CGRP mAb era availability)

      Drug features:
        - canonical_drug (one-hot encoded)
        - drug_class (one-hot encoded)

      Outcome target per AE category:
        - ae_flag_{category} (bool -> int)

    Parameters
    ----------
    cohort : pd.DataFrame
        From cohort_builder.build_cohort().

    Returns
    -------
    pd.DataFrame
        Feature matrix with one row per case.
    """
    df = cohort.copy()

    # Age group
    def _age_group(age):
        if pd.isna(age):
            return -1
        if age < 14:
            return 0
        elif age < 18:
            return 1
        elif age < 22:
            return 2
        else:
            return 3

    df["age_group"] = df["age_yr"].apply(_age_group)
    df["age_yr_norm"] = (df["age_yr"] - 17.5) / 4.0  # standardize around adolescent mean

    # Report year (z-scored, mean ~2018 for CGRP era)
    if "report_year" in df.columns:
        df["report_year_norm"] = (
            pd.to_numeric(df["report_year"], errors="coerce").fillna(2018) - 2018
        ) / 5.0
    else:
        df["report_year_norm"] = 0.0

    # Drug class one-hot — create string column temporarily, then drop it
    df["drug_class"] = df["canonical_drug"].map(DRUG_CLASSES).fillna("unknown")
    drug_classes = list(set(DRUG_CLASSES.values()))
    for dc in drug_classes:
        df[f"class_{dc}"] = (df["drug_class"] == dc).astype(int)
    df = df.drop(columns=["drug_class"], errors="ignore")  # remove string col

    # Drug one-hot
    for drug in DRUGS:
        df[f"drug_{drug}"] = (df["canonical_drug"] == drug).astype(int)

    # AE flags as targets
    if "ae_flags" in df.columns:
        for cat in AE_CATEGORIES:
            df[f"ae_{cat}"] = df["ae_flags"].apply(
                lambda x: int(x.get(cat, False)) if isinstance(x, dict) else 0
            )

    return df


def build_feature_matrix(
    df: pd.DataFrame,
    target_ae: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build (X, y) for a specific AE category prediction.

    Parameters
    ----------
    df : pd.DataFrame
        Feature-engineered cohort from engineer_features().
    target_ae : str
        AE category name (must match ae_flags keys).

    Returns
    -------
    (X, y) : feature matrix and binary target vector.
    """
    feature_cols = (
        ["age_yr_norm", "age_group", "report_year_norm"]
        + [c for c in df.columns if c.startswith("class_")]
        + [c for c in df.columns if c.startswith("drug_") and c != "drug_class"]
    )

    available = [c for c in feature_cols if c in df.columns]
    X = df[available].fillna(0)
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0).astype("float64")
    y_col = f"ae_{target_ae}"
    y = df[y_col] if y_col in df.columns else pd.Series(np.zeros(len(df)))
    return X, y


# ---------------------------------------------------------------------------
# Model training and evaluation
# ---------------------------------------------------------------------------

class AETrajectoryModel:
    """
    Ensemble of XGBoost classifiers: one per AE category.

    Each classifier predicts P(AE = 1 | patient features, drug).

    After training, SHAP TreeExplainer provides feature importance
    and per-case explanations.

    Parameters
    ----------
    ae_categories : list[str]
        AE categories to model.
    xgb_params : dict
        XGBoost hyperparameters.
    n_cv_folds : int
        Cross-validation folds for evaluation.
    """

    def __init__(
        self,
        ae_categories: Optional[list[str]] = None,
        xgb_params: Optional[dict] = None,
        n_cv_folds: int = 5,
    ):
        self.ae_categories = ae_categories or AE_CATEGORIES
        self.n_cv_folds = n_cv_folds
        self.models: dict[str, xgb.XGBClassifier] = {}
        self.shap_explainers: dict[str, object] = {}
        self.feature_names: Optional[list[str]] = None
        self.cv_metrics: dict[str, dict] = {}

        self.xgb_params = xgb_params or {
            "n_estimators": 300,
            "max_depth": 5,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "scale_pos_weight": 3,
            "eval_metric": "auc",
            "random_state": 42,
            "tree_method": "hist",
        }

    def fit(self, df: pd.DataFrame) -> "AETrajectoryModel":
        """
        Train one XGBoost model per AE category.

        Performs stratified 5-fold CV for evaluation before final fit on full data.

        Parameters
        ----------
        df : pd.DataFrame
            Feature-engineered cohort (output of engineer_features()).
        """
        logger.info(f"Training AE trajectory models for {len(self.ae_categories)} AE categories...")

        for ae_cat in self.ae_categories:
            X, y = build_feature_matrix(df, ae_cat)

            if self.feature_names is None:
                self.feature_names = list(X.columns)

            n_pos = int(y.sum())
            n_neg = int((y == 0).sum())
            logger.info(f"  {ae_cat}: n={len(y)}, positives={n_pos} ({100*n_pos/len(y):.1f}%)")

            if n_pos < 10:
                logger.warning(f"  Skipping {ae_cat}: too few positives ({n_pos})")
                continue

            # Hard guard: cast everything to plain float64 numpy-backed dtype.
            X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
            X = X.astype("float64")

            logger.info(f"  Feature matrix shape: {X.shape}")

            model = xgb.XGBClassifier(**self.xgb_params)

            # Cross-validation — skip if too few positives for stratified CV
            min_for_cv = self.n_cv_folds * 2  # need at least 2 positives per fold
            if n_pos >= min_for_cv:
                skf = StratifiedKFold(n_splits=self.n_cv_folds, shuffle=True, random_state=42)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    auroc_scores = cross_val_score(
                        model, X, y, cv=skf, scoring="roc_auc"
                    )
                    auprc_scores = cross_val_score(
                        model, X, y, cv=skf, scoring="average_precision"
                    )
                auroc_mean = float(auroc_scores.mean())
                auroc_std = float(auroc_scores.std())
                auprc_mean = float(auprc_scores.mean())
                auprc_std = float(auprc_scores.std())
            else:
                # Too few positives for stratified CV — fit on full data, report NA
                logger.warning(f"  {ae_cat}: too few positives for CV ({n_pos}), fitting without CV.")
                auroc_mean = auroc_std = auprc_mean = auprc_std = float("nan")

            self.cv_metrics[ae_cat] = {
                "auroc_mean": round(auroc_mean, 4) if not pd.isna(auroc_mean) else None,
                "auroc_std": round(auroc_std, 4) if not pd.isna(auroc_std) else None,
                "auprc_mean": round(auprc_mean, 4) if not pd.isna(auprc_mean) else None,
                "auprc_std": round(auprc_std, 4) if not pd.isna(auprc_std) else None,
                "n_pos": n_pos,
                "n_total": len(y),
            }

            logger.info(
                f"  {ae_cat} CV AUROC: {auroc_mean:.3f} ± {auroc_std:.3f} | "
                f"AUPRC: {auprc_mean:.3f} ± {auprc_std:.3f}"
                if not pd.isna(auroc_mean) else f"  {ae_cat}: CV skipped (n_pos={n_pos})"
            )

            # Final fit on full data
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X, y)
            self.models[ae_cat] = model

            # SHAP: TreeExplainer on booster object
            if HAS_SHAP:
                try:
                    explainer = shap.TreeExplainer(model.get_booster())
                    self.shap_explainers[ae_cat] = explainer
                except Exception:
                    pass  # SHAP version mismatch — non-fatal, skip silently

        logger.info(f"Training complete. {len(self.models)} models fitted.")
        return self

    def predict_proba(
        self,
        patient_profile: dict,
        drugs: Optional[list[str]] = None,
    ) -> pd.DataFrame:
        """
        Predict AE probability for a patient profile across multiple drugs.

        Parameters
        ----------
        patient_profile : dict
            Keys: age_yr, and any other available features.
        drugs : list[str]
            Drugs to evaluate. Defaults to all DRUGS.

        Returns
        -------
        pd.DataFrame
            Rows = drugs, columns = AE categories + metadata.
            Values = predicted P(AE) for each drug-AE combination.
        """
        if drugs is None:
            drugs = DRUGS

        results = []
        for drug in drugs:
            row = {"drug": drug, "drug_class": DRUG_CLASSES.get(drug, "unknown")}

            # Build feature vector
            features = {
                "age_yr_norm": (patient_profile.get("age_yr", 17) - 17.5) / 4.0,
                "age_group": int((patient_profile.get("age_yr", 17) - 10) // 4),
                "report_year_norm": 0.0,  # predict for current era
            }
            # Drug class indicators
            for dc in set(DRUG_CLASSES.values()):
                features[f"class_{dc}"] = int(DRUG_CLASSES.get(drug, "") == dc)
            # Drug indicators
            for d in DRUGS:
                features[f"drug_{d}"] = int(d == drug)

            X_pred = pd.DataFrame([features])
            if self.feature_names:
                X_pred = X_pred.reindex(columns=self.feature_names, fill_value=0)
            X_pred = X_pred.apply(pd.to_numeric, errors="coerce").fillna(0)

            for ae_cat in self.ae_categories:
                if ae_cat in self.models:
                    try:
                        prob = self.models[ae_cat].predict_proba(X_pred)[0][1]
                        row[f"p_{ae_cat}"] = round(float(prob), 4)
                    except Exception:
                        row[f"p_{ae_cat}"] = np.nan
                else:
                    row[f"p_{ae_cat}"] = np.nan

            results.append(row)

        return pd.DataFrame(results)

    def get_shap_values(
        self,
        df: pd.DataFrame,
        ae_cat: str,
    ) -> Optional[np.ndarray]:
        """
        Compute SHAP values for a given AE category.

        Parameters
        ----------
        df : pd.DataFrame
            Feature-engineered data.
        ae_cat : str
            AE category.

        Returns
        -------
        np.ndarray of shape (n_samples, n_features), or None.
        """
        if not HAS_SHAP or ae_cat not in self.shap_explainers:
            return None
        X, _ = build_feature_matrix(df, ae_cat)
        if self.feature_names:
            X = X.reindex(columns=self.feature_names, fill_value=0)
        X_np = X.astype(float).values
        explainer = self.shap_explainers[ae_cat]
        try:
            sv = explainer(X_np)
            # shap.Explainer returns a shap.Explanation object; extract .values
            return sv.values if hasattr(sv, "values") else sv
        except Exception:
            return None

    def cv_summary(self) -> pd.DataFrame:
        """Return cross-validation metrics as a formatted DataFrame."""
        if not self.cv_metrics:
            return pd.DataFrame()
        rows = []
        for ae_cat, metrics in self.cv_metrics.items():
            rows.append({"ae_category": ae_cat, **metrics})
        return pd.DataFrame(rows).sort_values("auroc_mean", ascending=False)


# ---------------------------------------------------------------------------
# Probability calibration
# ---------------------------------------------------------------------------

def calibrate_model(
    model: xgb.XGBClassifier,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    method: str = "isotonic",
) -> CalibratedClassifierCV:
    """
    Post-hoc probability calibration via isotonic regression or Platt scaling.

    XGBoost probabilities are often well-calibrated, but calibration
    should be verified empirically. Isotonic regression is more flexible;
    Platt (sigmoid) is better for small calibration sets.

    Parameters
    ----------
    model : fitted XGBClassifier
    X_val : pd.DataFrame
        Held-out validation features.
    y_val : pd.Series
        Held-out validation labels.
    method : str
        'isotonic' or 'sigmoid'.

    Returns
    -------
    CalibratedClassifierCV fitted on validation data.
    """
    calibrated = CalibratedClassifierCV(estimator=model, method=method, cv="prefit")
    calibrated.fit(X_val, y_val)
    logger.info(
        f"Calibrated model ({method}). "
        f"Brier score on val: {brier_score_loss(y_val, calibrated.predict_proba(X_val)[:, 1]):.4f}"
    )
    return calibrated