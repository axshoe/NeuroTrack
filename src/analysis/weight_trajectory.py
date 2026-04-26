"""
weight_trajectory.py
--------------------
Linear mixed-effects model for weight trajectory analysis.

Fits per-drug weight change rates (kg/month) using MIMIC-IV longitudinal
weight measurements. Accounts for between-patient variability via random
intercepts and random slopes.

Model specification:
    weight_{ij} = (β_0 + b_{0i}) + (β_drug + b_{1i}) * time_{ij} + ε_{ij}

where i indexes patients, j indexes measurements, β_drug is the
fixed-effect slope for each drug, and b_{0i}, b_{1i} are patient-level
random effects. ε_{ij} ~ N(0, σ²).

Estimated via REML (Restricted Maximum Likelihood) using statsmodels.

Reference: Laird, N.M. & Ware, J.H. (1982). Random-effects models for
longitudinal data. Biometrics, 38(4), 963-974.
"""

import logging
import warnings
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

try:
    import statsmodels.formula.api as smf
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False
    logging.warning("statsmodels not installed. Weight trajectory analysis unavailable.")

logger = logging.getLogger(__name__)


def prepare_weight_data(
    prescriptions: pd.DataFrame,
    weights: pd.DataFrame,
    min_measurements: int = 3,
    max_follow_up_days: int = 365,
) -> pd.DataFrame:
    """
    Merge prescription start dates with longitudinal weight measurements.

    For each patient-drug pair, computes time-since-drug-start for each
    weight measurement and converts weight to kg where possible.

    Parameters
    ----------
    prescriptions : pd.DataFrame
        MIMIC-IV prescriptions table with canonical_drug and starttime.
    weights : pd.DataFrame
        MIMIC-IV OMR weight measurements with subject_id, chartdate, result_value_num.
    min_measurements : int
        Minimum weight measurements per patient to include.
    max_follow_up_days : int
        Maximum follow-up window (days) after drug start.

    Returns
    -------
    DataFrame with: subject_id, canonical_drug, time_months (float),
    weight_kg (float), ready for LME fitting.
    """
    if prescriptions.empty or weights.empty:
        logger.warning("Empty prescriptions or weights; returning empty DataFrame.")
        return pd.DataFrame()

    # First prescription per patient per drug
    rx_first = (
        prescriptions.sort_values("starttime")
        .drop_duplicates(subset=["subject_id", "canonical_drug"], keep="first")
        [["subject_id", "canonical_drug", "starttime"]]
    )

    # Merge weights with prescription start
    weights_clean = weights.copy()
    weights_clean["subject_id"] = weights_clean["subject_id"].astype(str)
    rx_first["subject_id"] = rx_first["subject_id"].astype(str)

    merged = weights_clean.merge(rx_first, on="subject_id", how="inner")

    # Time since drug start (months)
    merged["chartdate"] = pd.to_datetime(merged["chartdate"])
    merged["starttime"] = pd.to_datetime(merged["starttime"])
    merged["time_days"] = (merged["chartdate"] - merged["starttime"]).dt.days
    merged["time_months"] = merged["time_days"] / 30.4375

    # Filter: only post-start measurements within follow-up window
    merged = merged[
        (merged["time_days"] >= 0) &
        (merged["time_days"] <= max_follow_up_days)
    ]

    # Weight in kg
    # MIMIC OMR stores in kg by default; convert lbs if needed
    merged["weight_kg"] = merged["result_value_num"].where(
        merged["result_name"].str.lower().str.contains("kg|bmi", na=False),
        other=merged["result_value_num"] * 0.453592,  # lbs to kg
    )
    # Exclude implausible weights
    merged = merged[
        (merged["weight_kg"] >= 20) & (merged["weight_kg"] <= 250)
    ]

    # Require minimum measurements per patient
    patient_counts = merged.groupby("subject_id")["weight_kg"].count()
    valid_patients = patient_counts[patient_counts >= min_measurements].index
    merged = merged[merged["subject_id"].isin(valid_patients)]

    logger.info(
        f"Weight trajectory data: {len(merged):,} observations, "
        f"{merged['subject_id'].nunique():,} patients, "
        f"{merged['canonical_drug'].nunique()} drugs"
    )
    return merged[["subject_id", "canonical_drug", "time_months", "weight_kg"]].reset_index(drop=True)


def fit_lme_weight_trajectories(
    weight_data: pd.DataFrame,
    reference_drug: str = "propranolol",
) -> pd.DataFrame:
    """
    Fit linear mixed-effects model for weight trajectory per drug.

    Model: weight_kg ~ time_months * canonical_drug + (1 + time_months | subject_id)

    The interaction term gives the drug-specific slope (kg/month change).

    Parameters
    ----------
    weight_data : pd.DataFrame
        Output of prepare_weight_data().
    reference_drug : str
        Reference drug for dummy coding (intercept = this drug's trajectory).

    Returns
    -------
    DataFrame with drug, beta (kg/month), se, ci_lower, ci_upper, p_value.
    """
    if not HAS_STATSMODELS:
        raise ImportError("statsmodels required for LME fitting.")

    if weight_data.empty:
        logger.warning("Empty weight data.")
        return pd.DataFrame()

    # Dummy-code drug with reference_drug as baseline
    drugs = weight_data["canonical_drug"].unique()
    logger.info(f"Fitting LME for {len(drugs)} drugs, reference={reference_drug}")

    # Create dummy variables
    weight_data = weight_data.copy()
    for drug in drugs:
        if drug != reference_drug:
            weight_data[f"drug_{drug}"] = (weight_data["canonical_drug"] == drug).astype(float)

    # Interaction terms with time
    drug_cols = [f"drug_{d}" for d in drugs if d != reference_drug]
    for col in drug_cols:
        weight_data[f"{col}_x_time"] = weight_data[col] * weight_data["time_months"]

    # Build formula
    fixed_effects = " + ".join(
        [f"{col} + {col}_x_time" for col in drug_cols]
    )
    formula = f"weight_kg ~ time_months + {fixed_effects}"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = smf.mixedlm(
                formula,
                weight_data,
                groups=weight_data["subject_id"],
                re_formula="~time_months",  # random slope + intercept
            )
            result = model.fit(method="lbfgs", reml=True)
        except Exception as e:
            logger.error(f"LME fitting failed: {e}")
            # Fall back to OLS for each drug (simpler, less accurate)
            return _fallback_ols_trajectories(weight_data, reference_drug)

    # Extract drug-specific slopes
    rows = []
    # Reference drug slope
    ref_beta = result.params.get("time_months", np.nan)
    ref_se = result.bse.get("time_months", np.nan)
    ref_p = result.pvalues.get("time_months", np.nan)
    rows.append({
        "drug": reference_drug,
        "beta_kg_per_month": round(ref_beta, 4),
        "se": round(ref_se, 4),
        "ci_lower": round(ref_beta - 1.96 * ref_se, 4),
        "ci_upper": round(ref_beta + 1.96 * ref_se, 4),
        "p_value": round(ref_p, 6),
    })

    # Other drugs: slope = ref_slope + interaction_coefficient
    for drug in drugs:
        if drug == reference_drug:
            continue
        interaction_key = f"drug_{drug}_x_time"
        if interaction_key in result.params:
            interaction_beta = result.params[interaction_key]
            interaction_se = result.bse[interaction_key]
            drug_beta = ref_beta + interaction_beta

            # Delta method SE for sum of two coefficients
            # Var(β_ref + β_int) ≈ Var(β_ref) + Var(β_int) + 2*Cov(β_ref, β_int)
            try:
                cov_matrix = result.cov_params()
                cov_ri = cov_matrix.loc["time_months", interaction_key] if "time_months" in cov_matrix.index else 0
                drug_var = ref_se**2 + interaction_se**2 + 2 * cov_ri
                drug_se = np.sqrt(max(drug_var, 0))
            except Exception:
                drug_se = np.sqrt(ref_se**2 + interaction_se**2)

            drug_p = 2 * (1 - stats.norm.cdf(abs(drug_beta / (drug_se + 1e-10))))

            rows.append({
                "drug": drug,
                "beta_kg_per_month": round(drug_beta, 4),
                "se": round(drug_se, 4),
                "ci_lower": round(drug_beta - 1.96 * drug_se, 4),
                "ci_upper": round(drug_beta + 1.96 * drug_se, 4),
                "p_value": round(drug_p, 6),
            })

    results_df = pd.DataFrame(rows).sort_values("beta_kg_per_month")
    logger.info(f"Weight trajectory results:\n{results_df.to_string()}")
    return results_df


def _fallback_ols_trajectories(
    weight_data: pd.DataFrame,
    reference_drug: str,
) -> pd.DataFrame:
    """Fallback: simple OLS regression per drug when LME fails."""
    from scipy.stats import linregress
    rows = []
    for drug, grp in weight_data.groupby("canonical_drug"):
        if len(grp) < 5:
            continue
        slope, _, _, p_val, se = linregress(grp["time_months"], grp["weight_kg"])
        rows.append({
            "drug": drug,
            "beta_kg_per_month": round(slope, 4),
            "se": round(se, 4),
            "ci_lower": round(slope - 1.96 * se, 4),
            "ci_upper": round(slope + 1.96 * se, 4),
            "p_value": round(p_val, 6),
        })
    return pd.DataFrame(rows)
