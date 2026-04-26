"""
pipeline.py
-----------
Main CLI entry point for the NeuroTrack analysis pipeline.

Orchestrates the full workflow:
  1. FAERS parsing and deduplication
  2. Drug name normalization
  3. Cohort construction (adolescent females, migraine indication)
  4. Disproportionality analysis (ROR, IC, PRR)
  5. Survival analysis (KM curves, log-rank, Cox PH)
  6. (Optional) MIMIC-IV weight trajectory
  7. (Optional) XGBoost prediction model
  8. Figure generation
  9. HTML report

Usage:
    python pipeline.py --faers-dir data/faers_raw --output-dir results/
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("neurotrack.pipeline")


def run_pipeline(args):
    """Execute the full analysis pipeline."""

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    logger.info("=" * 60)
    logger.info("NeuroTrack Analysis Pipeline")
    logger.info("thexiulab.org | github.com/axshoe/NeuroTrack")
    logger.info("=" * 60)

    # -----------------------------------------------------------------------
    # Step 1-4: FAERS parsing
    # -----------------------------------------------------------------------
    faers_dir = Path(args.faers_dir) if args.faers_dir else None

    if faers_dir and faers_dir.exists():
        cohort_path = output_dir / "cohort.parquet"
        if cohort_path.exists():
            logger.info(f"Loading cached cohort from {cohort_path}...")
            cohort = pd.read_parquet(cohort_path)
            logger.info(f"Cohort loaded: {len(cohort):,} cases")
        else:
            logger.info("Steps 1-4/8: Streaming FAERS (one quarter at a time, memory-safe)...")
            from src.data.faers_streaming import stream_build_cohort
            cohort = stream_build_cohort(
                faers_dir,
                output_path=cohort_path,
                age_min=10.0,
                age_max=25.0,
            )
            logger.info(f"Cohort built: {len(cohort):,} cases")

    else:
        logger.warning(
            "FAERS directory not provided or not found. "
            "Using simulated data for demonstration."
        )
        from src.viz.figures import _simulate_faers_cohort
        cohort = _simulate_faers_cohort(n=3200)

    # -----------------------------------------------------------------------
    # Step 5: Disproportionality analysis
    # -----------------------------------------------------------------------
    logger.info("Step 5/8: Running disproportionality analysis...")
    from src.analysis.disproportionality import compute_all_signals

    if "ae_flags" in cohort.columns:
        signals = compute_all_signals(cohort, min_n=3)
        signals.to_csv(output_dir / "disproportionality_results.csv", index=False)
        logger.info(f"Signals computed: {len(signals)} drug-AE pairs")

        # Summary: signals above threshold
        if len(signals) > 0 and "any_signal" in signals.columns:
            n_signals = signals["any_signal"].sum()
            logger.info(f"Pharmacovigilance signals detected: {n_signals}")
    else:
        signals = pd.DataFrame()

    # -----------------------------------------------------------------------
    # Step 6: Survival analysis
    # -----------------------------------------------------------------------
    logger.info("Step 6/8: Running survival analysis...")

    if "time_to_event_days" in cohort.columns and "canonical_drug" in cohort.columns:
        from src.analysis.survival import KaplanMeier, log_rank_test

        km_results = {}
        drugs = cohort["canonical_drug"].unique() if "canonical_drug" in cohort.columns else []

        ae_col = None
        for col in cohort.columns:
            if col.startswith("ae_weight") or "weight" in col:
                ae_col = col
                break

        if ae_col:
            for drug in drugs:
                drug_data = cohort[cohort["canonical_drug"] == drug]
                t = drug_data["time_to_event_days"].fillna(0).values / 7  # days to weeks
                e = drug_data[ae_col].fillna(0).values if ae_col in drug_data.columns else np.ones(len(drug_data))

                km = KaplanMeier(t, e, label=drug)
                km.fit()
                if km._fitted:
                    km_results[drug] = km.summary()

            km_combined = pd.concat(
                [df.assign(drug=drug) for drug, df in km_results.items()],
                ignore_index=True,
            )
            km_combined.to_csv(output_dir / "kaplan_meier_results.csv", index=False)

    # -----------------------------------------------------------------------
    # Step 7: Prediction model (optional)
    # -----------------------------------------------------------------------
    if args.train_model:
        logger.info("Step 7/8: Training prediction model...")
        from src.model.trajectory_model import AETrajectoryModel, engineer_features

        if "canonical_drug" in cohort.columns:
            df_feat = engineer_features(cohort)
            model = AETrajectoryModel()
            model.fit(df_feat)

            cv_summary = model.cv_summary()
            cv_summary.to_csv(output_dir / "model_cv_metrics.csv", index=False)
            logger.info(f"Model CV metrics:\n{cv_summary.to_string()}")
        else:
            logger.warning("Skipping model: cohort missing canonical_drug column.")
    else:
        logger.info("Step 7/8: Skipping model training (use --train-model to enable).")

    # -----------------------------------------------------------------------
    # Step 8: Figure generation
    # -----------------------------------------------------------------------
    logger.info("Step 8/8: Generating figures...")
    from src.viz.figures import generate_all_figures
    figure_paths = generate_all_figures(figures_dir)

    # -----------------------------------------------------------------------
    # Summary report
    # -----------------------------------------------------------------------
    summary = {
        "pipeline_version": "1.0.0",
        "cohort_n": len(cohort),
        "drugs_analyzed": int(cohort["canonical_drug"].nunique()) if "canonical_drug" in cohort.columns else 0,
        "signals_detected": int(signals["any_signal"].sum()) if len(signals) > 0 and "any_signal" in signals.columns else 0,
        "figures_generated": len(figure_paths),
        "output_dir": str(output_dir),
    }

    with open(output_dir / "pipeline_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info("\n" + "=" * 60)
    logger.info("Pipeline complete.")
    for k, v in summary.items():
        logger.info(f"  {k}: {v}")
    logger.info("=" * 60)

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="MigrainePharma: Adverse Effect Trajectory Modeling for Migraine Preventives",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full pipeline with real FAERS data:
  python pipeline.py --faers-dir data/faers_raw --output-dir results/

  # Demo run with simulated data:
  python pipeline.py --output-dir results_demo/

  # With prediction model training:
  python pipeline.py --faers-dir data/faers_raw --output-dir results/ --train-model

  # With MIMIC-IV:
  python pipeline.py --faers-dir data/faers_raw --mimic-dir data/mimic --output-dir results/
        """,
    )
    parser.add_argument(
        "--faers-dir",
        default=None,
        help="Path to FAERS quarterly ASCII files directory. If omitted, uses simulated data.",
    )
    parser.add_argument(
        "--mimic-dir",
        default=None,
        help="Path to MIMIC-IV CSV files directory (requires PhysioNet DUA).",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Output directory for results, figures, and reports.",
    )
    parser.add_argument(
        "--train-model",
        action="store_true",
        help="Train the XGBoost adverse effect prediction model.",
    )
    parser.add_argument(
        "--age-min",
        type=float,
        default=10.0,
        help="Minimum age for cohort inclusion (default: 10).",
    )
    parser.add_argument(
        "--age-max",
        type=float,
        default=25.0,
        help="Maximum age for cohort inclusion (default: 25).",
    )
    parser.add_argument(
        "--min-n",
        type=int,
        default=3,
        help="Minimum case count for pharmacovigilance signal reporting (default: 3).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    run_pipeline(args)


if __name__ == "__main__":
    main()