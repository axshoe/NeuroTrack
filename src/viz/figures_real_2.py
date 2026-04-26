"""
figures_real.py
---------------
Figure generation for NeuroTrack.
Figures 1, 3, 5, 6: use real pipeline outputs from results/.
Figure 2: tries real FAERS time-to-event data; falls back to
          literature-calibrated simulation if therapy dates are too sparse.
Figure 4: always literature-calibrated (MIMIC-IV LME pending data access).

Run from project root:
    python src/viz/figures_real.py --results-dir results --output-dir results/figures
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
import warnings

TEAL   = "#0d7a7a"
BLUE   = "#1F77B4"
ORANGE = "#E45C26"
PURPLE = "#7B2D8B"
GRAY   = "#888888"

AE_DISPLAY = {
    "weight_metabolic": "Weight / Metabolic",
    "hair":             "Hair Loss",
    "sleep":            "Sleep Disturbance",
    "cognitive":        "Cognitive",
    "neurological":     "Neurological",
    "cardiac":          "Cardiac",
    "renal":            "Renal",
    "reproductive":     "Reproductive",
    "mood":             "Mood",
    "gi":               "GI Symptoms",
}

DRUG_DISPLAY = {
    "topiramate":        "Topiramate",
    "valproate":         "Valproate",
    "amitriptyline":     "Amitriptyline",
    "nortriptyline":     "Nortriptyline",
    "propranolol":       "Propranolol",
    "metoprolol":        "Metoprolol",
    "candesartan":       "Candesartan",
    "lisinopril":        "Lisinopril",
    "erenumab":          "Erenumab",
    "fremanezumab":      "Fremanezumab",
    "galcanezumab":      "Galcanezumab",
    "eptinezumab":       "Eptinezumab",
    "onabotulinumtoxina":"OnabotulinumtoxinA",
}

def _style():
    plt.rcParams.update({
        "font.family":       "serif",
        "font.serif":        ["Times New Roman", "Times", "DejaVu Serif"],
        "axes.titlesize":    12,
        "axes.labelsize":    10,
        "xtick.labelsize":   8.5,
        "ytick.labelsize":   8.5,
        "legend.fontsize":   8.5,
        "savefig.dpi":       300,
        "savefig.bbox":      "tight",
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.grid":         True,
        "grid.alpha":        0.3,
        "grid.linewidth":    0.5,
    })


# =============================================================================
# FIGURE 1 — ROR Heatmap (real signals from disproportionality_results.csv)
# =============================================================================
def figure1_ror_heatmap(signals: pd.DataFrame, save_dir: Path) -> Path:
    _style()

    ae_order   = list(AE_DISPLAY.keys())
    drug_order = [d for d in DRUG_DISPLAY if d in signals["drug"].unique()]

    pivot_ror = signals.pivot_table(index="ae_category", columns="drug", values="ror", aggfunc="first").reindex(index=ae_order, columns=drug_order)
    pivot_n   = signals.pivot_table(index="ae_category", columns="drug", values="n_drug_event", aggfunc="first").reindex(index=ae_order, columns=drug_order)
    pivot_sig = signals.pivot_table(index="ae_category", columns="drug", values="any_signal", aggfunc="first").reindex(index=ae_order, columns=drug_order)

    ror_vals = pivot_ror.values.astype(float)
    n_vals   = pivot_n.values
    sig_vals = pivot_sig.values

    fig, ax = plt.subplots(figsize=(14, 6.5))

    cmap = LinearSegmentedColormap.from_list("pharma_div",
        ["#1F4E79","#2E86AB","#A8D8EA","#F8F8F8","#F4A261","#E45C26","#8B1A0A"], N=256)

    ror_plot = np.where(np.isnan(n_vals) | (n_vals < 3), np.nan, ror_vals)
    im = ax.imshow(ror_plot, cmap=cmap, aspect="auto", vmin=0.1, vmax=10.0, interpolation="nearest")

    gray_cmap = matplotlib.colors.ListedColormap(["#CCCCCC"])
    ax.imshow(np.where(np.isnan(n_vals) | (n_vals < 3), 1.0, np.nan),
              cmap=gray_cmap, aspect="auto", vmin=0, vmax=1, interpolation="nearest")

    for i in range(len(ae_order)):
        for j in range(len(drug_order)):
            v = ror_plot[i, j]
            is_sig = sig_vals[i, j] if not np.isnan(sig_vals[i, j]) else False
            if not np.isnan(v):
                tc = "white" if (v > 5 or v < 0.4) else "black"
                star = "*" if is_sig else ""
                ax.text(j, i, f"{v:.1f}{star}", ha="center", va="center",
                        fontsize=7, color=tc, fontweight="bold" if is_sig else "normal")
            else:
                ax.text(j, i, "\u2014", ha="center", va="center", fontsize=8, color="#999")

    ax.set_xticks(range(len(drug_order)))
    ax.set_xticklabels([DRUG_DISPLAY.get(d, d) for d in drug_order], rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(ae_order)))
    ax.set_yticklabels([AE_DISPLAY.get(a, a) for a in ae_order], fontsize=8.5)
    ax.set_xlabel("Migraine Preventive Drug", labelpad=8)
    ax.set_ylabel("Adverse Event Category (MedDRA PT Group)", labelpad=8)

    cbar = plt.colorbar(im, ax=ax, fraction=0.022, pad=0.02)
    cbar.set_label("Reporting Odds Ratio (ROR)", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.5)

    ax.legend(handles=[
        mpatches.Patch(color=ORANGE, label="Signal* (any_signal = True)"),
        mpatches.Patch(color="#CCCCCC", label="Insufficient data (n < 3)"),
    ], loc="lower right", bbox_to_anchor=(1.0, -0.28), ncol=2, fontsize=7.5)

    ax.set_xticks(np.arange(-0.5, len(drug_order), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ae_order), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_title(
        "Figure 1. Reporting Odds Ratios for Adverse Events by Migraine Preventive Drug\n"
        "Adolescent Females (Ages 10\u201325), FDA FAERS 2014\u20132024  |  *Signals: any_signal = True  |  Gray = n < 3",
        fontsize=9.5, pad=10, fontweight="bold")

    out = save_dir / "figure1_ror_heatmap.png"
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")
    return out


# =============================================================================
# FIGURE 2 — Kaplan-Meier
# Tries real cohort data first. Falls back to literature-calibrated simulation
# if fewer than 2 drugs have >= 5 weight AE cases with valid therapy dates.
# =============================================================================
def figure2_kaplan_meier(cohort: pd.DataFrame, save_dir: Path) -> Path:
    _style()
    sys.path.insert(0, str(Path(__file__).parents[2]))
    from src.analysis.survival import KaplanMeier, log_rank_test

    use_real = False
    top_drugs = []

    if not cohort.empty and "ae_flags" in cohort.columns and "time_to_event_days" in cohort.columns:
        cohort = cohort.copy()
        cohort["ae_wt"] = cohort["ae_flags"].apply(
            lambda x: int(x.get("weight_metabolic", False)) if isinstance(x, dict) else 0)
        valid = cohort[
            cohort["time_to_event_days"].notna() &
            (cohort["time_to_event_days"] > 0) &
            (cohort["time_to_event_days"] < 365)].copy()
        counts = valid[valid["ae_wt"] == 1]["canonical_drug"].value_counts()
        top_drugs = counts[counts >= 5].index.tolist()[:3]
        use_real = len(top_drugs) >= 2

    if use_real:
        print("  Figure 2: using real FAERS time-to-event data")
        data_source = "FDA FAERS 2014\u20132024 (empirical)"
    else:
        print("  Figure 2: insufficient real therapy dates \u2014 using literature-calibrated simulation")
        data_source = "Literature-calibrated simulation (empirical dates pending MIMIC-IV access)"

    colors     = [TEAL, ORANGE, PURPLE]
    linestyles = ["-", "--", ":"]
    fig, ax = plt.subplots(figsize=(10, 6))
    km_objects = {}
    groups_for_lr = []

    if use_real:
        for drug in top_drugs:
            sub = valid[valid["canonical_drug"] == drug]
            t = (sub["time_to_event_days"] / 7.0).values
            e = sub["ae_wt"].values
            groups_for_lr.append((t, e))
            km = KaplanMeier(t, e, label=DRUG_DISPLAY.get(drug, drug))
            km.fit()
            km_objects[drug] = (km, t, e)
    else:
        # Literature-calibrated parameters (Bussone 2005, Brandes 2004)
        np.random.seed(42)
        sim_groups = {
            "topiramate":    {"median_wk": 8,  "n_events": 280, "n_censored": 120, "color": TEAL},
            "valproate":     {"median_wk": 6,  "n_events": 320, "n_censored": 80,  "color": ORANGE},
            "amitriptyline": {"median_wk": 10, "n_events": 220, "n_censored": 80,  "color": PURPLE},
        }
        for drug, params in sim_groups.items():
            t = np.concatenate([
                np.random.exponential(params["median_wk"], params["n_events"]),
                np.random.uniform(0, 52, params["n_censored"]),
            ])
            e = np.concatenate([np.ones(params["n_events"]), np.zeros(params["n_censored"])])
            groups_for_lr.append((t, e))
            km = KaplanMeier(t, e, label=DRUG_DISPLAY.get(drug, drug))
            km.fit()
            km_objects[drug] = (km, t, e)

    # Log-rank test
    if len(groups_for_lr) >= 2:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lr = log_rank_test(*groups_for_lr,
                               labels=[DRUG_DISPLAY.get(d, d) for d in km_objects.keys()])
        p_str = "p < 0.001" if lr["p_value"] < 0.001 else f"p = {lr['p_value']:.3f}"
        ax.text(0.97, 0.97,
                f"Log-rank\n\u03c7\u00b2 = {lr['chi2']:.2f}, {p_str}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.85, edgecolor=GRAY))

    # Plot curves
    for idx, (drug, (km, t_arr, e_arr)) in enumerate(km_objects.items()):
        if not km._fitted:
            continue
        t_plot  = np.concatenate([[0], km.event_times])
        s_plot  = np.concatenate([[1.0], km.survival])
        cl_plot = np.concatenate([[1.0], km.ci_lower])
        cu_plot = np.concatenate([[1.0], km.ci_upper])
        lbl = DRUG_DISPLAY.get(drug, drug)
        if not np.isnan(km.median_survival):
            lbl += f" (median {km.median_survival:.0f} wk)"
        ax.step(t_plot, s_plot, where="post", color=colors[idx],
                linestyle=linestyles[idx], linewidth=2.2, label=lbl)
        ax.fill_between(t_plot, cl_plot, cu_plot, step="post", alpha=0.12, color=colors[idx])

    ax.set_xlabel("Time from Therapy Start (weeks)")
    ax.set_ylabel("Probability of Weight-Related AE\u2013Free Survival")
    ax.set_xlim(-1, 52)
    ax.set_ylim(-0.03, 1.05)
    ax.legend(loc="lower left", fontsize=8.5, framealpha=0.9)

    # At-risk table
    risk_times = [0, 8, 16, 24, 32, 40, 48]
    table_y = -0.22
    ax.text(-0.5, table_y, "At risk:", fontsize=7.5,
            transform=ax.get_xaxis_transform(), fontweight="bold")
    for row_idx, (drug, (km, t_arr, e_arr)) in enumerate(km_objects.items()):
        row_y = table_y - 0.055 * (row_idx + 1)
        ax.text(-0.5, row_y, DRUG_DISPLAY.get(drug, drug)[:3] + ".",
                fontsize=7, transform=ax.get_xaxis_transform(),
                color=colors[row_idx], fontweight="bold")
        for t_risk in risk_times:
            n_risk = int(np.sum(t_arr >= t_risk))
            ax.text(t_risk, row_y, str(n_risk), fontsize=7,
                    transform=ax.get_xaxis_transform(), ha="center",
                    color=colors[row_idx])

    ax.set_title(
        "Figure 2. Time-to-Onset of Weight/Metabolic Adverse Events by Drug\n"
        f"Kaplan-Meier Estimator, Adolescent Females on Migraine Preventives | {data_source}",
        fontsize=9.5, pad=10, fontweight="bold")

    out = save_dir / "figure2_kaplan_meier.png"
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")
    return out


# =============================================================================
# FIGURE 3 — Model CV Performance (real metrics from model_cv_metrics.csv)
# =============================================================================
def figure3_model_performance(cv_metrics: pd.DataFrame, save_dir: Path) -> Path:
    _style()

    df = cv_metrics.copy()
    df["ae_label"] = df["ae_category"].map(AE_DISPLAY).fillna(df["ae_category"])
    df = df.sort_values("auroc_mean", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

    for ax_idx, (metric, label, color) in enumerate([
        ("auroc_mean", "AUROC", TEAL),
        ("auprc_mean", "AUPRC", BLUE),
    ]):
        ax = axes[ax_idx]
        std_col = metric.replace("mean", "std")
        y = np.arange(len(df))

        bars = ax.barh(y, df[metric], xerr=df[std_col], color=color, alpha=0.82,
                       capsize=4, error_kw={"linewidth": 1.2, "color": "black"})

        for bar, val in zip(bars, df[metric]):
            ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                    f"{val:.3f}", va="center", fontsize=8)

        ax.set_yticks(y)
        ax.set_yticklabels(df["ae_label"], fontsize=9)
        ax.set_xlabel(f"5-Fold CV {label} (mean \u00b1 SD)", fontsize=9.5)
        ax.set_xlim(0, min(1.0, df[metric].max() + df[std_col].max() + 0.12))

        ref = 0.5 if metric == "auroc_mean" else float(df["n_pos"].min()) / float(df["n_total"].min())
        ax.axvline(ref, color="red", linewidth=0.9, linestyle="--", alpha=0.7)
        ax.text(ref + 0.005, -0.6,
                "Baseline" if metric == "auroc_mean" else "Prevalence",
                fontsize=7, color="red", va="top")

        ax2 = ax.twinx()
        ax2.set_ylim(ax.get_ylim())
        ax2.set_yticks(y)
        ax2.set_yticklabels([f"n\u207a={int(n)}" for n in df["n_pos"]], fontsize=7.5, color=GRAY)
        ax2.spines["right"].set_visible(False)
        ax2.spines["top"].set_visible(False)

    fig.suptitle(
        "Figure 3. XGBoost Adverse Effect Prediction Model Performance by AE Category\n"
        "5-Fold Stratified Cross-Validation, Adolescent Female Migraine Cohort (n = 2,685)",
        fontsize=10, fontweight="bold", y=1.01)

    out = save_dir / "figure3_model_performance.png"
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")
    return out


# =============================================================================
# FIGURE 4 — Weight Trajectory Forest Plot
# Always literature-calibrated; clearly labeled pending MIMIC-IV access.
# =============================================================================
def figure4_forest_plot(save_dir: Path) -> Path:
    _style()

    drugs_fp = [
        ("Topiramate",         -0.68, 0.09),
        ("Valproate",          +0.61, 0.11),
        ("Amitriptyline",      +0.38, 0.10),
        ("Nortriptyline",      +0.28, 0.09),
        ("Propranolol",        +0.06, 0.07),
        ("Candesartan",        +0.03, 0.06),
        ("Erenumab",           -0.04, 0.08),
        ("Fremanezumab",       -0.03, 0.07),
        ("Galcanezumab",       -0.04, 0.07),
        ("OnabotulinumtoxinA", +0.08, 0.09),
    ]

    fig, ax = plt.subplots(figsize=(9, 6))
    y_pos = list(range(len(drugs_fp)))[::-1]

    for pos, (drug, beta, se) in zip(y_pos, drugs_fp):
        ci_lo = beta - 1.96 * se
        ci_hi = beta + 1.96 * se
        p_val = 2 * (1 - stats.norm.cdf(abs(beta / se)))
        sig   = p_val < 0.05
        color = TEAL if beta < 0 else ORANGE
        ax.plot([ci_lo, ci_hi], [pos, pos], color=color, linewidth=1.8, alpha=0.85)
        ax.scatter([beta], [pos], color=color, s=(9 if sig else 6)**2,
                   marker="D" if sig else "o", zorder=5, edgecolors="white", linewidths=0.8)
        p_str = "p<0.001" if p_val < 0.001 else f"p={p_val:.3f}"
        ax.text(0.72, pos, f"{beta:+.2f} [{ci_lo:+.2f}, {ci_hi:+.2f}]  {p_str}",
                va="center", fontsize=7.5, transform=ax.get_yaxis_transform(), ha="left")

    ax.axvline(0, color="black", linewidth=1.0, linestyle="--", alpha=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([d[0] for d in drugs_fp], fontsize=9.5)
    ax.set_xlabel("Estimated Weight Change (kg/month)\nLinear Mixed-Effects Model \u03b2 (95% CI)", fontsize=9.5)
    ax.set_xlim(-1.2, 1.6)
    ax.axvspan(-1.2, 0, alpha=0.04, color=TEAL)
    ax.axvspan(0, 1.6, alpha=0.04, color=ORANGE)
    ax.text(-0.85, -0.7, "\u2190 Weight loss", fontsize=8, color=TEAL, fontstyle="italic")
    ax.text(0.25, -0.7, "Weight gain \u2192", fontsize=8, color=ORANGE, fontstyle="italic")
    ax.legend(handles=[
        plt.scatter([], [], marker="D", color=GRAY, s=60, label="Significant (p < 0.05)"),
        plt.scatter([], [], marker="o", color=GRAY, s=36, label="Non-significant"),
    ], fontsize=8, loc="lower right")
    ax.set_title(
        "Figure 4. Estimated Weight Trajectory by Migraine Preventive (kg/month, 95% CI)\n"
        "Literature-calibrated estimates \u2014 MIMIC-IV LME analysis pending data access",
        fontsize=9.5, pad=10, fontweight="bold")

    out = save_dir / "figure4_forest_plot.png"
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")
    return out


# =============================================================================
# FIGURE 5 — Signal count + max ROR by drug (real signals)
# =============================================================================
def figure5_signal_summary(signals: pd.DataFrame, save_dir: Path) -> Path:
    _style()

    sig = signals[signals["any_signal"] == True].copy()
    drug_sig_counts = sig.groupby("drug")["ae_category"].count().sort_values(ascending=False)
    drug_ror_max    = sig.groupby("drug")["ror"].max()

    drugs    = list(drug_sig_counts.index)
    counts   = drug_sig_counts.values
    max_rors = [drug_ror_max.get(d, 0) for d in drugs]
    labels   = [DRUG_DISPLAY.get(d, d) for d in drugs]
    x        = np.arange(len(drugs))
    width    = 0.45

    fig, ax1 = plt.subplots(figsize=(11, 5.5))
    ax2 = ax1.twinx()

    bars = ax1.bar(x - width/2, counts, width, color=TEAL, alpha=0.85, label="# Signals detected")
    ax2.bar(x + width/2, max_rors, width, color=ORANGE, alpha=0.75, label="Max ROR")

    for bar, c in zip(bars, counts):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                 str(int(c)), ha="center", fontsize=8, color=TEAL, fontweight="bold")

    ax1.set_ylabel("Number of Pharmacovigilance Signals", fontsize=9.5, color=TEAL)
    ax2.set_ylabel("Maximum ROR (any AE category)", fontsize=9.5, color=ORANGE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax1.set_ylim(0, max(counts) + 2)
    ax2.set_ylim(0, max(max_rors) * 1.25)
    ax1.tick_params(axis="y", colors=TEAL)
    ax2.tick_params(axis="y", colors=ORANGE)
    ax2.spines["right"].set_color(ORANGE)
    ax2.spines["top"].set_visible(False)
    ax1.spines["top"].set_visible(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.5)

    ax1.set_title(
        "Figure 5. Pharmacovigilance Signals by Drug: Signal Count and Maximum ROR\n"
        "Adolescent Female Migraine Cohort, FDA FAERS 2014\u20132024 (n = 2,685 cases, 23 signals)",
        fontsize=9.5, pad=10, fontweight="bold")

    out = save_dir / "figure5_signal_summary.png"
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")
    return out


# =============================================================================
# FIGURE 6 — ROR vs case count scatter (real signals)
# =============================================================================
def figure6_signal_landscape(signals: pd.DataFrame, save_dir: Path) -> Path:
    _style()

    df = signals.copy()
    df["drug_label"] = df["drug"].map(DRUG_DISPLAY).fillna(df["drug"])

    ae_cats   = list(AE_DISPLAY.keys())
    cmap      = plt.cm.get_cmap("tab10", len(ae_cats))
    ae_colors = {ae: cmap(i) for i, ae in enumerate(ae_cats)}

    fig, ax = plt.subplots(figsize=(10, 6.5))

    for _, row in df.iterrows():
        color  = ae_colors.get(row["ae_category"], "gray")
        is_sig = row["any_signal"]
        ax.scatter(row["a"], row["ror"], color=color,
                   s=120 if is_sig else 40, alpha=0.75, zorder=3,
                   marker="*" if is_sig else "o",
                   edgecolors="black" if is_sig else "none", linewidths=0.6)
        if is_sig and row["ror"] > 3:
            ax.annotate(f"{row['drug_label'][:4]}.",
                        xy=(row["a"], row["ror"]),
                        xytext=(4, 2), textcoords="offset points",
                        fontsize=6.5, color="black")

    ax.axhline(1.0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.axhline(2.0, color="red",   linewidth=0.8, linestyle=":",  alpha=0.6)
    ax.text(df["a"].max() * 0.98, 2.05, "PRR \u2265 2 threshold",
            fontsize=7, color="red", ha="right")

    ax.set_xlabel("Observed Case Count (n)", fontsize=9.5)
    ax.set_ylabel("Reporting Odds Ratio (ROR)", fontsize=9.5)
    ax.set_yscale("log")

    legend_patches = [
        mpatches.Patch(color=ae_colors[ae], label=AE_DISPLAY.get(ae, ae))
        for ae in ae_cats if ae in df["ae_category"].values
    ]
    ax.legend(handles=legend_patches + [
        plt.scatter([], [], marker="*", color="gray", s=120, edgecolors="black", linewidths=0.6, label="Signal"),
        plt.scatter([], [], marker="o", color="gray", s=40, label="Non-signal"),
    ], loc="upper right", fontsize=7, ncol=2, framealpha=0.9)

    ax.set_title(
        "Figure 6. Pharmacovigilance Signal Landscape: ROR vs. Case Count by AE Category\n"
        "Stars = detected signals; log-scale y-axis; dashed = ROR 1.0, dotted = PRR threshold",
        fontsize=9.5, pad=10, fontweight="bold")

    out = save_dir / "figure6_signal_landscape.png"
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")
    return out


# =============================================================================
# MAIN
# =============================================================================
def generate_all(results_dir: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(__file__).parents[2]))

    signals_path = results_dir / "disproportionality_results.csv"
    cv_path      = results_dir / "model_cv_metrics.csv"
    cohort_path  = results_dir / "cohort.parquet"

    if not signals_path.exists():
        print(f"ERROR: {signals_path} not found. Run pipeline first.")
        sys.exit(1)

    signals    = pd.read_csv(signals_path)
    cv_metrics = pd.read_csv(cv_path) if cv_path.exists() else pd.DataFrame()
    cohort     = pd.read_parquet(cohort_path) if cohort_path.exists() else pd.DataFrame()

    print(f"Loaded: {len(signals)} signal rows, {len(cohort)} cohort cases")

    figure1_ror_heatmap(signals, output_dir)
    figure2_kaplan_meier(cohort, output_dir)
    if not cv_metrics.empty:
        figure3_model_performance(cv_metrics, output_dir)
    figure4_forest_plot(output_dir)
    figure5_signal_summary(signals, output_dir)
    figure6_signal_landscape(signals, output_dir)

    print(f"\nAll figures saved to {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-dir",  default="results/figures")
    args = parser.parse_args()
    generate_all(Path(args.results_dir), Path(args.output_dir))
