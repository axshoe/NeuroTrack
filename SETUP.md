# SETUP.md — NeuroTrack

Complete setup and data acquisition guide.

---

## System Requirements

| Requirement | Minimum | Recommended |
|---|---|---|
| Python | 3.10+ | 3.11+ |
| RAM | 8 GB | 16 GB |
| Disk space | 2 GB (demo) | 30 GB (FAERS 2014–2024) |
| OS | Windows, macOS, Linux | Any |

---

## Installation

```bash
git clone https://github.com/axshoe/NeuroTrack
cd NeuroTrack
python -m venv .venv

# Activate (Windows PowerShell)
.venv\Scripts\activate

# Activate (macOS / Linux)
source .venv/bin/activate

pip install -r requirements.txt
```

---

## Demo Run (No Data Required)

```bash
python pipeline.py --output-dir results_demo
```

Runs on simulated data. Completes in ~30 seconds. Check `results_demo/figures/` for outputs.

---

## Data Acquisition: FDA FAERS

### Automated Download

```bash
python src/data/faers_downloader.py \
  --output-dir data/faers_raw \
  --start-year 2014 \
  --end-year 2024 \
  --delay 1.5
```

**Notes:**
- Do not set `--delay` below 1.0. The FDA server rate-limits aggressive clients.
- The script is resumable: already-downloaded quarters are skipped automatically.
- 2014–2024 is approximately 15 GB and covers the full CGRP mAb era.
- Expected download time: 2–4 hours.

### Manual Download (If Automated Fails)

Download quarterly ZIPs from:
> https://fis.fda.gov/extensions/FPD-QDE-FAERS/FPD-QDE-FAERS.html

Extract each ZIP into `data/faers_raw/<stem>/` matching the filename stem (e.g., `data/faers_raw/faers_ascii_2024Q4/`). The parser finds TXT files inside each subdirectory.

### Expected Directory Structure After Download

```
data/faers_raw/
├── faers_ascii_2014q1/
│   ├── DEMO14Q1.TXT
│   ├── DRUG14Q1.TXT
│   └── ...
├── faers_ascii_2014q2/
└── ...
```

---

## Running the Full Pipeline

### FAERS Only

```bash
python pipeline.py \
  --faers-dir data/faers_raw \
  --output-dir results/
```

Expected runtime: 15–45 minutes. The pipeline streams one quarter at a time to stay within memory limits — peak RAM is one quarter (~300–600 MB), not the full dataset.

### With Prediction Model

```bash
python pipeline.py \
  --faers-dir data/faers_raw \
  --output-dir results/ \
  --train-model
```

Adds ~10–30 minutes for XGBoost training.

### Rerun After Cohort Is Built (Fast)

If `results/cohort.parquet` already exists, the pipeline loads it and skips FAERS parsing:

```bash
python pipeline.py --output-dir results/ --train-model
```

This runs in under 2 minutes.

### Generate Real Figures

```bash
python src/viz/figures_real.py --results-dir results --output-dir results/figures
```

---

## Data Acquisition: MIMIC-IV (Optional)

MIMIC-IV is required only for the weight trajectory (Figure 4 LME) component. The rest of the pipeline runs without it.

### Step 1: CITI Training

Complete the **Social-Behavioral-Educational (SBE) Foundations** course at [citiprogram.org](https://citiprogram.org). Cost: $129 for independent learners, or free through an institutional subscription. Download your completion certificate (PDF).

### Step 2: PhysioNet Data Use Agreement

1. Create an account at [physionet.org](https://physionet.org)
2. Navigate to [physionet.org/content/mimiciv/](https://physionet.org/content/mimiciv/)
3. Submit the Data Use Agreement with your CITI certificate
4. Access granted within 1–7 days

### Step 3: Download Required Tables

```bash
for table in diagnoses_icd prescriptions omr labevents; do
  wget -r -N -c -np \
    --user YOUR_PHYSIONET_USERNAME \
    --ask-password \
    https://physionet.org/files/mimiciv/2.2/hosp/${table}.csv.gz \
    -O data/mimic/hosp/${table}.csv.gz
done
```

Files needed:
- `hosp/diagnoses_icd.csv.gz` (~50 MB)
- `hosp/prescriptions.csv.gz` (~300 MB)
- `hosp/omr.csv.gz` (~100 MB)
- `hosp/labevents.csv.gz` (~2 GB, optional)

### Step 4: Run with MIMIC

```bash
python pipeline.py \
  --faers-dir data/faers_raw \
  --mimic-dir data/mimic \
  --output-dir results/ \
  --train-model
```

---

## CLI Reference

```
python pipeline.py --help

  --faers-dir PATH     FAERS quarterly data directory
  --mimic-dir PATH     MIMIC-IV CSV directory (optional)
  --output-dir PATH    Output directory [default: results/]
  --train-model        Train XGBoost prediction model
  --age-min FLOAT      Minimum cohort age [default: 10.0]
  --age-max FLOAT      Maximum cohort age [default: 25.0]
  --min-n INT          Min case count for signal reporting [default: 3]
  --verbose            DEBUG-level logging
```

---

## Output Files

| File | Description |
|---|---|
| `cohort.parquet` | Analysis cohort, one row per FAERS case |
| `disproportionality_results.csv` | ROR, IC, PRR for all drug-AE pairs |
| `model_cv_metrics.csv` | XGBoost AUROC/AUPRC per AE category |
| `pipeline_summary.json` | Run metadata |
| `figures/figure1_ror_heatmap.png` | ROR heatmap (real data) |
| `figures/figure2_kaplan_meier.png` | KM curves |
| `figures/figure3_model_performance.png` | CV performance (real data) |
| `figures/figure4_forest_plot.png` | Weight trajectory (literature-calibrated) |
| `figures/figure5_signal_summary.png` | Signal count by drug (real data) |
| `figures/figure6_signal_landscape.png` | ROR vs case count scatter (real data) |

---

## Troubleshooting

**`ImportError: No module named 'pyarrow'`**
```bash
pip install pyarrow
```

**Memory error during FAERS parsing**
The streaming parser should handle this automatically. If it still fails, use `--start-year 2018` to reduce data volume.

**`InvalidIndexError` during concat**
Update to the latest `faers_parser.py` which deduplicates column names before concatenation.

**XGBoost dtype error**
Update to the latest `trajectory_model.py` which casts all features to `float64` before training.

**SHAP warnings (`could not convert string to float`)**
Non-fatal — SHAP version mismatch with your XGBoost build. Models train and evaluate correctly. SHAP explainability is silently skipped.

**FAERS downloader returns 404 for all quarters**
The FDA occasionally changes URL patterns. Run the downloader with `--start-year 2019` first to verify connectivity, then expand the range.

---

## Data Ethics and Compliance

FAERS is fully public and de-identified. No IRB is required for FAERS-based secondary analysis.

MIMIC-IV requires completion of the PhysioNet Data Use Agreement before download. Do not share raw MIMIC-IV files. Do not attempt to re-identify patients.

---

## Contact

Angie Xiu | [thexiulab.org](https://thexiulab.org) | github.com/axshoe

*NeuroTrack is research software. It is not a medical device and should not be used for direct clinical decision-making without appropriate clinical validation.*
