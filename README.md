# NeuroTrack

**Adverse Effect Trajectory Modeling for Migraine Preventives in Adolescent Females**

Part of the [MiSOF Framework]([https://www.thexiulab.org/current-projects/the-migraine-stratification-framework-misof](url)) (Migraine Stratification Outcomes Framework)

A Xiu Lab Project | [thexiulab.org](https://thexiulab.org) | [github.com/axshoe/NeuroTrack](https://github.com/axshoe/NeuroTrack)

---

## What This Is

NeuroTrack is an open-source Python pipeline for pharmacovigilance signal detection and adverse effect trajectory modeling, focused on migraine preventive drugs in adolescent females. It combines:

- **FAERS disproportionality analysis** (ROR, IC, PRR) stratified by adolescent age and female sex
- **Survival analysis** of time-to-adverse-event onset (Kaplan-Meier, log-rank, Cox PH)
- **MIMIC-IV weight trajectory modeling** via linear mixed-effects models
- **XGBoost prediction model** for patient-specific AE probability estimation

All statistical components are implemented from primary references with unit tests validated against the original papers. No black-box pharmacovigilance libraries.

---

## Why It Exists

Clinical trials for migraine preventives enrolled adults aged 18–65, ran for 12–26 weeks, and rarely pre-specified subgroup analyses by sex. The adverse effects that drive real-world discontinuation in adolescent females — weight loss on topiramate, hair loss on valproate, sleep architecture disruption on amitriptyline — are underdetected or uncharacterized in the existing trial literature. FAERS contains this signal. NeuroTrack makes it visible and quantifiable for a population that has been structurally excluded from the evidence base.

---

## Results (Real Data, FAERS 2014–2024)

Running on 44 quarterly FAERS releases produced **2,685 unique cases** after two-stage deduplication: adolescent and young adult females (ages 10–25) with a migraine indication on one of 13 target preventive drugs.

**23 pharmacovigilance signals detected** across 62 drug-AE category pairs:

| Drug | Notable Signals | Max ROR |
|---|---|---|
| Topiramate | Cognitive, Reproductive, Weight/Metabolic, Renal, Cardiac, Sleep, Mood, Neurological | 8.25 |
| Amitriptyline | Neurological, GI | 7.46 |
| Candesartan | Sleep, Cardiac | 12.88 |
| Nortriptyline | Sleep, Mood | 5.64 |
| Erenumab | ROR < 0.5 across most categories | — |

**Prediction model CV performance** (5-fold stratified, n = 2,685):

| AE Category | AUROC | AUPRC |
|---|---|---|
| Reproductive | 0.859 ± 0.047 | 0.350 |
| Weight / Metabolic | 0.793 ± 0.079 | 0.236 |
| Cardiac | 0.740 ± 0.026 | 0.278 |
| Cognitive | 0.725 ± 0.037 | 0.258 |
| Hair Loss | 0.624 ± 0.070 | 0.030 |

---

## Target Drugs

| Canonical Name | Class | FDA Approval |
|---|---|---|
| Topiramate | Antiepileptic | Approved (migraine prevention) |
| Valproate | Antiepileptic | Approved (migraine prevention) |
| Amitriptyline | TCA | Off-label |
| Nortriptyline | TCA | Off-label |
| Propranolol | Beta-blocker | Approved (migraine prevention) |
| Metoprolol | Beta-blocker | Off-label |
| Candesartan | ARB | Off-label |
| Erenumab | CGRP mAb | Approved (adults) |
| Fremanezumab | CGRP mAb | Approved (adults) |
| Galcanezumab | CGRP mAb | Approved (adults) |
| Eptinezumab | CGRP mAb | Approved (adults) |
| OnabotulinumtoxinA | Botulinum toxin | Approved (adults, chronic migraine) |
| Lisinopril | ACE inhibitor | Off-label |

---

## Repository Structure

```
NeuroTrack/
├── pipeline.py                      # Main CLI entry point
├── requirements.txt
├── SETUP.md
│
├── src/
│   ├── data/
│   │   ├── faers_downloader.py
│   │   ├── faers_parser.py
│   │   ├── faers_dedup.py
│   │   ├── faers_streaming.py       # Memory-efficient streaming cohort builder
│   │   ├── drug_normalizer.py
│   │   ├── cohort_builder.py
│   │   └── mimic_extractor.py
│   │
│   ├── analysis/
│   │   ├── disproportionality.py    # ROR, IC, PRR from scratch with unit tests
│   │   ├── survival.py              # KM, log-rank, Cox PH from scratch
│   │   └── weight_trajectory.py
│   │
│   ├── model/
│   │   └── trajectory_model.py
│   │
│   └── viz/
│       └── figures_real.py
│
├── docs/
│   ├── lab_writeup.md
│   └── NeuroTrack_Concepts_Reference.docx
│
└── results/                         # gitignored
```

---

## Quick Start (Demo Mode)

```bash
git clone https://github.com/axshoe/NeuroTrack
cd NeuroTrack
pip install -r requirements.txt
python pipeline.py --output-dir results_demo
```

---

## Full Pipeline (Real Data)

See `SETUP.md` for complete instructions.

```bash
# Download FAERS (2–4 hours)
python src/data/faers_downloader.py --output-dir data/faers_raw --start-year 2014 --end-year 2024

# Run full pipeline
python pipeline.py --faers-dir data/faers_raw --output-dir results/ --train-model

# Generate figures from real results
python src/viz/figures_real.py --results-dir results --output-dir results/figures
```

---

## Methods

### Disproportionality Statistics

| Measure | Signal Criterion | Reference |
|---|---|---|
| ROR | Lower 95% CI > 1, n ≥ 3 | Rothman et al. 2004 |
| IC (IC025) | IC025 > 0, n ≥ 3 | Norén et al. 2006 |
| PRR | PRR ≥ 2, χ² ≥ 4, n ≥ 3 | Evans et al. 2001 |

Multiple testing: Bonferroni and Benjamini-Hochberg FDR both reported.

### Survival Analysis

- **Kaplan-Meier**: Greenwood variance, log-log CI transformation
- **Log-rank test**: exact Mantel formula with hypergeometric variance
- **Cox PH**: partial likelihood via L-BFGS-B; Schoenfeld residuals for PH testing

### Prediction Model

XGBoost, one classifier per AE category, stratified 5-fold CV, AUROC and AUPRC reported per fold.

---

## Limitations

FAERS is a spontaneous reporting database, not a cohort study. All outputs are pharmacovigilance signals, not causal estimates. Absolute incidence rates cannot be derived from FAERS. All signals require clinical validation before any use in prescribing decisions. See `docs/NeuroTrack_Concepts_Reference.docx` for a full enumeration of limitations.

---

## Citation

```
Xiu, A. (2026). NeuroTrack: Adverse Effect Trajectory Modeling for Migraine
Preventives in Adolescent Females. The Xiu Lab (MiSOF Framework).
https://github.com/axshoe/NeuroTrack
```

---

## License

MIT License.

*A. Xiu | The Xiu Lab 2026 | thexiulab.org*
