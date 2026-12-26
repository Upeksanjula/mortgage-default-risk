# Mortgage Default Prediction Study — Backup Package

**Student:** Upek Sanjula (D/ADC/24/0004)
**Study:** Predicting Mortgage Loan Default Risk Using Machine Learning and Data Storytelling: A Comparative Study of Logistic Regression, Random Forest, and XGBoost
**Package date:** 1 November 2026 (end of Week 1)

## Contents

| Path | What it is |
|---|---|
| `build_labels.py` | Streams Freddie Mac performance files and creates the 24-month default labels (90+ days delinquent within first 24 monthly records) |
| `build_dataset.py` | Merges origination files with labels, applies exclusion rules, handles sentinel values, writes `data/df_all.parquet` |
| `eda.py` | Produces all EDA charts and grouped-rate tables in `figs/` and `data/` |
| `raw/originations data/` | Raw Freddie Mac origination files for 2016Q1, 2017Q1, 2018Q1 (31 fields, pipe-delimited, no header) |
| `labels_*.csv` | Per-loan label summaries (months observed, default month, termination) |
| `data/df_all.parquet` | Final modelling dataset: 757,084 eligible loans with features + target |
| `data/df_<Q>.parquet` | Per-cohort datasets |
| `data/exclusion_report.txt` | Cohort accounting (loans in, excluded, eligible) |
| `data/eda_grouped_rates.csv` | Default rate by credit score, LTV, DTI bands and categories |
| `data/summary_stats.csv`, `data/missing_rates.csv` | Descriptive statistics |
| `figs/*.png` | EDA charts (8 files) |
| `Week1_Report.md` | Week 1 report (provenance, target definition, exclusions, findings) |

## How to reproduce

Requires Python 3 with: pandas, numpy, matplotlib, pyarrow, remotezip (`pip install pandas numpy matplotlib pyarrow remotezip`).

```bash
# 1. Build labels (downloads performance files from the Zenodo mirror on the fly)
python3 build_labels.py "https://zenodo.org/api/records/8401978/files/performance%20data%20(2015-2019).zip/content" "historical_data_time_2016Q1.txt" "labels_2016Q1.csv"
python3 build_labels.py "https://zenodo.org/api/records/8401978/files/performance%20data%20(2015-2019).zip/content" "historical_data_time_2017Q1.txt" "labels_2017Q1.csv"
python3 build_labels.py "https://zenodo.org/api/records/8401978/files/performance%20data%20(2015-2019).zip/content" "historical_data_time_2018Q1.txt" "labels_2018Q1.csv"

# 2. Build the modelling dataset
python3 build_dataset.py

# 3. Generate EDA
python3 eda.py
```

## Data citation

Freddie Mac, Single-Family Loan-Level Dataset, https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset.
Raw text files accessed via the Zenodo research mirror (DOI 10.5281/zenodo.8401978), which redistributes the official Freddie Mac quarterly files through the 2022Q2 performance cutoff.

## Usage note

The raw files are for academic research use only and must not be redistributed publicly. The cleaned dataset, code, and figures may be shared as part of the thesis.
