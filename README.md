# Precision agriculture: data exploration, cleaning and cross-validation (Group 12, Part 1)

Classification of `environmental_condition` (5 classes) from 15,000 sensor readings taken every 30 minutes.
Models: logistic regression and random forest.

**Team:** Khedri Manel, Ait Hocine Khadidja, Bouakkaz Madjeda, Boutria Manal

## Contents
| Folder / file | What is inside |
|---|---|
| `Data/` | Original dataset, cleaned data, metadata, split indices, configurations (CSV and JSON) |
| `Source_Code/` | All Python scripts |
| `Results/Tables/` | Quality reports, diagnostics, metrics and predictions |
| `Results/Figures/` | All figures |
| `Report/` | Report (PDF, Word, HTML) |
| `requirements.txt` | Python dependencies |

## Setup
Requires **Python 3.12 or newer**.

```bash
git lfs install
git clone https://github.com/ManelBoutria/projet_ml_part1.git
cd projet_ml_part1
pip install -r requirements.txt
```

`Results/Tables/fold_predictions.csv` is stored with Git LFS. If it is only a few lines long, run `git lfs pull`.

## Run
Run from the project root. The input is `Data/precision_agriculture_dataset.csv`, which is never modified.

```bash
python Source_Code/run_all.py            # main workflow (about 20 min on one CPU)
python Source_Code/run_all.py --extras   # also feature selection and resampling (slow)
```

Results in `Data/` and `Results/` are overwritten.

## Execution order
| Script | What it does |
|---|---|
| `phase1_data_prep.py` | Phase 1: cleaning, metadata, decisions, manifest, quality report |
| `02_temporal_spatial_analysis.py` | Exploration and Steps 1-4 (time, sensors, dependence, lead-lag) |
| `03_make_splits.py` | Steps 5-8: test set, gap and cross-validation folds |
| `temporal_features.py` | Step 10: past-only temporal features |
| `04_cross_validation.py` | Steps 9 and 11: model and preprocessing comparison |
| `leakage_checks.py` | Leakage checks |
| `report_diagnostics.py` | Diagnostic numbers quoted in the report |
| `feature_selection.py`, `resampling.py` | ANOVA, RFE, L1 and class-imbalance experiments (`--extras`) |

`preprocessing.py` and `outliers_scaling.py` are modules used by these scripts.

`04_cross_validation.py` saves progress in `Results/_parts`. Delete that folder to recompute after a change.

## Rebuild the report (optional)
```bash
playwright install chromium
python Source_Code/build_report.py
```
This writes the HTML and PDF versions. The Word version was converted separately from the HTML.

## Configurations
- **C1-C5:** basic, imputation, scaling, outlier handling and temporal features.
- **S_*:** the same changes on scaled logistic regression, which does not converge without scaling.
- **X_* and `*_no_soil_moisture`:** sensitivity analyses.

## Validation
Stratified K-fold, TimeSeriesSplit (48-row gap) and GroupKFold by sensor and by zone. The last 3,000 rows are a test
set that has not been used to evaluate any model. The sensor and zone folds are a sensitivity analysis only, because
these identifiers do not describe stable physical sites.
