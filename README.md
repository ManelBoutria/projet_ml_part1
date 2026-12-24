# Group12 - Precision agriculture: data analysis and cross-validation (Part 1)

Target: `environmental_condition` (5 classes). Input: `Data/precision_agriculture_dataset.csv` (15,000 rows, never modified).

## Run
```bash
pip install -r requirements.txt          # tested with Python 3.12.3
python Source_Code/run_all.py            # whole workflow (about 20 min on one CPU)
python Source_Code/run_all.py --extras   # also feature selection and resampling (slow)
```
`04_cross_validation.py` resumes from `Results/_parts`; delete that folder to recompute.

## Order
| Script | Workflow step |
|---|---|
| phase1_data_prep.py | Phase 1: cleaning, metadata, decisions, manifest, quality report |
| 02_temporal_spatial_analysis.py | Exploration and Steps 1-4 |
| 03_make_splits.py | Steps 5-8 |
| temporal_features.py | Step 10 |
| 04_cross_validation.py (uses preprocessing.py) | Steps 9 and 11 |
| leakage_checks.py | Mandatory leakage checks |
| report_diagnostics.py | Diagnostic numbers of report chapters 2-3 |
| build_report.py (needs playwright: run `playwright install chromium` once) | Report/Group12_Report.html and .pdf; run after `run_all.py --extras` |

## Models
Logistic regression and random forest (any other `--models` name raises an error).

## Configurations
C1-C5 follow the workflow. S_* repeat some of them on scaled logistic regression (it does not converge unscaled).
X_* and *_no_soil_moisture are sensitivity analyses.

## Note
feature_selection_* and resampling_* files in Results were produced by the group's earlier run (same data and folds).

## Still to add
Presentation/Group12_Presentation.pptx (plus PDF export).
