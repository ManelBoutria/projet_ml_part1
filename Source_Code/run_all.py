"""Run the whole workflow from raw data:  python Source_Code/run_all.py   (add --extras for Steps beyond the PDF)"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "Source_Code"
STEPS = [["phase1_data_prep.py", "--csv", str(ROOT / "Data/precision_agriculture_dataset.csv"),
          "--out-data", str(ROOT / "Data"), "--out-results", str(ROOT / "Results/Tables")],
         ["02_temporal_spatial_analysis.py"], ["03_make_splits.py"], ["temporal_features.py"],
         ["04_cross_validation.py"], ["04_cross_validation.py", "--aggregate"], ["leakage_checks.py"], ["report_diagnostics.py"]]
if "--extras" in sys.argv:
    STEPS += [[f, "--folds", k] for f in ("feature_selection.py", "resampling.py") for k in ("stratified", "temporal")]
for name, *args in STEPS:
    print("==>", name, flush=True)
    subprocess.run([sys.executable, str(SRC / name), *args], cwd=ROOT, check=True)
