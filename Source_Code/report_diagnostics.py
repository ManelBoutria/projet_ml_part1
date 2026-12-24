"""Diagnostic numbers quoted in the report (Chapters 2-3). DEVELOPMENT rows only.
Writes Results/Tables/outlier_diagnostics.csv, isolation_forest_by_class.csv, cycle_amplitude.csv, report_facts.csv."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA, TAB, TARGET = ROOT / "Data", ROOT / "Results/Tables", "environmental_condition"


def main():
    df = pd.read_csv(DATA / "data_clean.csv", parse_dates=["timestamp"])
    meta = pd.read_csv(DATA / "data_metadata.csv")
    ids = pd.read_csv(DATA / "dev_index.csv").row_id
    dev = df[df.row_id.isin(ids)].merge(meta, on="row_id")
    num = [c for c in df.select_dtypes("number").columns if c != "row_id"]

    rows = []
    for c in num:
        s = dev[c]
        q1, q3 = s.quantile([.25, .75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        rows.append(dict(variable=c, min=s.min(), max=s.max(), mean=s.mean(), std=s.std(), skew=s.skew(),
                         iqr_outlier_pct=100 * ((s < lo) | (s > hi)).mean(), zero_pct=100 * (s == 0).mean()))
    pd.DataFrame(rows).to_csv(TAB / "outlier_diagnostics.csv", index=False)

    flag = IsolationForest(contamination="auto", random_state=42).fit_predict(
        StandardScaler().fit_transform(dev[num])) == -1
    iso = pd.Series(flag).groupby(dev[TARGET].to_numpy()).agg(["sum", "count", "mean"])
    iso.to_csv(TAB / "isolation_forest_by_class.csv", index_label="class")

    hour, month = dev.timestamp.dt.hour, dev.timestamp.dt.to_period("M")
    amp = [dict(variable=c, daily_amplitude_std=np.ptp(dev.groupby(hour)[c].mean()) / dev[c].std(),
                monthly_amplitude_std=np.ptp(dev.groupby(month)[c].mean()) / dev[c].std()) for c in num]
    pd.DataFrame(amp).sort_values("daily_amplitude_std", ascending=False).to_csv(TAB / "cycle_amplitude.csv", index=False)

    facts = {}
    dry = dev[TARGET] == "Dry_Stress"
    facts["dry_stress_vs_soil_moisture_le_35_exceptions_dev"] = int((dry != (dev.soil_moisture_pct <= 35)).sum())
    g = dev.groupby("sensor_node_id")
    for c in ("sensor_node_id", "field_zone"):
        t = pd.crosstab(dev[c], dev[TARGET])
        facts[f"cramers_v_{c}_vs_class"] = np.sqrt(chi2_contingency(t)[0] / (t.to_numpy().sum() * (min(t.shape) - 1)))
    for c in ("air_temperature_c", "relative_humidity_pct"):
        facts[f"lag1_corr_global_{c}"] = dev[c].corr(dev[c].shift(1))
        facts[f"lag1_corr_per_sensor_{c}"] = dev[c].corr(g[c].shift(1))
    facts["median_hours_between_readings_of_a_sensor"] = g.timestamp.diff().median().total_seconds() / 3600
    facts["dev_heat_stress_min_air_temp"] = dev.loc[dev[TARGET] == "Heat_Stress", "air_temperature_c"].min()
    for k, v in dev[TARGET].value_counts().items():
        facts[f"dev_count_{k}"] = int(v)
    corr = dev[num].corr().abs()
    facts["pairs_abs_r_ge_0.8"] = int((np.triu(corr, 1) >= .8).sum())
    vif = np.diag(np.linalg.pinv(dev[num].corr().to_numpy()))
    for c, v in zip(num, vif):
        if v > 10:
            facts[f"vif_{c}"] = v
    pd.Series(facts, name="value").to_csv(TAB / "report_facts.csv", index_label="fact")


if __name__ == "__main__":
    main()
