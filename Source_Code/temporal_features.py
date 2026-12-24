"""Step 10 - causal temporal features (workflow: lags are computed within each sensor series).

Official (C5):  Data/temporal_features.csv           lags / rolling mean inside each sensor_node_id
Sensitivity:    Data/temporal_features_global.csv    lags on the single time-ordered series
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

LAG_VARIABLES = ["air_temperature_c", "relative_humidity_pct", "soil_moisture_pct"]
LAGS, WINDOW = [1, 2], 6
ROOT = Path(__file__).resolve().parents[1]


def make_temporal_features(df, par_capteur=True):
    ts = pd.to_datetime(df["timestamp"])
    assert ts.is_monotonic_increasing, "rows must be in chronological order"
    out = pd.DataFrame(index=df.index)
    hour = ts.dt.hour + ts.dt.minute / 60
    out["hour_sin"], out["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    for v in LAG_VARIABLES:
        g = df.groupby("sensor_node_id")[v] if par_capteur else df[v]
        for k in LAGS:
            out[f"{v}_lag{k}"] = g.shift(k)                       # past only
        if par_capteur:                                           # current row excluded
            out[f"{v}_roll6_mean"] = g.transform(lambda s: s.shift(1).rolling(WINDOW).mean())
        else:
            out[f"{v}_roll6_mean"] = g.shift(1).rolling(WINDOW).mean()
    return out


def main():
    data = ROOT / "Data"
    df = pd.read_csv(data / "data_clean.csv").merge(pd.read_csv(data / "data_metadata.csv"), on="row_id")
    for name, per_sensor in (("temporal_features.csv", True), ("temporal_features_global.csv", False)):
        f = make_temporal_features(df, per_sensor)
        f.insert(0, "row_id", df.row_id)
        f.to_csv(data / name, index=False)
    json.dump({"source_columns": ["timestamp", "sensor_node_id"] + LAG_VARIABLES,
               "formulas": {"hour_sin": "sin(2*pi*hour/24)", "hour_cos": "cos(2*pi*hour/24)",
                            "lagk": "k-th previous reading of the same sensor",
                            "roll6_mean": "mean of the 6 previous readings of the same sensor"},
               "lag_direction": "past only", "grouped_by_sensor": True,
               "boundary_handling": "rows without history are NaN, imputed by the training-fold median",
               "availability_assumption": "earlier readings of the sensor are available at prediction time; no target is used",
               "limitation": "sensor readings are irregularly spaced (median about 10.5 h) and sensor metadata are unstable",
               "sensitivity_variant": "temporal_features_global.csv"},
              open(data / "temporal_feature_manifest.json", "w"), indent=2)


if __name__ == "__main__":
    main()
