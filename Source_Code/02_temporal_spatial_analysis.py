"""Phase 1 (descriptive exploration) and Phase 2 (Steps 1-4).
Schema / timestamp / spatial metadata checks use all rows. Anything involving dependencies, drift or
lead-lag uses the DEVELOPMENT rows only, so the final test set cannot influence a choice."""
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller, kpss, pacf

ROOT = Path(__file__).resolve().parents[1]
DATA, TAB, FIG = ROOT / "Data", ROOT / "Results/Tables", ROOT / "Results/Figures"
TARGET, STEP = "environmental_condition", pd.Timedelta(minutes=30)
KEY = ["air_temperature_c", "relative_humidity_pct", "soil_moisture_pct", "solar_radiation_w_m2"]
PAIRS = [("solar_radiation_w_m2", "air_temperature_c"), ("solar_radiation_w_m2", "soil_temperature_c"),
         ("air_temperature_c", "relative_humidity_pct"), ("air_temperature_c", "soil_temperature_c"),
         ("relative_humidity_pct", "soil_moisture_pct"), ("air_temperature_c", "soil_moisture_pct")]


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=130)
    plt.close("all")


def main():
    raw = pd.read_csv(DATA / "precision_agriculture_dataset.csv", parse_dates=["timestamp"])
    n_test = int(len(raw) * .2)
    dev = raw.iloc[:len(raw) - n_test - 48].copy()
    nums = [c for c in pd.read_csv(DATA / "data_clean.csv", nrows=5).select_dtypes("number").columns if c != "row_id"]

    # ---- descriptive exploration (development rows)
    pd.read_csv(DATA / "data_clean.csv").drop(columns="row_id").describe().T.to_csv(
        TAB / "Exploratory_Data.csv", index_label="variable")
    for name, kind in (("histograms.png", "hist"), ("boxplots.png", "box")):
        fig, axes = plt.subplots(int(np.ceil(len(nums) / 4)), 4, figsize=(14, 2.6 * np.ceil(len(nums) / 4)))
        for ax in axes.flat[len(nums):]:
            ax.axis("off")
        for ax, c in zip(axes.flat, nums):
            ax.hist(dev[c], bins=40) if kind == "hist" else ax.boxplot(dev[c])
            ax.set_title(c, fontsize=9)
        save(name)
    corr = dev[nums].corr()
    plt.figure(figsize=(11, 9))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1); plt.colorbar()
    plt.xticks(range(len(nums)), nums, rotation=90, fontsize=8); plt.yticks(range(len(nums)), nums, fontsize=8)
    plt.title("Pearson correlation (development rows)")
    save("correlation_matrix.png")
    vc = dev[TARGET].value_counts()
    plt.figure(figsize=(7, 4)); plt.bar(vc.index, vc.values); plt.title("Target distribution (development)")
    save("target_distribution.png")

    # ---- Step 1: time axis
    T = []

    def add(section, variable, statistic, value, note="", p=np.nan):
        T.append(dict(section=section, variable=variable, statistic=statistic, value=value,
                      p_value=p, interpretation=note))

    d = raw.timestamp.diff().dropna()
    for k, v in [("count", len(raw)), ("min", raw.timestamp.min()), ("max", raw.timestamp.max()),
                 ("duplicates", int(raw.timestamp.duplicated().sum())),
                 ("chronological", bool(raw.timestamp.is_monotonic_increasing)),
                 ("dominant_interval", d.mode()[0]), ("irregular_intervals", int((d != STEP).sum())),
                 ("missing_intervals", int(((d[d > STEP] / STEP) - 1).sum()))]:
        add("time_axis", "timestamp", k, v, "regular 30-minute series; no artificial rows created")
    fig, ax = plt.subplots(2, 1, figsize=(11, 5))
    ax[0].plot(raw.timestamp.iloc[1:], d.dt.total_seconds() / 60)
    ax[0].set_ylabel("minutes since previous row")
    raw.set_index("timestamp").resample("D").size().plot(ax=ax[1])
    ax[1].set_ylabel("rows per day")
    save("timestamp_checks.png")

    # ---- Step 3: dependencies, stationarity, cycles, drift
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for v in nums:
            s = dev[v]
            a = adfuller(s, autolag="AIC")[1]
            k = kpss(s, regression="c", nlags="auto")[1]
            lb = acorr_ljungbox(s, lags=[48])["lb_pvalue"].iloc[0]
            add("ADF", v, "p (H0: unit root)", "", "rejects unit root" if a < .05 else "unit root not rejected", a)
            add("KPSS", v, "p (H0: level-stationary)", "",
                "rejects stationarity" if k < .05 else "stationarity not rejected (p is bounded to 0.01-0.10)", k)
            add("Ljung-Box lag 48", v, "p (H0: no autocorrelation)", "",
                "serial dependence" if lb < .05 else "no dependence detected", lb)
            pc = pacf(s, nlags=2, method="ywm")
            add("PACF", v, "lag1 / lag2", f"{pc[1]:.3f} / {pc[2]:.3f}", "selected lags 1-2" if abs(pc[1]) > .1 else "")
    fig, ax = plt.subplots(len(KEY), 2, figsize=(12, 3 * len(KEY)))
    for i, v in enumerate(KEY):
        plot_acf(dev[v], lags=96, ax=ax[i, 0], title=f"ACF {v}")
        plot_pacf(dev[v], lags=96, ax=ax[i, 1], title=f"PACF {v}", method="ywm")
    save("acf_pacf.png")

    hour, month = dev.timestamp.dt.hour, dev.timestamp.dt.to_period("M").astype(str)
    fig, ax = plt.subplots(len(KEY), 1, figsize=(11, 2.4 * len(KEY)))
    for a, v in zip(ax, KEY):
        a.plot(dev.timestamp, dev[v], lw=.3); a.set_title(v, fontsize=9)
    save("variables_over_time.png")
    fig, ax = plt.subplots(2, 2, figsize=(11, 6))
    for a, v in zip(ax.flat, KEY):
        dev.groupby(hour)[v].mean().plot(ax=a, title=f"{v}: mean by hour")
    save("seasonality_mesure.png")
    pd.crosstab(month, dev[TARGET], normalize="index").plot(figsize=(11, 4), marker="o")
    plt.title("Class proportions by month"); save("target_drift_mesure.png")
    p = chi2_contingency(pd.crosstab(month, dev[TARGET]))[1]
    add("drift", TARGET, "chi2 class x month", "",
        "no drift detected" if p >= .05 else "class mix differs between months (test assumes independent rows)", p)
    fig, ax = plt.subplots(2, 1, figsize=(10, 6))
    dev.groupby(hour).size().plot.bar(ax=ax[0], title="Observations by hour")
    pd.crosstab(hour, dev[TARGET], normalize="index").plot(ax=ax[1], title="Class proportions by hour")
    save("date_per_hour.png")
    pd.DataFrame(T).to_csv(TAB / "Exploratory_temporal.csv", index=False)

    # ---- Step 4: lead-lag. corr(x[t-lag], y[t]); lag > 0 = past of x, lag < 0 = FUTURE of x
    rows = []
    for x, y in PAIRS:
        curve = {k: dev[y].corr(dev[x].shift(k)) for k in range(-12, 13)}
        best = max(curve, key=lambda k: abs(curve[k]))
        for k, r in curve.items():
            rows.append(dict(x=x, y=y, series="global", lag_steps=k, lag_hours=k / 2, correlation=r,
                             direction="past_to_present" if k > 0 else "same_time" if k == 0 else "FUTURE_to_present",
                             selected=k == best,
                             interpretation=("negligible relationship (|r|<0.05): no lag justified" if abs(curve[best]) < .05 else
                                             "not usable: needs future values" if k < 0 else "usable if x is observed")))
        g = dev.groupby("sensor_node_id")[x]
        for k in (1, 2):
            rows.append(dict(x=x, y=y, series="per_sensor", lag_steps=k, lag_hours=np.nan,
                             correlation=dev[y].corr(g.shift(k)), direction="past_to_present", selected=False,
                             interpretation="k-th previous reading of the sensor; spacing irregular"))
    ll = pd.DataFrame(rows)
    ll.to_csv(TAB / "lead_lag_analysis.csv", index=False)
    fig, ax = plt.subplots(2, 3, figsize=(13, 6), sharex=True)
    for a, (x, y) in zip(ax.flat, PAIRS):
        c = ll[(ll.x == x) & (ll.y == y) & (ll.series == "global")]
        a.plot(c.lag_hours, c.correlation, marker=".")
        a.axvspan(-6, 0, color="red", alpha=.08); a.axvline(0, color="k", lw=.5)
        a.set_title(f"{x.split('_')[0]}(t-lag) vs {y.split('_')[0]} {y.split('_')[1]}(t)", fontsize=9)
        a.set_xlabel("lag (h); shaded = future")
    save("lead_lag_plot.png")

    # ---- Step 2: sensors and spatial groups
    tab = pd.crosstab(raw.sensor_node_id, raw.field_zone)
    tab.to_csv(TAB / "sensor_zone_cross_tab.csv")
    out = []
    for col in ("sensor_node_id", "field_zone"):
        box = raw.groupby(col).agg(a=("latitude", "min"), b=("latitude", "max"),
                                   c=("longitude", "min"), d=("longitude", "max"))
        for gid, g in raw.groupby(col):
            r = box.loc[gid]
            overlap = int(((box.a <= r.b) & (box.b >= r.a) & (box.c <= r.d) & (box.d >= r.c)).sum() - 1)
            coords = len(g[["latitude", "longitude"]].drop_duplicates())
            out.append(dict(candidate=col, group_id=gid, observations=len(g), n_zones=g.field_zone.nunique(),
                            n_sensors=g.sensor_node_id.nunique(), distinct_coordinates=coords,
                            latitude_std=g.latitude.std(), longitude_std=g.longitude.std(),
                            coordinates_stable=coords == 1, overlapping_groups=overlap))
    diag = pd.DataFrame(out)
    diag.to_csv(DATA / "spatial_diagnostics.csv", index=False)
    s = diag[diag.candidate == "sensor_node_id"]
    text = f"""# Spatial grouping decision

## Evidence ({len(raw)} rows)
- {raw.sensor_node_id.nunique()} sensors, {raw.field_zone.nunique()} zones; each sensor appears in {s.n_zones.min()}-{s.n_zones.max()} zones.
- Distinct coordinate pairs per sensor: {s.distinct_coordinates.min()}-{s.distinct_coordinates.max()} (not a fixed location).
- Each sensor's bounding box overlaps at least {s.overlapping_groups.min()} other sensors.

## Decision
No reliable independent spatial group exists, so no spatial generalisation is claimed.
GroupKFold by sensor_node_id and field_zone is still run because Step 11 asks for both; read it as a sensitivity analysis.

## Limitations
- Sensor folds test unseen sensor IDs, not unseen places.
- Zone folds keep the same sensor IDs in training and validation.
"""
    for folder in (DATA, ROOT / "Report"):
        (folder / "spatial_group_decision.md").write_text(text)


if __name__ == "__main__":
    main()
