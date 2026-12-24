"""Builds Report/Group12_Report.html (+ .pdf if playwright is installed). Tables are read from the result files."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
TAB, FIG, DATA, REP = ROOT / "Results/Tables", ROOT / "Results/Figures", ROOT / "Data", ROOT / "Report"
S = ["stratified5", "temporal", "spatial_sensor", "spatial_zone"]
SN = ["Stratified", "Temporal", "By sensor*", "By zone*"]
NAME = {"logreg": "Logistic regression", "rf": "Random forest"}
CL = ["Adverse", "Dry_Stress", "Heat_Stress", "High_Humidity", "Optimal"]
R = pd.read_csv(TAB / "compare_cv_results.csv").set_index(["model_name", "preprocessing_config", "validation_strategy"])
F = pd.read_csv(TAB / "fold_metrics.csv")
read = lambda n: pd.read_csv(TAB / n)
H, ntab, nfig = [], 0, 0


def h(x):
    H.append(x)


def p(*xs):
    for x in xs:
        h(f"<p>{x}</p>")


def ul(*xs):
    h("<ul>" + "".join(f"<li>{x}</li>" for x in xs) + "</ul>")


APP_A, APP_B = [], []


def table(caption, head, rows, app=False):
    global ntab
    t = ("<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr></thead><tbody>"
         + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table>")
    if app:
        ntab += 1
        APP_B.append(f"<p class='cap'><b>Table B.{ntab}:</b> {caption}</p>{t}")
        h(f"<p class='ref'>→ Table B.{ntab} (Appendix B): {caption}.</p>")
    else:
        h(t)


def figure(name, caption):
    global nfig
    nfig += 1
    APP_A.append(f'<figure><img src="{(FIG / name).as_uri()}"><figcaption><b>Figure A.{nfig}:</b> {caption}</figcaption></figure>')
    h(f"<p class='ref'>→ Figure A.{nfig} (Appendix A): {caption}.</p>")


def chapter(n, author, title, intro):
    h(f"<p class='k ch'>Chapter {n} · {author}</p><h2>{n}. {title}</h2><div class='box'>{intro}</div>")


def box(x, y, w, hgt, fill, edge, title, *lines):
    out = f"<rect x='{x}' y='{y}' width='{w}' height='{hgt}' rx='8' fill='{fill}' stroke='{edge}' stroke-width='1.5'/>"
    cy = y + (hgt - 17 * (1 + len(lines))) / 2 + 13
    out += f"<text x='{x + w / 2}' y='{cy}' font-weight='bold'>{title}</text>"
    return out + "".join(f"<text x='{x + w / 2}' y='{cy + 17 * i}' font-size='12.5'>{t}</text>" for i, t in enumerate(lines, 1))


def svg_png(name, w, hgt, body):
    """Render a diagram to PNG, so the same picture appears in the PDF and in the Word file."""
    from playwright.sync_api import sync_playwright
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{hgt}' font-family='Carlito,Calibri,sans-serif' font-size='14' "
           "text-anchor='middle' fill='#222'><defs><marker id='a' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' "
           "orient='auto'><path d='M0 0L10 5L0 10z' fill='#2f5d50'/></marker></defs>" + body.replace("fill='none'", "fill='none'") + "</svg>")
    with sync_playwright() as pw:
        br = pw.chromium.launch()
        pg = br.new_page(viewport={"width": w, "height": hgt}, device_scale_factor=2.5)
        pg.set_content("<body style='margin:0'>" + svg)
        pg.screenshot(path=str(FIG / name))
        br.close()


def arrow(d, dash=False):
    colour, extra = ("#b5533c", " stroke-dasharray='6 5'") if dash else ("#2f5d50", "")
    return f"<path d='{d}' fill='none' stroke='{colour}' stroke-width='1.8'{extra} marker-end='url(#a)'/>"


def diagrams():
    g, e = "#e3f0e9", "#3d7a62"
    y = box(150, 8, 420, 52, "#f2f2f2", "#777", "Raw sensor data", "15,000 rows × 32 columns · 5 classes · one reading every 30 min")
    y += arrow("M360 60V80") + box(60, 80, 600, 74, g, e, "Chapter 1 · Data exploration and initial cleaning",
                                   "0 missing values · 0 duplicates · imbalance 10.5 : 1", "3 leakage columns removed · fixed cleaning rules")
    y += arrow("M360 154V176") + box(60, 176, 600, 74, "#e4ecf7", "#4a6fa5", "Chapter 2 · Temporal analysis, features and data splits",
                                     "Regular 30-min series · strong daily cycle · no target drift", "Per-sensor lags and hour features · folds saved once, used by everyone")
    y += arrow("M210 250V274") + arrow("M510 250V274")
    y += box(60, 274, 285, 66, "#ffffff", "#4a6fa5", "Development set", "11,952 rows", "all analysis and tuning")
    y += box(375, 274, 285, 66, "#fbe9e3", "#b5533c", "Locked test set (after a 24 h gap)", "last 3,000 rows", "final evaluation only")
    y += arrow("M210 340V366") + box(60, 366, 600, 74, "#f9efdc", "#b8862f", "Chapter 3 · Outliers and leak-free scaling",
                                     "No row removed · zero-inflated columns never clipped", "Imputer → clipper → scaler, fitted inside each training fold")
    y += arrow("M360 440V464") + box(60, 464, 600, 92, "#efe6f3", "#80579a", "Chapter 4 · Pipeline, model comparison, selection, resampling",
                                     "Logistic regression and random forest · C1–C5 × 4 validation strategies",
                                     "ANOVA / RFE / L1 selection · SMOTE, ADASYN, undersampling, class weights", "18 leakage checks")
    y += arrow("M360 556V580") + box(60, 580, 600, 74, g, e, "Conclusions carried forward",
                                     "Scaling decides logistic regression · clipping and temporal features add little",
                                     "Temporal validation is the estimate to quote for future data")
    y += arrow("M360 654V678") + box(150, 678, 420, 52, "#fbe9e3", "#b5533c", "Next step: hyperparameter tuning",
                                     "then one final test (not yet run)")
    y += arrow("M660 307H695V704H572", dash=True)
    svg_png("report_workflow.png", 720, 740, y)
    steps = [("Raw data", "(chronological)"), ("Lock test", "(last 20%, 24 h gap)"), ("Temporal analysis", "(development only)"),
             ("Decision gate", ""), ("Features and", "saved splits")]
    y = ""
    for i, (t1, t2) in enumerate(steps):
        x = 5 + i * 182
        y += f"<rect x='{x}' y='10' width='142' height='54' rx='8' fill='#e4ecf7' stroke='#4a6fa5' stroke-width='1.5'/>"
        y += f"<text x='{x + 71}' y='{33 if t2 else 42}'>{t1}</text><text x='{x + 71}' y='50'>{t2}</text>"
        if i < 4:
            y += arrow(f"M{x + 146} 37H{x + 178}")
    svg_png("report_steps.png", 880, 74, y)


def ms(m, c, s, met="macro_f1"):
    r = R.loc[(m, c, s)]
    return f"{r[met + '_mean']:.3f} ± {r[met + '_std']:.3f}"


def make_figures():
    cfg = ["C1_basic", "C3_scale_standard", "C3_scale_robust", "C4_clip_iqr", "C5_temporal"]
    lab = ["C1", "C3 standard", "C3 robust", "C4 IQR", "C5 temporal"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for a, m in zip(ax, NAME):
        for i, (s, sn) in enumerate(zip(S, SN)):
            a.bar([x + .2 * i - .3 for x in range(5)], [R.loc[(m, c, s)].macro_f1_mean for c in cfg], .2,
                  yerr=[R.loc[(m, c, s)].macro_f1_std for c in cfg], label=sn)
        a.set_xticks(range(5), lab, rotation=20); a.set_title(NAME[m]); a.set_ylim(0, 1.05); a.grid(axis="y", alpha=.3)
    ax[0].set_ylabel("macro-F1"); ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "report_macro_f1.png", dpi=150); plt.close(fig)
    pr = read("fold_predictions.csv")[["y_true", "y_pred", "model_name", "preprocessing_config", "validation_strategy"]]
    fig, ax = plt.subplots(2, 2, figsize=(9, 8))
    for i, (m, c) in enumerate([("logreg", "C3_scale_standard"), ("rf", "C1_basic")]):
        for j, s in enumerate(S[:2]):
            x = pr[(pr.model_name == m) & (pr.preprocessing_config == c) & (pr.validation_strategy == s)]
            cm = confusion_matrix(x.y_true, x.y_pred, labels=CL, normalize="true")
            a = ax[i, j]; a.imshow(cm, cmap="Greens", vmin=0, vmax=1)
            a.set_xticks(range(5), CL, rotation=40, ha="right", fontsize=8); a.set_yticks(range(5), CL, fontsize=8)
            for u in range(5):
                for v in range(5):
                    a.text(v, u, f"{cm[u, v]:.2f}", ha="center", va="center", fontsize=8, color="white" if cm[u, v] > .55 else "black")
            a.set_title(f"{NAME[m]}, {SN[j].lower()}", fontsize=10); a.set_xlabel("predicted"); a.set_ylabel("true")
    fig.tight_layout(); fig.savefig(FIG / "report_confusion.png", dpi=150); plt.close(fig)


def build():
    make_figures()
    diagrams()
    facts = read("report_facts.csv").set_index("fact").value
    h("<p class='k'>Mini-project · Precision agriculture monitoring using ML models</p>"
      "<h1>From raw sensor readings to a leak-free model comparison</h1>"
      "<p>Data exploration, temporal analysis and splits, outliers and scaling, preprocessing and model comparison</p>"
      "<p><b>Khedri Manel · Ait Hocine Khadidja · Bouakkaz Madjeda · Boutria Manal</b><br>"
      "<span class='m'>Predicted variable: <code>environmental_condition</code> (5 classes)<br>"
      "Repository: github.com/ManelBoutria/precision-agriculture-preprocessing</span></p><h3 class='gw'>Global workflow</h3>")
    h(f"<figure class='flow'><img src='{(FIG / 'report_workflow.png').as_uri()}'><figcaption>Figure 0.1: the whole project on one page. "
      "Each chapter uses what the previous one produced.</figcaption></figure>")
    chapter(1, "Khedri Manel", "Data exploration and initial cleaning", "Everything starts with knowing the data. This chapter states the project objectives and records the first phase: loading, quality checks, leakage removal, exploration and cleaning.")
    h("<h3>1.1 Objectives</h3>")
    p("The project classifies <code>environmental_condition</code> into five classes from precision-agriculture sensor data "
      "(1 January to 8 November 2024, 30 sensor IDs, 5 zones). The aim is a reproducible, leakage-free workflow: deterministic "
      "cleaning, temporal and spatial diagnostics, saved splits, preprocessing fitted inside each fold, and a comparison of "
      "<b>logistic regression</b> (scale-sensitive) and <b>random forest</b> (tree-based).")
    h("<h3>1.2 Quality checks and cleaning</h3>")
    p("The original file is never modified. A permanent <code>row_id</code> (0 to 14,999, the row position in the original file) "
      "is added. The checks found no missing value, duplicated row, duplicated timestamp, unparseable timestamp or physically "
      "impossible value.")
    table("Columns removed or set aside (cleaning_decisions.csv)", ["Columns", "Action", "Evidence"], [
        ["irrigation_status", "removed (leakage)", "'On' for 3,557 rows, exactly the 3,557 Dry_Stress rows"],
        ["irrigation_amount_l, water_flow_rate_l_min", "removed (leakage)", "non-zero only when irrigation is On"],
        ["sensor_node_id, field_zone, latitude, longitude", "moved to data_metadata.csv", "not stable physical sites (section 2.2)"]])
    p("<code>data_clean.csv</code> has 15,000 rows and 26 columns: <code>row_id</code>, timestamp, target and 23 raw predictors. "
      "Nothing is imputed, scaled, clipped, selected or resampled in it.")
    cd = read("class_distribution.csv")
    table("Class distribution (all rows)", ["Class", "Count", "%"], [[r["class"], f"{r['count']:,}", f"{r.percentage:.2f}"] for _, r in cd.iterrows()])
    p("The largest class is 10.55 times the smallest, so macro-F1 and balanced accuracy are the main metrics. The descriptive "
      "statistics of Exploratory_Data.csv and this table use all rows; they were not used to fit transformations or select features.")

    chapter(2, "Ait Hocine Khadidja", "Temporal analysis, temporal features and data splits", "The data are clean, but each row carries a timestamp. Before any statistic is used to take a decision, we must know whether time matters and set the test rows aside.")
    h("<h3>2.1 Time axis</h3>")
    p("All 14,999 intervals are exactly 30 minutes: no gap, duplicate or irregular step. A 24-hour gap therefore equals 48 rows. "
      "All dependency, drift and lead-lag analyses below use the development rows only.")
    h(f"<p class='ref'>Steps of this chapter:</p><figure><img src='{(FIG / 'report_steps.png').as_uri()}'></figure>")
    h("<h3>2.2 Sensors and spatial groups</h3>")
    p("Every sensor ID appears in all 5 zones, has 453 to 553 distinct coordinate pairs and a bounding box overlapping the 29 others. "
      f"The median time between two readings of one sensor is {facts['median_hours_between_readings_of_a_sensor']} h. "
      "No reliable independent spatial group exists, so <b>no spatial generalisation is claimed</b>. GroupKFold by sensor and by "
      "zone is still run because the workflow asks for it, and is read as a sensitivity analysis.")
    h("<h3>2.3 Dependence, stationarity, cycles and drift</h3>")
    p("For all 20 numeric variables the ADF test rejects a unit root (p &lt; 0.05) and the KPSS test does not reject level "
      "stationarity. Together they give no sign of a trend that would require differencing. The Ljung-Box test (lag 48) detects "
      "autocorrelation for the 8 variables below; for the other 12 none is detected. These tests describe the past and do not show "
      "that the future will behave in the same way.")
    e = read("Exploratory_temporal.csv")
    lb = e[(e.section == "Ljung-Box lag 48") & (e.p_value < .05)]
    pac = e[e.section == "PACF"].set_index("variable").value
    table("Variables with serial dependence", ["Variable", "Ljung-Box p", "PACF lag 1 / lag 2"],
          [[r.variable, "&lt; 0.001" if r.p_value < .001 else f"{r.p_value:.3f}", pac[r.variable]] for r in lb.itertuples()])
    p("co2_ppm is significant (p = 0.041) but its partial autocorrelation is close to zero; with 20 tests this may be a chance "
      "result. Daily cycles are strong: the range of the hourly means is 2.4 to 2.7 standard deviations for temperature, radiation, "
      "light, humidity and evapotranspiration, against at most 0.05 for their monthly means. Ten months of data cannot establish "
      "yearly seasonality. A chi-square test of month against class gives p = 0.67: no target drift is detected.")
    figure("acf_pacf.png", "ACF and PACF of air temperature, humidity, soil moisture and solar radiation")
    figure("seasonality_mesure.png", "Mean of four variables by hour of day")
    figure("target_drift_mesure.png", "Class proportions by month")
    figure("date_per_hour.png", "Observations and class proportions by hour")
    h("<h3>2.4 Lead-lag relationships</h3>")
    ll = read("lead_lag_analysis.csv")
    table("Best lag within ±6 h on the global series (positive = first variable precedes)", ["Pair", "Best lag (h)", "Correlation"],
          [[f"{r.x} → {r.y}", f"{r.lag_hours:+.1f}" if r.lag_hours else "0", f"{r.correlation:.3f}"] for r in ll[ll.selected == True].itertuples()])
    p("The four strong relationships are simultaneous. The two non-zero best lags have |r| &lt; 0.02 and justify no lag feature; "
      "one of them points to the future and could not be used in any case. Per-sensor lead-lag correlations reach at most 0.05.")
    figure("lead_lag_plot.png", "Correlation against lag; the shaded side needs future values")
    h("<h3>2.5 Splits</h3>")
    table("Validation protocol (saved once, reused by every experiment)", ["Scheme", "Setting", "Role"], [
        ["Final test", "last 20 % (3,000 rows, from 2024-09-07), after a 48-row gap", "final evaluation only"],
        ["StratifiedKFold", "10 folds × 3 repeats, seed 42", "Step 6; feature selection and resampling"],
        ["StratifiedKFold", "5 folds, seed 42", "Step 11 random reference"],
        ["TimeSeriesSplit", "5 expanding folds, 48-row gap", "future-time performance"],
        ["GroupKFold", "5 folds by sensor_node_id and by field_zone", "sensitivity analysis"]])
    fs = pd.read_csv(DATA / "temporal_fold_summary.csv")
    table("Temporal folds", ["Fold", "Training rows", "Validation from", "Validation to"],
          [[f + 1, f"{g.loc[g.split == 'train', 'rows'].iloc[0]:,}", g.loc[g.split == 'validation', 'start'].iloc[0][:10],
            g.loc[g.split == 'validation', 'end'].iloc[0][:10]] for f, g in fs.groupby("fold_id")])
    p("The chronological test set measures performance on a later period only. It does not measure performance at a new location.")
    h("<h3>2.6 Temporal features</h3>")
    p("For air temperature, relative humidity and soil moisture: lag 1, lag 2 and the mean of the 6 previous readings, computed "
      "<b>within each sensor</b> as the workflow requires, plus hour_sin and hour_cos (11 columns). Only earlier readings are used, "
      "never the target. Rows without enough history are imputed with the training-fold median. We assume that earlier readings "
      "of the sensor are available at prediction time.")
    p(f"Per-sensor lags carry little information: the lag-1 correlation of air temperature is {facts['lag1_corr_per_sensor_air_temperature_c']:.3f} "
      f"per sensor against {facts['lag1_corr_global_air_temperature_c']:.3f} on the global series (humidity: "
      f"{facts['lag1_corr_per_sensor_relative_humidity_pct']:.3f} against {facts['lag1_corr_global_relative_humidity_pct']:.3f}). "
      "Lags on the global series are therefore also tested, as a sensitivity analysis (X_temporal_global).")

    chapter(3, "Bouakkaz Madjeda", "Outlier investigation and leak-free feature scaling", "Chapter 2 fixed which rows may be studied: the 11,952 development rows. On them we look at the distributions and decide what to do with extreme values and very different numerical ranges.")
    h("<h3>3.1 Diagnostics (development rows)</h3>")
    od = read("outlier_diagnostics.csv")
    table("Distribution of the 20 numeric variables", ["Variable", "Min", "Max", "Mean", "Std", "Skew", "IQR outliers %", "Zeros %"],
          [[r.variable, f"{r['min']:g}", f"{r['max']:g}", f"{r['mean']:.2f}", f"{r['std']:.2f}", f"{r.skew_:.2f}", f"{r.iqr_outlier_pct:.2f}", f"{r.zero_pct:.1f}"]
           for _, r in od.rename(columns={"skew": "skew_"}).iterrows()], app=True)
    iso = read("isolation_forest_by_class.csv").set_index("class")
    ul("No physically impossible value was found.",
       "rainfall_mm is zero in 85 % of rows, so its IQR is 0 and the IQR rule would call every rain event an outlier. "
       "solar_radiation_w_m2 and light_intensity_lux contain 54 % night-time zeros. These three columns are never clipped.",
       "wind_speed_m_s has a real right tail (skewness 1.39, 3.23 % IQR outliers).",
       f"Isolation Forest flags {int(iso['sum'].sum()):,} rows ({100 * iso['sum'].sum() / iso['count'].sum():.1f} %): "
       f"{100 * iso.loc['Heat_Stress', 'mean']:.1f} % of Heat_Stress against {100 * iso.loc['Optimal', 'mean']:.1f} % of Optimal. "
       f"All Heat_Stress rows have an air temperature of at least {facts['dev_heat_stress_min_air_temp']:g} °C, so extreme readings carry signal.")
    p("<b>Decision:</b> no row is removed. Clipping is tested as an option (C4), with bounds learned on each training fold and capped "
      "by physical limits.")
    h("<h3>3.2 Effect of scaling and clipping</h3>")
    table("Macro-F1 for outlier and scaling choices", ["Model", "Configuration", "Stratified", "Temporal"],
          [[NAME[m], c, ms(m, c, "stratified5"), ms(m, c, "temporal")] for m, c in
           [("logreg", "C1_basic"), ("logreg", "C4_clip_iqr"), ("logreg", "C3_scale_standard"), ("logreg", "C3_scale_robust"), ("logreg", "S_clip_iqr"),
            ("rf", "C1_basic"), ("rf", "C3_scale_standard"), ("rf", "C3_scale_robust"), ("rf", "C4_clip_iqr"), ("rf", "C4_clip_winsor")]], app=True)
    ul("Scaling is necessary for logistic regression: macro-F1 rises from 0.533 to 0.815 (stratified) and from 0.547 to 0.793 (temporal). "
       "Without scaling the solver does not converge within 1,000 iterations.",
       "StandardScaler is slightly ahead of RobustScaler (0.815 against 0.806; 0.793 against 0.778). The gap is small compared with the gain from scaling.",
       "Clipping has no measurable effect: on scaled logistic regression it gives 0.816 against 0.815, and random forest stays at 0.996.",
       "Random forest is insensitive to scaling, as expected for a threshold-based model.")

    chapter(4, "Boutria Manal", "Leak-free preprocessing, feature engineering and model comparison", "All the ingredients are ready: cleaned data (Chapter 1), folds and time features (Chapter 2), clipping and scaling rules (Chapter 3). This chapter assembles them in one pipeline and tests which choices really matter.")
    h("<h3>4.1 Pipeline</h3>")
    p("Imputation, clipping, scaling, one-hot encoding, feature selection and resampling are steps of one pipeline fitted on the "
      "training fold only. Validation rows are transformed with the fitted objects and never resampled. After one-hot encoding of "
      "crop_type, growth_stage and sensor_status, the 23 predictors give 33 columns.")
    table("Configurations (one change from the stated reference)", ["Name", "Content", "Reference"], [
        ["C1_basic", "median imputation, one-hot; no scaling, no clipping", "-"],
        ["C2_impute_*", "median / mean / KNN with 5 % of numeric cells removed at random", "C2 median"],
        ["C3_scale_*", "StandardScaler or RobustScaler", "C1"],
        ["C4_clip_*", "IQR clipping or 1–99 % winsorization", "C1"],
        ["C5_temporal", "per-sensor temporal features", "C1"],
        ["S_*", "logistic regression only: same changes on top of standard scaling", "C3 standard"],
        ["X_*", "sensitivity: global-series lags; soil moisture removed", "C1"]])
    h("<h3>4.2 Results</h3>")
    for m in NAME:
        cfgs = sorted(R.loc[m].index.get_level_values(0).unique())
        table(f"{NAME[m]}: macro-F1, mean ± standard deviation over 5 folds", ["Configuration"] + SN, [[c] + [ms(m, c, s) for s in S] for c in cfgs], app=True)
    p("* Sensitivity analysis only. S_impute_* runs are compared with each other, like C2. The real data have no missing value, "
      "so C2 is an artificial stress test.")
    p("<b>Convergence warning.</b> Logistic regression does not converge without scaling. Its C1, C2, C4, C5 and X_ results are "
      "not reliable estimates; conclusions about this model use the C3 and S_ runs.")
    figure("report_macro_f1.png", "Macro-F1 of the main configurations")
    best = [("logreg", "S_temporal"), ("rf", "C1_basic")]
    ref = [("logreg", "C3_scale_standard"), ("rf", "C1_basic")]
    mets = ["accuracy", "macro_f1", "weighted_f1", "balanced_accuracy"]
    table("All four metrics for the two reference configurations", ["Model", "Strategy", "Accuracy", "Macro-F1", "Weighted-F1", "Balanced acc."],
          [[NAME[m], sn] + [ms(m, c, s, x) for x in mets] for m, c in ref for s, sn in zip(S, SN)], app=True)
    bc = read("best_configs.csv")
    table("Highest mean macro-F1 per strategy (stress tests and X_ runs excluded)", ["Strategy", "Model", "Configuration", "Macro-F1"],
          [[SN[S.index(r.validation_strategy)], NAME[r.model_name], r.preprocessing_config, f"{r.macro_f1_mean:.3f}"] for r in bc.itertuples()])
    p("Random forest configurations differ by less than one standard deviation, so these names do not identify a truly better "
      "preprocessing choice for that model.")
    rows = []
    for m, c in ref:
        for cl in CL:
            a, b = R.loc[(m, c, "stratified5")], R.loc[(m, c, "temporal")]
            rows.append([NAME[m], cl] + [f"{x[k + '_' + cl]:.3f}" for x in (a, b) for k in ("precision", "recall", "f1")])
    table("Per-class precision, recall and F1 (C3 standard for logistic regression, C1 for random forest)",
          ["Model", "Class", "Strat. P", "Strat. R", "Strat. F1", "Temp. P", "Temp. R", "Temp. F1"], rows, app=True)
    figure("report_confusion.png", "Row-normalised confusion matrices (diagonal = recall)")
    p("Logistic regression mainly fails on <b>Adverse</b> (recall about 0.35), mostly confused with Optimal. Random forest recovers it.")
    table("Temporal macro-F1 fold by fold", ["Model, configuration", "Fold 1", "Fold 2", "Fold 3", "Fold 4", "Fold 5"],
          [[f"{NAME[m]}, {c}"] + [f"{v:.3f}" for v in F[(F.model_name == m) & (F.preprocessing_config == c) & (F.validation_strategy == "temporal")].sort_values("fold_id").macro_f1]
           for m, c in [ref[0], best[0], ref[1]]])
    p("The first fold, with only 1,944 training rows, is the weakest.")
    table("Mean time per temporal fold", ["Model, configuration", "Training (s)", "Inference (s)"],
          [[f"{NAME[m]}, {c}", f"{R.loc[(m, c, 'temporal')].train_time_s_mean:.3f}", f"{R.loc[(m, c, 'temporal')].inference_time_s_mean:.3f}"] for m, c in ref])
    h("<h3>4.3 Interpretation</h3>")
    ul("<b>Imputation (C2, S_impute):</b> for random forest, 5 % missing values lower macro-F1 from 0.996 to about 0.97 and the three "
       "imputers are equivalent. For scaled logistic regression KNN (0.772) is above median (0.751) on stratified folds and on temporal folds (0.758 against 0.730).",
       "<b>Temporal features (C5):</b> no gain for random forest (0.995 against 0.996). For scaled logistic regression the gain is small "
       "(stratified 0.815 to 0.827; temporal 0.793 to 0.804), about one temporal standard deviation or less, and one temporal fold gets worse.",
       "<b>Validation strategy:</b> temporal scores are slightly lower than stratified ones (0.793 against 0.815; 0.991 against 0.996). "
       "No drift of the class mix was detected; shorter early training windows are a plausible cause. Temporal validation is the figure to quote for future data.",
       "<b>Spatial folds:</b> their scores are close to the stratified ones. This does not show generalisation to new places: sensor "
       f"and zone are hardly associated with the class (Cramér's V {facts['cramers_v_sensor_node_id_vs_class']:.3f} and {facts['cramers_v_field_zone_vs_class']:.3f}).")
    h("<h3>4.4 Dependence on soil moisture</h3>")
    p("In the development rows, <b>Dry_Stress is exactly soil_moisture_pct ≤ 35</b> (no exception). The near-perfect random forest "
      "scores largely reflect such rules in the data, which suggests that the label was built from the sensor values.")
    table("Macro-F1 with and without soil moisture", ["Model", "Strategy", "With", "Without"],
          [[NAME[m], sn, ms(m, a, s), ms(m, b, s)] for m, a, b in [("logreg", "C3_scale_standard", "S_no_soil_moisture"), ("rf", "C1_basic", "X_no_soil_moisture")]
           for s, sn in zip(S[:2], SN[:2])])
    p("soil_moisture_pct is kept because it is a measurement available at prediction time. Whether it should be allowed is a question for the teacher.")
    h("<h3>4.5 Feature selection</h3>")
    p("ANOVA, RFE and L1 selection are fitted on each training fold. The number of features (or C) is the smallest within 0.005 "
      "macro-F1 of the best on the same folds, so the selected scores are slightly optimistic.")
    rows = []
    for sfx, sn in (("", "Stratified, 30 folds"), ("_temporal", "Temporal, 5 folds")):
        k = read(f"feature_selection_k_curve{sfx}.csv")
        rows.append([sn, "all columns", "33.0", f"{k[(k.method == 'anova') & (k.setting.astype(str) == 'all')].macro_f1.iloc[0]:.3f}"])
        rows += [[sn, r.method.upper(), f"{r.mean_n_features:.1f}", f"{r.macro_f1:.3f}"] for r in k[k.chosen].itertuples()]
    table("Feature selection (logistic regression)", ["Folds", "Method", "Features", "Macro-F1"], rows)
    p("Air temperature, relative humidity and soil moisture are selected by all three methods under both schemes. The gain is small "
      "on stratified folds (at most 0.006) and larger on temporal folds (0.793 to 0.812 with L1).")
    figure("feature_selection_k_curve.png", "Macro-F1 against number of features, stratified folds (bars: standard error)")
    h("<h3>4.6 Class imbalance</h3>")
    rows = []
    a, b = read("resampling_summary.csv"), read("resampling_summary_temporal.csv").set_index(["model", "strategy"])
    for r in a.itertuples():
        t = b.loc[(r.model, r.strategy)]
        rows.append([NAME[r.model], r.strategy, f"{r.macro_f1:.3f}", f"{r.balanced_acc:.3f}", f"{t.macro_f1:.3f}", f"{t.balanced_acc:.3f}"])
    table("Resampling and class weights (training folds only)", ["Model", "Method", "Strat. macro-F1", "Strat. bal. acc.", "Temp. macro-F1", "Temp. bal. acc."], rows)
    p("For logistic regression, SMOTE raises balanced accuracy from 0.824 to 0.851 (stratified): Adverse recall rises from 0.35 to "
      "0.60 while Optimal recall falls from 0.87 to 0.69. Macro-F1 barely changes on stratified folds (0.814 against 0.816). Random "
      "forest does not benefit, and undersampling hurts it. SMOTE and ADASYN act after one-hot encoding, so synthetic rows can "
      "have fractional category values. Resampling is not part of the default pipeline.")
    figure("resampling_comparison.png", "Resampling methods, stratified folds (bars: standard error)")
    h("<h3>4.7 Leakage control</h3>")
    lc = read("leakage_checks.csv")
    table("Automated leakage checks (leakage_checks.py)", ["Check", "Status"], [[r.check, r.status] for r in lc.itertuples()], app=True)
    p("These checks test the pipeline, splits and features. They cannot show that the dataset itself is free of shortcuts (section 4.4).")
    h("<h2>5. Limitations and conclusions</h2>")
    ul("Spatial folds are not geographic tests.", "Near-perfect random forest scores depend on deterministic-looking relations in the data.",
       "Imputation was tested on artificial missing values only.", "One random seed; the reported spread is across folds.",
       "Ten months of data: yearly seasonality and long-term drift cannot be assessed.")
    p("Random forest reaches macro-F1 of about 0.99 in the reference and preprocessing configurations without missing values or "
      "removed columns. Logistic regression needs scaling and reaches about 0.79 (temporal) to 0.82 (stratified). Clipping brings no "
      "measurable gain and temporal features little. For the next steps we carry forward median imputation, standard scaling for "
      "logistic regression, no mandatory clipping and temporal features as an option. Hyperparameter tuning comes next, followed by "
      "a single evaluation on the test set.")
    p("<b>Reproduce:</b> <code>python Source_Code/run_all.py --extras</code> (execution order in README.md).")


build()
h("<h2 class='app'>Appendix A. Figures</h2>" + "".join(APP_A))
h("<h2 class='app'>Appendix B. Detailed tables</h2>" + "".join(APP_B))
CSS = """@page{size:A4;margin:16mm 15mm} body{font-family:Carlito,Calibri,sans-serif;font-size:11pt;line-height:1.45;color:#222}
h1,h2,h3{color:#1f4638} h1{font-size:25pt;line-height:1.15;margin:8px 0} h2{font-size:19pt;border-bottom:2.5px solid #2f5d50;padding-bottom:5px;margin:4px 0 12px;break-after:avoid}
h3{font-size:13.5pt;break-after:avoid;margin:16px 0 6px} .k{color:#2f5d50;font-weight:bold;margin:0} .ch{margin-top:26px;break-after:avoid} .m{color:#666}
.gw{border-top:2.5px solid #2f5d50;padding-top:10px} .app{break-before:page} .box{background:#eef4f1;border-left:4px solid #2f5d50;padding:9px 13px;break-inside:avoid}
.ref{color:#2f5d50;font-size:10pt;margin:5px 0} table{border-collapse:collapse;width:100%;font-size:9pt;margin:8px 0;break-inside:avoid}
th{background:#2f5d50;color:#fff;text-align:left} td,th{border-bottom:1px solid #d5ddd9;padding:3px 6px} tbody tr:nth-child(even){background:#f4f7f5}
.cap{font-size:9.5pt;margin:12px 0 0;break-after:avoid} figure{margin:8px 0;break-inside:avoid;text-align:center} figcaption{text-align:left;color:#666;font-size:9.5pt}
img{max-width:100%;max-height:205mm} .flow img{max-height:152mm} code{font-size:90%}"""
REP.mkdir(exist_ok=True)
html = REP / "Group12_Report.html"
html.write_text(f"<!doctype html><meta charset='utf-8'><title>Group12 Report</title><style>{CSS}</style>{''.join(H)}", encoding="utf-8")
try:
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        br = pw.chromium.launch(); pg = br.new_page(); pg.goto(html.as_uri())
        pg.pdf(path=str(REP / "Group12_Report.pdf"), prefer_css_page_size=True, print_background=True, display_header_footer=True,
               header_template="<span></span>", footer_template="<div style='font-size:8px;width:100%;text-align:center'><span class='pageNumber'></span> / <span class='totalPages'></span></div>")
        br.close()
except ImportError:
    print("playwright not installed: open the HTML and print to PDF")
