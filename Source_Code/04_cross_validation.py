"""Step 11 - candidate models (logreg, rf) x preprocessing configurations x 4 validation strategies (development only).

C1-C5 follow the workflow literally (one change from C1). Logistic regression does not converge without
scaling, so it also gets S_* runs (one change from C3_scale_standard). X_* runs are sensitivity analyses.
Resumable: every (strategy, model, config) is saved in Results/_parts; use --budget to stop early.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from preprocessing import SEED, build_pipeline, load_dev_and_folds, mask_missing

ROOT = Path(__file__).resolve().parents[1]
DATA, TAB, FIG, PARTS = ROOT / "Data", ROOT / "Results/Tables", ROOT / "Results/Figures", ROOT / "Results/_parts"
STRATEGIES = ["stratified5", "temporal", "spatial_sensor", "spatial_zone"]
C1 = dict(scale=False, clip=False, imputer="median")
STD = dict(scale=True, clip=False, scaler="standard", imputer="median")


def cfg(kw, ref, component, data="base"):
    return dict(kw=kw, ref=ref, component=component, data=data)


CONFIGS = {
    "C1_basic": cfg(C1, "C1_basic", "reference"),
    "C2_impute_median": cfg(C1, "C2_impute_median", "imputation (5% artificial missing)", "missing"),
    "C2_impute_mean": cfg({**C1, "imputer": "mean"}, "C2_impute_median", "imputation", "missing"),
    "C2_impute_knn": cfg({**C1, "imputer": "knn"}, "C2_impute_median", "imputation", "missing"),
    "C3_scale_standard": cfg(STD, "C1_basic", "scaling"),
    "C3_scale_robust": cfg({**STD, "scaler": "robust"}, "C1_basic", "scaling"),
    "C4_clip_iqr": cfg({**C1, "clip": True, "clip_method": "iqr"}, "C1_basic", "outliers"),
    "C4_clip_winsor": cfg({**C1, "clip": True, "clip_method": "winsor"}, "C1_basic", "outliers"),
    "C5_temporal": cfg(C1, "C1_basic", "per-sensor temporal features", "lags"),
    "X_temporal_global": cfg(C1, "C1_basic", "sensitivity: global-series lags", "lags_global"),
    "X_no_soil_moisture": cfg(C1, "C1_basic", "sensitivity: soil_moisture removed", "no_sm"),
    # logistic regression only, reference = standard scaling
    "S_clip_iqr": cfg({**STD, "clip": True}, "C3_scale_standard", "outliers (scaled)"),
    "S_temporal": cfg(STD, "C3_scale_standard", "per-sensor temporal features (scaled)", "lags"),
    "S_impute_median": cfg(STD, "S_impute_median", "imputation (scaled)", "missing"),
    "S_impute_knn": cfg({**STD, "imputer": "knn"}, "S_impute_median", "imputation (scaled)", "missing"),
    "S_no_soil_moisture": cfg(STD, "C3_scale_standard", "sensitivity: soil_moisture removed", "no_sm"),
}


MODELS = {
    "logreg": lambda: LogisticRegression(max_iter=1000, random_state=SEED),
    "rf": lambda: RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
}
SCALE_SENSITIVE = {"logreg"}                 # gets the S_* (scaled reference) runs


def model_for(name):
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; use one of {sorted(MODELS)}")
    return MODELS[name]()


def datasets():
    X, y, _ = load_dev_and_folds(scheme="stratified5")
    d = {"base": X, "missing": mask_missing(X, .05), "no_sm": X.drop(columns="soil_moisture_pct")}
    for key, f in (("lags", "temporal_features.csv"), ("lags_global", "temporal_features_global.csv")):
        d[key] = load_dev_and_folds(temporal_features=DATA / f, scheme="stratified5")[0]
    return d, y


def run(models, strategies, budget):
    PARTS.mkdir(parents=True, exist_ok=True)
    data, y = datasets()
    classes = sorted(y.unique())
    start = time.time()
    for strat in strategies:
        folds = load_dev_and_folds(scheme=strat)[2]
        for mname in models:
            for cname, c in CONFIGS.items():
                part = PARTS / f"{strat}__{mname}__{cname}"
                if (mname not in SCALE_SENSITIVE and cname.startswith("S_")) or part.with_suffix(".done").exists():
                    continue
                if time.time() - start > budget:
                    print("budget reached, run again")
                    return
                X, metrics, preds = data[c["data"]], [], []
                for k, (tr, va) in enumerate(folds):
                    pipe = build_pipeline(model_for(mname), X.iloc[tr], **c["kw"])
                    t = time.perf_counter()
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        pipe.fit(X.iloc[tr], y.iloc[tr])
                    fit_t, t = time.perf_counter() - t, time.perf_counter()
                    proba = pipe.predict_proba(X.iloc[va])
                    pred = pipe.classes_[proba.argmax(1)]
                    pred_t = time.perf_counter() - t
                    yv = y.iloc[va]
                    conv = bool(np.max(pipe.named_steps["model"].n_iter_) < 1000) if mname == "logreg" else True
                    row = dict(validation_strategy=strat, repeat_id=0, fold_id=k, model_name=mname,
                               preprocessing_config=cname, component=c["component"], reference_config=c["ref"],
                               accuracy=accuracy_score(yv, pred), macro_f1=f1_score(yv, pred, average="macro"),
                               weighted_f1=f1_score(yv, pred, average="weighted"),
                               balanced_accuracy=balanced_accuracy_score(yv, pred), train_time_s=fit_t,
                               inference_time_s=pred_t, n_train=len(tr), n_val=len(va), converged=conv)
                    p, r, f, _ = precision_recall_fscore_support(yv, pred, labels=classes, zero_division=0)
                    for cl, a, b, e in zip(classes, p, r, f):
                        row[f"precision_{cl}"], row[f"recall_{cl}"], row[f"f1_{cl}"] = a, b, e
                    metrics.append(row)
                    out = pd.DataFrame({"row_id": X.index[va], "y_true": yv.to_numpy(), "y_pred": pred,
                                        "validation_strategy": strat, "repeat_id": 0, "fold_id": k,
                                        "model_name": mname, "preprocessing_config": cname})
                    for i, cl in enumerate(pipe.classes_):
                        out[f"proba_{cl}"] = proba[:, i].round(5)
                    preds.append(out)
                pd.DataFrame(metrics).to_csv(f"{part}.metrics", index=False)
                pd.concat(preds).to_csv(f"{part}.preds", index=False)
                part.with_suffix(".done").touch()
                print(strat, mname, cname, round(np.mean([m["macro_f1"] for m in metrics]), 3), flush=True)


def aggregate():
    fm = pd.concat([pd.read_csv(f) for f in sorted(PARTS.glob("*.metrics"))], ignore_index=True)
    pr = pd.concat([pd.read_csv(f) for f in sorted(PARTS.glob("*.preds"))], ignore_index=True)
    fm.to_csv(TAB / "fold_metrics.csv", index=False)
    pr.to_csv(TAB / "fold_predictions.csv", index=False)
    keys = ["validation_strategy", "model_name", "preprocessing_config", "component", "reference_config"]
    cols = ["accuracy", "macro_f1", "weighted_f1", "balanced_accuracy", "train_time_s", "inference_time_s"]
    res = fm.groupby(keys)[cols].agg(["mean", "std"])
    res.columns = ["_".join(c) for c in res.columns]
    per = fm.groupby(keys)[[c for c in fm if c.startswith(("precision_", "recall_", "f1_"))]].mean()
    g = fm.groupby(keys)
    res = res.join(per).assign(n_folds=g.size(), all_folds_converged=g.converged.all()).reset_index()
    idx = res.set_index(["validation_strategy", "model_name", "preprocessing_config"]).macro_f1_mean
    res["delta_macro_f1_vs_reference"] = [r.macro_f1_mean - idx[(r.validation_strategy, r.model_name, r.reference_config)]
                                          for r in res.itertuples()]
    res.to_csv(TAB / "compare_cv_results.csv", index=False)
    # best configuration per model and strategy (stress-test and sensitivity runs excluded)
    ok = res[~res.preprocessing_config.str.contains("impute|^X_|no_soil")]
    best = ok.loc[ok.groupby(["validation_strategy", "model_name"]).macro_f1_mean.idxmax()]
    best[["validation_strategy", "model_name", "preprocessing_config", "macro_f1_mean", "macro_f1_std",
          "balanced_accuracy_mean"]].to_csv(TAB / "best_configs.csv", index=False)

    models = sorted(res.model_name.unique())
    fig, axes = plt.subplots(len(models), 1, figsize=(14, 5 * len(models)), squeeze=False)
    for ax, m in zip(axes[:, 0], models):
        t = res[res.model_name == m].pivot(index="preprocessing_config", columns="validation_strategy", values="macro_f1_mean")
        e = res[res.model_name == m].pivot(index="preprocessing_config", columns="validation_strategy", values="macro_f1_std")
        t.plot.bar(ax=ax, yerr=e, capsize=2, title=f"{m}: macro-F1 (mean ± std over folds)")
        ax.set_xlabel(""); ax.grid(axis="y", alpha=.3); ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "cv_results_comparison.png", dpi=140); plt.close(fig)

    classes = sorted(pr.y_true.unique())
    fig, axes = plt.subplots(len(models), 4, figsize=(20, 4.8 * len(models)), squeeze=False)
    for i, m in enumerate(models):
        for j, s in enumerate(STRATEGIES):
            c = best[(best.model_name == m) & (best.validation_strategy == s)].preprocessing_config.iloc[0]
            x = pr[(pr.model_name == m) & (pr.validation_strategy == s) & (pr.preprocessing_config == c)]
            cm = confusion_matrix(x.y_true, x.y_pred, labels=classes, normalize="true")
            ax = axes[i, j]
            ax.imshow(cm, cmap="Greens", vmin=0, vmax=1)
            ax.set_xticks(range(5), classes, rotation=45, ha="right"); ax.set_yticks(range(5), classes)
            for a in range(5):
                for b in range(5):
                    ax.text(b, a, f"{cm[a, b]:.2f}", ha="center", va="center", color="white" if cm[a, b] > .55 else "black")
            ax.set_title(f"{m} | {s} | {c}", fontsize=10); ax.set_xlabel("predicted"); ax.set_ylabel("true")
    fig.tight_layout(); fig.savefig(FIG / "confusion_matrix.png", dpi=130); plt.close(fig)
    json.dump({"models": {m: str(MODELS[m]()) for m in models},
               "seed": SEED, "strategies": STRATEGIES, "configs": CONFIGS}, open(DATA / "experiment_config.json", "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--strategies", default=",".join(STRATEGIES))
    ap.add_argument("--budget", type=float, default=1e9)
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate()
    else:
        run(a.models.split(","), a.strategies.split(","), a.budget)
