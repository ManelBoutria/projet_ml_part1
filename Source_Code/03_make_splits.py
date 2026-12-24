"""Phase 3 (Steps 5-8): development / gap / test and every CV split, with CSV, JSON and configs."""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupKFold, RepeatedStratifiedKFold, StratifiedKFold, TimeSeriesSplit

DATA = Path(__file__).resolve().parents[1] / "Data"
TARGET, SEED, GAP, VERSION = "environmental_condition", 42, 48, "data_clean.csv v1.0"


def dump(obj, name):
    json.dump(obj, open(DATA / name, "w"), indent=1, default=str)


def main():
    df = pd.read_csv(DATA / "data_clean.csv", parse_dates=["timestamp"]).set_index("row_id")
    meta = pd.read_csv(DATA / "data_metadata.csv").set_index("row_id")
    assert df.timestamp.is_monotonic_increasing and (df.timestamp.diff().dropna() == pd.Timedelta("30min")).all()
    n_test = int(len(df) * .2)
    cut = len(df) - n_test
    parts = {"dev": df.iloc[:cut - GAP], "gap": df.iloc[cut - GAP:cut], "test": df.iloc[cut:]}
    summary = {}
    for n, p in parts.items():
        label = "development" if n == "dev" else n
        pd.DataFrame({"row_id": p.index, "timestamp": p.timestamp, "partition": label}).to_csv(DATA / f"{n}_index.csv", index=False)
        summary[label] = {"rows": len(p), "start": p.timestamp.iloc[0], "end": p.timestamp.iloc[-1]}
    dump({"rule": "chronological: development, 48-row (24 h) gap, last 20 % test", "gap_rows": GAP,
          "dataset_version": VERSION, "partitions": summary,
          "note": "the chronological test measures future-time performance only, not new-location performance"},
         "split_summary.json")
    dev = parts["dev"]
    y = dev[TARGET]

    def build(folds, keys, gap=False):
        out = []
        for ids, (tr, va) in folds:
            sets = [("train", dev.index[tr]), ("validation", dev.index[va])]
            if gap:
                sets.insert(1, ("gap", dev.index[tr.max() + 1:va.min()]))
                assert len(sets[1][1]) == GAP
            assert not set(sets[0][1]) & set(sets[-1][1])
            out += [pd.DataFrame({**dict(zip(keys, ids)), "row_id": r, "split": s}) for s, r in sets]
        return pd.concat(out, ignore_index=True)

    def to_json(sp, keys, name):
        recs = []
        for k, g in sp.groupby(keys):
            rec = {a: (b if isinstance(b, str) else int(b)) for a, b in zip(keys, k)}
            if "grouping" in keys:
                for s in ("train", "validation"):
                    rec[f"{s}_group_ids"] = sorted(g.loc[g.split == s, "group_id"].astype(str).unique())
            for s in g.split.unique():
                rec[f"{s}_row_ids"] = g.loc[g.split == s, "row_id"].tolist()
            recs.append(rec)
        dump(recs, name)

    def counts(sp, keys, name):
        d = sp[sp.split != "gap"].assign(**{"class": lambda t: y.loc[t.row_id].to_numpy()})
        c = d.groupby(keys + ["split", "class"]).size().rename("count").reset_index()
        c["proportion"] = c["count"] / c.groupby(keys + ["split"])["count"].transform("sum")
        c.to_csv(DATA / name, index=False)

    k2 = ["repeat_id", "fold_id"]
    st = build([((i // 10, i % 10), s) for i, s in
                enumerate(RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=SEED).split(dev, y))], k2)
    assert (st[st.split == "validation"].groupby(["repeat_id", "row_id"]).size() == 1).all()
    st.to_csv(DATA / "splits_stratified.csv", index=False)
    to_json(st, k2, "splits_stratified.json"); counts(st, k2, "stratified_class_counts.csv")
    dump({"n_splits": 10, "n_repeats": 3, "random_state": SEED, "target": TARGET, "dataset_version": VERSION},
         "stratified_cv_config.json")

    s5 = build([((0, i), s) for i, s in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(dev, y))], k2)
    s5.to_csv(DATA / "splits_stratified5.csv", index=False)
    to_json(s5, k2, "splits_stratified5.json"); counts(s5, k2, "stratified5_class_counts.csv")
    dump({"n_splits": 5, "shuffle": True, "random_state": SEED, "use": "Step 11", "dataset_version": VERSION},
         "stratified5_cv_config.json")

    tp = build([((i,), s) for i, s in enumerate(TimeSeriesSplit(5, gap=GAP).split(dev))], ["fold_id"], gap=True)
    tp["timestamp"] = df.loc[tp.row_id, "timestamp"].to_numpy()
    tp.to_csv(DATA / "splits_temporal.csv", index=False)
    to_json(tp, ["fold_id"], "splits_temporal.json"); counts(tp, ["fold_id"], "temporal_class_counts.csv")
    tp.groupby(["fold_id", "split"]).timestamp.agg(start="min", end="max", rows="count").to_csv(DATA / "temporal_fold_summary.csv")
    dump({"n_splits": 5, "gap": GAP, "timestamp_column": "timestamp", "ordering": "ascending", "dataset_version": VERSION},
         "temporal_cv_config.json")

    spatial = []
    for col in ("sensor_node_id", "field_zone"):
        groups = meta.loc[dev.index, col]
        m = build([((col, i), s) for i, s in enumerate(GroupKFold(5).split(dev, y, groups))], ["grouping", "fold_id"])
        m["group_id"] = meta.loc[m.row_id, col].to_numpy()
        spatial.append(m)
    sp = pd.concat(spatial, ignore_index=True)
    sp.to_csv(DATA / "splits_spatial.csv", index=False)
    to_json(sp, ["grouping", "fold_id"], "splits_spatial.json")
    counts(sp, ["grouping", "fold_id"], "spatial_class_counts.csv")
    dump({"splitter": "GroupKFold", "n_splits": 5, "grouping_columns": ["sensor_node_id", "field_zone"],
          "dataset_version": VERSION}, "spatial_cv_config.json")


if __name__ == "__main__":
    main()
