"""Stage 2: cleaning + dataset build (streaming, memory-safe).

Reads data/processed/speeches_core.parquet in batches and builds the
supervised faction-classification dataset:

  Pass 1: count, per faction, MP speeches (position_short ==
          "Member of Parliament", faction_id != -1) with >= 20 words.
          Classes = factions with >= 3,000 such speeches.
  Pass 2: stream again, keep only final-class rows, assign each row to
          train / validation / test by a deterministic hash of its id
          (80 / 10 / 10, stratified in expectation within each class),
          and write data/processed/{train,validation,test}.parquet.

Outputs (git-ignored data files + results):
  data/processed/train.parquet, validation.parquet, test.parquet
  results/stage2_dataset_summary.json
"""
import collections
import hashlib
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

CORE = "data/processed/speeches_core.parquet"
BATCH = 50_000
MIN_WORDS = 20
MIN_CLASS = 3_000
SEED = 42

fac = pd.read_feather("data/raw/factions.feather")
fmap = dict(zip(fac["id"], fac["abbreviation"]))


def split_of(speech_id: int) -> str:
    h = hashlib.sha1(f"{SEED}:{speech_id}".encode()).digest()
    u = int.from_bytes(h[:4], "big") / 2**32
    if u < 0.80:
        return "train"
    if u < 0.90:
        return "validation"
    return "test"


# ---------------- Pass 1: per-faction counts after filtering ----------------
pf = pq.ParquetFile(CORE)
per_faction = collections.Counter()
total_mp_labelled = 0
total_mp_ge20 = 0
n_rows = 0
word_counts = []  # kept-speech word counts only (~300k ints)

for batch in pf.iter_batches(
        batch_size=BATCH,
        columns=["position_short", "faction_id", "text"]):
    t = batch.to_pandas()
    n_rows += len(t)
    mp = t["position_short"] == "Member of Parliament"
    lab = mp & (t["faction_id"] != -1)
    total_mp_labelled += int(lab.sum())
    if not lab.any():
        continue
    sub = t.loc[lab, ["faction_id", "text"]]
    wc = sub["text"].fillna("").str.split().str.len().to_numpy()
    keep = wc >= MIN_WORDS
    total_mp_ge20 += int(keep.sum())
    per_faction.update(sub.loc[keep, "faction_id"].value_counts().to_dict())
    word_counts.append(wc[keep])

wc_all = np.concatenate(word_counts)
final_classes = sorted(
    (fid for fid, c in per_faction.items() if c >= MIN_CLASS),
    key=lambda fid: -per_faction[fid])
final_set = set(final_classes)
print("Pass 1 done: rows scanned", n_rows,
      "| MP labelled", total_mp_labelled,
      "| MP >=20 words", total_mp_ge20)
print("Per-faction counts (>=20 words):",
      {fmap.get(k): int(v) for k, v in per_faction.most_common()})
print("Final classes:", [fmap.get(f) for f in final_classes])

# ---------------- Pass 2: build splits ----------------
writers = {}
split_counts = {s: collections.Counter() for s in ("train", "validation", "test")}
split_words = {s: [] for s in ("train", "validation", "test")}
split_dates = {s: [None, None] for s in ("train", "validation", "test")}
kept = 0

for batch in pf.iter_batches(
        batch_size=BATCH,
        columns=["id", "politician_id", "faction_id", "date",
                 "electoral_term", "session", "position_short", "text"]):
    t = batch.to_pandas()
    mp = t["position_short"] == "Member of Parliament"
    lab = mp & (t["faction_id"] != -1) & t["faction_id"].isin(final_set)
    if not lab.any():
        continue
    sub = t.loc[lab].copy()
    wc = sub["text"].fillna("").str.split().str.len().to_numpy()
    sub["n_words"] = wc
    sub = sub[sub["n_words"] >= MIN_WORDS]
    if sub.empty:
        continue
    sub["faction"] = sub["faction_id"].map(fmap)
    sub["split"] = [split_of(int(i)) for i in sub["id"]]
    sub = sub[["id", "politician_id", "faction_id", "faction", "date",
               "electoral_term", "session", "n_words", "text", "split"]]
    for name, grp in sub.groupby("split"):
        table = pa.Table.from_pandas(grp.drop(columns=["split"]),
                                     preserve_index=False)
        if name not in writers:
            writers[name] = pq.ParquetWriter(
                f"data/processed/{name}.parquet", table.schema,
                compression="zstd")
        writers[name].write_table(table)
        split_counts[name].update(grp["faction"].value_counts().to_dict())
        split_words[name].append(grp["n_words"].to_numpy())
        dmin, dmax = grp["date"].min(), grp["date"].max()
        cur = split_dates[name]
        split_dates[name] = [
            dmin if cur[0] is None or dmin < cur[0] else cur[0],
            dmax if cur[1] is None or dmax > cur[1] else cur[1]]
    kept += len(sub)

for w in writers.values():
    w.close()

summary = {
    "stage": 2,
    "seed": SEED,
    "min_words": MIN_WORDS,
    "min_class_speeches": MIN_CLASS,
    "splits": {"train": 0.80, "validation": 0.10, "test": 0.10},
    "funnel": {
        "total_speeches_scanned": int(n_rows),
        "mp_labelled_speeches": int(total_mp_labelled),
        "mp_labelled_ge20_words": int(total_mp_ge20),
        "kept_after_class_filter": int(kept),
        "dropped_no_faction_or_not_mp": int(n_rows - total_mp_labelled),
        "dropped_under_20_words_mp_labelled": int(total_mp_labelled - total_mp_ge20),
        "dropped_small_classes": int(total_mp_ge20 - kept),
    },
    "classes": [
        {"faction_id": int(fid), "abbreviation": fmap.get(fid),
         "speeches": int(per_faction[fid])}
        for fid in final_classes
    ],
    "excluded_factions_under_3000_after_filter": [
        {"faction_id": int(fid), "abbreviation": fmap.get(fid),
         "speeches": int(c)}
        for fid, c in per_faction.most_common() if fid not in final_set
    ],
    "split_sizes": {},
    "split_word_stats": {},
    "split_date_ranges": {},
}
for name in ("train", "validation", "test"):
    total = sum(split_counts[name].values())
    w = np.concatenate(split_words[name]) if split_words[name] else np.array([])
    summary["split_sizes"][name] = {
        "total": int(total),
        "per_class": {k: int(v) for k, v in
                      sorted(split_counts[name].items(),
                             key=lambda kv: -kv[1])},
    }
    summary["split_word_stats"][name] = {
        "mean_words": float(w.mean()),
        "median_words": float(np.median(w)),
        "min_words": int(w.min()),
        "max_words": int(w.max()),
    }
    summary["split_date_ranges"][name] = [
        str(split_dates[name][0]), str(split_dates[name][1])]

with open("results/stage2_dataset_summary.json", "w") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print(json.dumps(summary, indent=2, ensure_ascii=False))
print("Kept rows total:", kept)
