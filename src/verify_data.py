"""Stage 1 verification (streaming): read Open Discourse speeches feather in
record batches, compute stats incrementally, write core columns to parquet."""
import json
import collections
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

RAW = "data/raw"
OUT = {}

pol = pd.read_feather(f"{RAW}/politicians.feather")
fac = pd.read_feather(f"{RAW}/factions.feather")
et = pd.read_feather(f"{RAW}/electoral_terms.feather")
OUT["rows"] = {"politicians": len(pol), "factions": len(fac),
               "electoral_terms": len(et)}
OUT["factions_table"] = [
    {"id": int(r.id), "abbreviation": r.abbreviation, "full_name": r.full_name}
    for r in fac.itertuples()
]
OUT["missing_politicians"] = {c: int(pol[c].isna().sum()) for c in pol.columns}

src = pa.memory_map(f"{RAW}/speeches.feather", "r")
rdr = pa.ipc.open_file(src)

CORE = ["id", "politician_id", "faction_id", "date", "electoral_term",
        "session", "position_short", "speech_content"]

n = 0
date_min, date_max = None, None
per_term = collections.Counter()
per_faction = collections.Counter()
positions = collections.Counter()
missing = collections.Counter()
politicians_seen = set()
sessions_seen = set()
word_counts = []          # per-speech word counts (int array, ~3.6 MB total)
empty = 0

writer = None
for i in range(rdr.num_record_batches):
    batch = rdr.get_batch(i)
    t = batch.to_pandas()
    n += len(t)
    dmin, dmax = t["date"].min(), t["date"].max()
    date_min = dmin if date_min is None or dmin < date_min else date_min
    date_max = dmax if date_max is None or dmax > date_max else date_max
    per_term.update(t["electoral_term"].value_counts().to_dict())
    per_faction.update(t["faction_id"].value_counts().to_dict())
    positions.update(t["position_short"].value_counts(dropna=False).to_dict())
    for c in CORE:
        missing[c] += int(t[c].isna().sum())
    politicians_seen.update(t["politician_id"].dropna().unique().tolist())
    sessions_seen.update(t["session"].dropna().unique().tolist())
    txt = t["speech_content"].fillna("")
    wc = txt.str.split().str.len().to_numpy()
    word_counts.append(wc)
    empty += int((txt.str.len() == 0).sum())

    core = t[CORE].rename(columns={"speech_content": "text"})
    at = pa.Table.from_pandas(core, preserve_index=False)
    if writer is None:
        writer = pq.ParquetWriter("data/processed/speeches_core.parquet",
                                  at.schema, compression="zstd")
    writer.write_table(at)
writer.close()

wc = np.concatenate(word_counts)
OUT["rows"]["speeches"] = int(n)
OUT["date_range"] = [str(date_min), str(date_max)]
OUT["speeches_per_term"] = {int(k): int(v) for k, v in sorted(per_term.items())}
fmap = dict(zip(fac["id"], fac["abbreviation"]))
fname = dict(zip(fac["id"], fac["full_name"]))
OUT["faction_distribution"] = [
    {"faction_id": int(fid), "abbreviation": fmap.get(fid),
     "full_name": fname.get(fid), "speeches": int(c)}
    for fid, c in per_faction.most_common()
]
OUT["text_stats"] = {
    "mean_words": float(wc.mean()),
    "median_words": float(np.median(wc)),
    "min_words": int(wc.min()),
    "max_words": int(wc.max()),
    "pct_under_20_words": float((wc < 20).mean() * 100),
    "pct_empty": float(empty / n * 100),
    "total_words": int(wc.sum()),
}
OUT["missing_speeches"] = {c: int(missing[c]) for c in CORE}
OUT["unique_politicians_in_speeches"] = len(politicians_seen)
OUT["unique_sessions"] = len(sessions_seen)
OUT["positions"] = {str(k): int(v) for k, v in positions.most_common(15)}
OUT["core_rows"] = int(n)

with open("results/stage1_verification.json", "w") as f:
    json.dump(OUT, f, indent=2, ensure_ascii=False, default=str)
print(json.dumps(OUT, indent=2, ensure_ascii=False, default=str))
