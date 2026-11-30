# Stage 2 — Cleaning log & dataset summary

Script: `src/build_dataset.py` (streaming, 50k-row batches; peak memory stayed
well under the ~6 GB VM limit). Full counts: `results/stage2_dataset_summary.json`.

## Cleaning decisions

1. **Labelled MP speeches only.** Faction is recorded only for
   `position_short = "Member of Parliament"`. All Presidium, Minister,
   Secretary-of-State, Chancellor and Guest speeches carry `faction_id = −1`
   and are excluded — they have no party label to learn from.
2. **Minimum length 20 words.** Drops short procedural interjections
   ("Zur Geschäftsordnung…", one-line replies). Text is otherwise kept raw:
   no lowercasing (German BERT is cased), no stopword removal, no stemming —
   the baselines and the transformer both get the same raw text.
3. **Classes = factions with ≥ 3,000 remaining speeches.** 7 classes survive.
   Small factions (Fraktionslos 1,824; KPD 1,605; DP 1,512; …) are excluded —
   too few examples to learn or evaluate reliably.
4. **PDS and DIE LINKE. kept as separate classes.** PDS is the predecessor
   of DIE LINKE., but the corpus labels them distinctly by era; merging them
   would mix two eras' labels. Kept separate, documented here.
5. **Split: stratified-by-construction 80 / 10 / 10** (train / validation /
   test) via a deterministic SHA-1 hash of each speech id (seed 42), so the
   split is exactly reproducible and needs no in-memory shuffle. Verified:
   zero id overlap between splits.

## Funnel (from 919,523 speeches)

| Step | Speeches |
|---|---|
| Total scanned | 919,523 |
| MP speeches with a faction label | 379,874 |
| …of those, ≥ 20 words | 337,448 |
| …of those, in a ≥ 3,000-speech faction | **330,379** |

Dropped: 539,649 unlabelled/non-MP · 42,426 under 20 words · 7,069 in small factions.

## Final classes (after ≥ 20-word filter)

| Faction | Speeches | Share |
|---|---|---|
| CDU/CSU | 114,622 | 34.7% |
| SPD | 106,519 | 32.2% |
| FDP | 46,656 | 14.1% |
| Grüne | 35,085 | 10.6% |
| DIE LINKE. | 16,236 | 4.9% |
| PDS | 6,493 | 2.0% |
| AfD | 4,768 | 1.4% |

## Splits (saved under `data/processed/`, git-ignored)

| Split | Rows | Mean words | Median words | Date range |
|---|---|---|---|---|
| train | 264,428 | 452.3 | 204 | 1949-09-15 → 2022-05-20 |
| validation | 32,910 | 454.4 | 211 | 1949-09-21 → 2022-05-20 |
| test | 33,041 | 446.8 | 199 | 1949-09-21 → 2022-05-20 |

Columns: `id, politician_id, faction_id, faction, date, electoral_term,
session, n_words, text`. Class proportions are preserved in each split
(e.g. train: CDU/CSU 91,693 · SPD 85,185 · FDP 37,426 · Grüne 28,015 ·
DIE LINKE. 13,088 · PDS 5,189 · AfD 3,832).

## Known limitations (for later stages)

- The split is random, not era-aware: train and test both span 1949–2022, so
  a model can lean on era-specific vocabulary. Stage 5 will add an era-based
  error analysis; a time-based split is a possible follow-up comparison.
- Class imbalance is real (CDU/CSU + SPD = 67% of data); Stage 3 will report
  macro-F1 alongside accuracy so small classes (AfD, PDS) are not hidden.
- The same politician can appear in train and test — speaker identity is a
  possible leakage channel, noted for the paper's limitations section.
