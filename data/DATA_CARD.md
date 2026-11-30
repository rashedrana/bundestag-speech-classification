# Data Card — Open Discourse Corpus (as acquired, Stage 1)

## Source

- **Dataset:** Open Discourse — "The first fully Comprehensive and Annotated Corpus of the Parliamentary Protocols of the German Bundestag"
- **Used source:** Harvard Dataverse, dataset **version 4** (released 2023-06-04), downloaded 2026-11-28 via the Dataverse API
- **DOI:** [10.7910/DVN/FIKIBO](https://doi.org/10.7910/DVN/FIKIBO) · Project site: https://www.opendiscourse.de/
- **Licence (as stated on the Dataverse record itself): CC0 1.0** (public domain dedication)
- **Files downloaded** (feather format, into `data/raw/`): `speeches.feather` (855.5 MB), `politicians.feather`, `factions.feather`, `electoral_terms.feather`
- Derived extract: `data/processed/speeches_core.parquet` (570.8 MB, zstd) — columns: `id, politician_id, faction_id, date, electoral_term, session, position_short, text`

All counts below were computed locally from the downloaded files (`src/verify_data.py`, results in `results/stage1_verification.json`).

## Verified counts

| Table | Rows |
|---|---|
| speeches | **919,523** |
| politicians | **4,386** (4,087 of them appear as speakers) |
| factions | **28** (27 named + 1 "not found" placeholder) |
| electoral_terms | **20** |

- **Date range of speeches: 1949-09-12 → 2022-05-20**
- **Total speech text: 212,438,196 words**
- Distinct sittings: 4,371 (session numbers restart each electoral term)

### Speeches per electoral term

| Term | Speeches | Term | Speeches |
|---|---|---|---|
| 1 | 28,906 | 11 | 57,643 |
| 2 | 26,081 | 12 | 58,035 |
| 3 | 22,823 | 13 | 57,469 |
| 4 | 41,213 | 14 | 53,516 |
| 5 | 54,107 | 15 | 36,906 |
| 6 | 35,575 | 16 | 52,018 |
| 7 | 57,332 | 17 | 64,556 |
| 8 | 52,302 | 18 | 52,660 |
| 9 | 30,675 | 19 | 64,025 |
| 10 | 64,869 | 20 | 8,812 (partial) |

## Faction distribution (speeches table, joined to faction names)

| Faction | Full name | Speeches |
|---|---|---|
| *(not found, id −1)* | — no faction recorded — | 539,649 |
| CDU/CSU | Christlich Demokratische Union / Christlich-Soziale Union | 129,767 |
| SPD | Sozialdemokratische Partei Deutschlands | 120,770 |
| FDP | Freie Demokratische Partei | 52,971 |
| Grüne | Bündnis 90/Die Grünen | 38,987 |
| DIE LINKE. | DIE LINKE. | 17,365 |
| PDS | Partei des Demokratischen Sozialismus | 7,058 |
| AfD | Alternative für Deutschland | 5,288 |
| Fraktionslos | (independent, no faction) | 1,982 |
| KPD | Kommunistische Partei Deutschlands | 1,782 |
| DP | Deutsche Partei | 1,639 |
| GB/BHE | Gesamtdeutscher Block / Bund der Heimatvertriebenen und Entrechteten | 655 |
| Z | Deutsche Zentrumspartei | 420 |
| BP | Bayernpartei | 400 |
| FU | Föderalistische Union | 295 |
| WAV | Wirtschaftliche Aufbau-Vereinigung | 273 |
| FVP | Freie Volkspartei | 74 |
| DRP | Deutsche Reformpartei | 54 |
| NR | Nationale Rechte | 32 |
| DA | Demokratische Arbeitsgemeinschaft | 32 |
| SSW | Südschleswigscher Wählerverband | 18 |
| Gast | (guest) | 12 |

Six factions listed in the factions table have **zero** speeches: BHE, DP/DBP, DP/FVP, DPB, DRP/NR, KO (Kraft/Oberländer-Gruppe).

## Text statistics (all 919,523 speeches)

- Mean length: **231.0 words** · Median: **42 words** · Min: 0 · Max: 21,137
- **38.1% of speeches are shorter than 20 words** (mostly procedural chair utterances)
- Empty text: 172 speeches (0.019%)

## Missing values

- Speeches table: **no missing values** in any key column (`id, politician_id, faction_id, date, electoral_term, session, position_short, speech_content`)
- Politicians table: `death_date` missing for 2,448 (living persons), `academic_title` 3,295, `aristocracy` 4,347, `birth_date`/`gender` 20 each, `profession` 26

## Known issues (important for modelling)

1. **`faction_id = −1` ("not found") covers 539,649 speeches (58.7%) — by design, not an error.** Faction is recorded *only* for speeches with `position_short = "Member of Parliament"` (380,024 speeches, of which only 150 lack a faction). All Presidium (390,321), Minister (46,497), Secretary of State (84,443), Chancellor (2,643) and Guest (15,562) speeches carry −1. **The supervised faction-classification set is therefore the 379,874 labelled MP speeches**, not the full corpus.
2. **Coverage differs from the older documentation.** The project docs (v1.1.0) describe 907,644 speeches for 1949–2021 across 19 terms; this Dataverse release (v4) contains 919,523 speeches and extends into the 20th term (to 2022-05-20, 8,812 speeches, partial term).
3. **Faction names/parties change across eras.** PDS is the predecessor of DIE LINKE.; several factions exist only in early terms (KPD, DP, GB/BHE, Z, BP, WAV — 1950s); AfD appears only from term 19 (2017); the Greens from term 10 (1983). CDU/CSU is a single joint faction. Class sets are therefore era-dependent — a per-era or era-aware split will be needed in Stage 2.
4. **Short procedural texts dominate by count.** The Presidium's chair utterances ("I call the next speaker…") are very short; median speech length is 42 words. Length filtering / separating procedural from substantive speeches is a Stage-2 cleaning decision.
5. Session numbers restart at 1 in every electoral term — a sitting is identified by (electoral_term, session), not by session alone.
