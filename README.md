# German Bundestag Speech Classification — Predicting a Speaker's Party from Speech Text, 1949–2021

Can a machine-learning model tell which political party a speaker belongs to, from the text of a speech alone? This project trains and compares text-classification models — TF-IDF baselines and a fine-tuned German BERT — on the plenary speeches of the German Bundestag, the largest public corpus of German parliamentary speech: over 900,000 speeches from more than 4,000 politicians across seven decades. The models learn each faction's characteristic language, and the project analyses where they succeed, where they confuse parties, and how political language changes across eras.

**Dataset:** [Open Discourse](https://www.opendiscourse.de/) — the comprehensive annotated corpus of the parliamentary protocols of the German Bundestag (Harvard Dataverse, DOI [10.7910/DVN/FIKIBO](https://doi.org/10.7910/DVN/FIKIBO), CC0 1.0). See `data/DATA_CARD.md` for verified counts and known issues.

## Stage plan

1. **Data** — acquire and verify the Open Discourse tables ✅
2. **Cleaning & splits** — filter procedural texts, build the labelled MP-speech set, era-aware train/test splits ✅
3. **TF-IDF baselines** — logistic regression / linear SVM on word & character n-grams ✅
4. **German BERT fine-tune** — `bert-base-german-cased` on a documented stratified subset, compared against the baselines
5. **Topic & era analysis** — topic modelling and per-era/per-party error analysis
6. **Demo** — paste a German political text, get a predicted faction
7. **Publish** — final repo polish, results, and a scientific paper

## Status

**Stage 1: data acquired** — 919,523 speeches, 4,386 politicians, 28 factions verified locally (see `data/DATA_CARD.md`).

**Stage 2: dataset built** — 330,379 labelled MP speeches (≥ 20 words) in 7 factions (CDU/CSU, SPD, FDP, Grüne, DIE LINKE., PDS, AfD), split 80/10/10 into train 264,428 / validation 32,910 / test 33,041 (seed 42, zero id overlap; see `results/stage2_cleaning_log.md`).

**Stage 3: TF-IDF baselines** — streaming TF-IDF (word 1–2 grams, 2^18 hashed features) + logistic regression and linear SVM on the full train split; test accuracy **0.467 (LR) / 0.486 (SVM)**, macro-F1 **0.384 / 0.434** (majority baseline 0.347, chance 0.143). Biggest confusion is CDU/CSU ↔ SPD; Grüne hardest, AfD over-predicted by the SVM. See `results/stage3_results_note.md`.

**Stage 4: German BERT fine-tuned.** `bert-base-german-cased`, 2 epochs on a documented stratified subset, CPU only: validation accuracy **0.488**, macro-F1 **0.463** on 1,400 held-out speeches (epoch 1: 0.437 / 0.389), above the linear SVM baseline (test macro-F1 0.434). Final evaluation on the full 33,041-speech test split is running as a resumable batched job.
