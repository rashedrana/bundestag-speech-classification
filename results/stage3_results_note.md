# Stage 3 results note — TF-IDF baselines

**Test set:** 33,041 speeches, 7 factions (same split as stage 2, seed 42).
**Training:** full train split, 264,428 speeches, streamed in 10,000-row
chunks (never more than one chunk in memory). TF-IDF = word 1–2 grams,
2^18 hashed features, smooth IDF, sublinear TF, l2 normalisation.
Both models are SGD-trained with explicit balanced class weights
(n / (7 · count)) and averaged weights; `class_weight='balanced'` is not
accepted by `partial_fit`, so the weights were computed from the exact
train distribution (CDU/CSU 0.41 … AfD 9.86).

## Headline (test)

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|
| Logistic Regression (SGD log-loss, constant lr 0.01, 5 epochs) | 0.467 | 0.384 | 0.442 |
| Linear SVM (SGD hinge, 3 epochs) | **0.486** | **0.434** | **0.509** |

Reference points: majority-class baseline (always CDU/CSU) = 0.347 accuracy;
chance (1/7) ≈ 0.143. Both models beat both by a clear margin, and the
linear SVM is the better baseline on every metric.

## Per-class F1 (test)

| Faction | LogReg | SVM | Test n |
|---|---|---|---|
| CDU/CSU | 0.538 | 0.534 | 11,451 |
| SPD | 0.493 | 0.565 | 10,793 |
| FDP | 0.319 | 0.449 | 4,650 |
| Grüne | 0.173 | 0.394 | 3,517 |
| DIE LINKE. | 0.434 | 0.514 | 1,516 |
| PDS | 0.239 | 0.431 | 641 |
| AfD | 0.489 | 0.149 | 473 |

## What the confusion matrices show

- The dominant error is **CDU/CSU ↔ SPD**: the two big governing parties
  sound most alike (e.g. SVM puts 2,677 true CDU/CSU speeches as SPD and
  1,446 true SPD speeches as CDU/CSU). FDP is also pulled toward both.
- **Grüne is the hardest class** for both models (LR recall 10%, SVM 29%):
  much of its language overlaps with SPD.
- The SVM **over-predicts AfD** (recall 82%, precision 8%): AfD speeches
  are distinctive enough to catch, but the model also files many
  CDU/CSU/SPD speeches there. LR is more balanced on AfD (recall 47%,
  precision 51%).
- PDS (the GDR-era predecessor of DIE LINKE., only 641 test speeches) is
  confused mostly with DIE LINKE. and SPD, as expected from the party history.

## Honest note: the first logistic-regression run failed

The first LR run (default `'optimal'` learning-rate schedule, 3 epochs)
collapsed onto 3 of 7 classes — recall 0.2% Grüne, 0.4% DIE LINKE., 2.0%
PDS, 0% AfD; test macro-F1 0.206. The SVM trained with the identical
pipeline was fine, so this was an optimiser instability, not a data
problem. One bounded retry (constant lr 0.01, 5 epochs, selected on the
**validation** split: macro-F1 0.385) fixed it; those are the LR numbers
reported above. The collapsed run is kept in
`results/stage3_baseline_results.json` under
`logistic_regression_first_attempt` — it is not hidden, just superseded.

## Files

- `results/stage3_baseline_results.json` — full metrics, per-class scores,
  both confusion matrices, model configs
- `results/stage3_logreg_retry.json` — the LR retry (validation + test)
- `figures/confusion_matrix_logreg.png`, `figures/confusion_matrix_svm.png`
- `src/train_baselines.py`, `src/retry_logreg.py`

Runtime: first run 749 s, LR retry 1,050 s, on CPU with ~6 GB RAM.
Next: stage 4 — fine-tune `bert-base-german-cased` on a stratified subset
and compare against the SVM baseline above.
