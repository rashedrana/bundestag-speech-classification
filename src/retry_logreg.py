"""Stage 3 follow-up: one bounded retry of the logistic-regression baseline.

The first LR run (SGD log_loss, learning_rate='optimal', alpha=1e-4,
average=True, 3 epochs) collapsed onto 3 of 7 classes: recall 0.2% Grüne,
0.4% DIE LINKE., 2% PDS, 0% AfD (test macro-F1 0.206). The SVM trained
identically was fine (macro-F1 0.434), so the LR failure is a training
instability, not a data problem. This retry changes ONE thing: a constant,
small learning rate (eta0=0.01) with 5 epochs, same TF-IDF, same balanced
weights, same full training split.

Selection rule (no tuning on test): evaluate on the VALIDATION split first.
Adopt the retry only if validation macro-F1 >= 0.35; otherwise keep the
original LR numbers and record the failed retry honestly.
"""
import json
import time

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.preprocessing import normalize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TRAIN = "data/processed/train.parquet"
VAL = "data/processed/validation.parquet"
TEST = "data/processed/test.parquet"
BATCH = 10_000
N_FEATURES = 2 ** 18
EPOCHS = 5
SEED = 42
ADOPT_THRESHOLD = 0.35

CLASSES = ["CDU/CSU", "SPD", "FDP", "Grüne", "DIE LINKE.", "PDS", "AfD"]
class_to_idx = {c: i for i, c in enumerate(CLASSES)}

hv = HashingVectorizer(ngram_range=(1, 2), n_features=N_FEATURES,
                       alternate_sign=False, norm=None)


def iter_texts_labels(path):
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=BATCH, columns=["text", "faction"]):
        texts = batch.column("text").to_pylist()
        labels = np.array([class_to_idx[f] for f in
                           batch.column("faction").to_pylist()], dtype=np.int64)
        yield texts, labels


def tfidf_transform(texts, idf):
    X = hv.transform(texts)
    X.data = 1.0 + np.log(X.data)
    X = X.multiply(idf)
    return normalize(X, norm="l2", copy=False)


def evaluate(model, path, idf):
    y_true, y_pred = [], []
    for texts, labels in iter_texts_labels(path):
        y_true.append(labels)
        y_pred.append(model.predict(tfidf_transform(texts, idf)))
    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(CLASSES)))
    report = classification_report(y_true, y_pred,
                                   labels=np.arange(len(CLASSES)),
                                   target_names=CLASSES, output_dict=True,
                                   zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "per_class": {
            c: {"precision": float(report[c]["precision"]),
                "recall": float(report[c]["recall"]),
                "f1": float(report[c]["f1-score"]),
                "support": int(report[c]["support"])}
            for c in CLASSES
        },
        "confusion_matrix": cm.tolist(),
    }


t_start = time.time()

# Pass 1: idf over full train split (also saves it for reuse)
df = np.zeros(N_FEATURES, dtype=np.int64)
train_counts = np.zeros(len(CLASSES), dtype=np.int64)
n_train = 0
for texts, labels in iter_texts_labels(TRAIN):
    X = hv.transform(texts)
    df += np.asarray((X > 0).sum(axis=0)).ravel()
    train_counts += np.bincount(labels, minlength=len(CLASSES))
    n_train += len(texts)
idf = np.log((1 + n_train) / (1 + df)) + 1
np.save("data/processed/stage3_idf.npy", idf)
print(f"idf done: {n_train} docs in {time.time() - t_start:.0f}s", flush=True)
class_weight = {i: float(n_train) / (len(CLASSES) * int(c))
                for i, c in enumerate(train_counts)}
del df

model = SGDClassifier(loss="log_loss", alpha=1e-4, class_weight=class_weight,
                      learning_rate="constant", eta0=0.01,
                      average=True, random_state=SEED)
y_idx = np.arange(len(CLASSES))
for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    seen = 0
    for texts, labels in iter_texts_labels(TRAIN):
        model.partial_fit(tfidf_transform(texts, idf), labels, classes=y_idx)
        seen += len(texts)
    print(f"Epoch {epoch}/{EPOCHS} done: {seen} docs in "
          f"{time.time() - t0:.0f}s", flush=True)

val = evaluate(model, VAL, idf)
print(f"VALIDATION: accuracy={val['accuracy']:.4f} "
      f"macro-F1={val['macro_f1']:.4f}", flush=True)
print("Validation per-class F1:",
      {c: round(v["f1"], 3) for c, v in val["per_class"].items()}, flush=True)

out = {
    "stage": 3,
    "retry": "logistic_regression constant-lr eta0=0.01, alpha=1e-4, "
             "average=True, 5 epochs, same TF-IDF + balanced weights",
    "adopt_threshold_validation_macro_f1": ADOPT_THRESHOLD,
    "validation": val,
    "test": None,
    "adopted": False,
    "total_seconds": round(time.time() - t_start, 1),
}
if val["macro_f1"] >= ADOPT_THRESHOLD:
    test = evaluate(model, TEST, idf)
    out["test"] = test
    out["adopted"] = True
    print(f"TEST: accuracy={test['accuracy']:.4f} "
          f"macro-F1={test['macro_f1']:.4f} — ADOPTED", flush=True)
    cm = np.array(test["confusion_matrix"])
    cm_pct = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=30, ha="right")
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted faction")
    ax.set_ylabel("True faction")
    ax.set_title("Confusion matrix — Logistic Regression (test, row %)")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm_pct[i, j]:.0f}%", ha="center", va="center",
                    color="white" if cm_pct[i, j] > 50 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, label="% of true class")
    fig.tight_layout()
    fig.savefig("figures/confusion_matrix_logreg.png", dpi=150)
    plt.close(fig)
else:
    print("Validation macro-F1 below threshold — retry NOT adopted; "
          "original LR numbers stand.", flush=True)

with open("results/stage3_logreg_retry.json", "w") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print(f"TOTAL {time.time() - t_start:.0f}s")
