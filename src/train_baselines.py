"""Stage 3: classical baselines — TF-IDF + Logistic Regression / Linear SVM.

Memory-safe streaming design (VM ~6 GB RAM, 264,428 training speeches,
mean ~452 words each — the full corpus must never sit in memory):

  * TF-IDF via HashingVectorizer (word 1-2 grams, 2**18 hashed features,
    alternate_sign=False, raw counts) + a manually accumulated document
    frequency, giving the exact sklearn smooth-IDF: idf = log((1+N)/(1+df))+1,
    sublinear tf (1 + log tf), l2 row normalisation. This is the same
    transform TfidfTransformer(sublinear_tf=True) applies, but fitted in
    chunks because TfidfTransformer has no partial_fit.
  * Logistic Regression = SGDClassifier(loss="log_loss"), Linear SVM =
    SGDClassifier(loss="hinge"), both class_weight="balanced" (classes run
    114,622 -> 4,768 speeches) and averaged SGD (average=True), trained for
    3 epochs over the FULL training split, in 10,000-row chunks.
  * Evaluation streams the test split (33,041 speeches) in chunks and
    accumulates predictions only.

Outputs:
  results/stage3_baseline_results.json   (metrics, per-class scores, CMs)
  results/stage3_results_note.md        (short results note)
  figures/confusion_matrix_logreg.png
  figures/confusion_matrix_svm.png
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
TEST = "data/processed/test.parquet"
BATCH = 10_000
N_FEATURES = 2 ** 18
EPOCHS = 3
SEED = 42

CLASSES = ["CDU/CSU", "SPD", "FDP", "Grüne", "DIE LINKE.", "PDS", "AfD"]
class_to_idx = {c: i for i, c in enumerate(CLASSES)}

hv = HashingVectorizer(ngram_range=(1, 2), n_features=N_FEATURES,
                       alternate_sign=False, norm=None)


def iter_texts_labels(path):
    """Yield (texts, label indices) in chunks from a split parquet."""
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=BATCH, columns=["text", "faction"]):
        texts = batch.column("text").to_pylist()
        labels = np.array([class_to_idx[f] for f in
                           batch.column("faction").to_pylist()], dtype=np.int64)
        yield texts, labels


def tfidf_transform(texts, idf):
    X = hv.transform(texts)
    X.data = 1.0 + np.log(X.data)          # sublinear tf
    X = X.multiply(idf)                    # idf weighting
    return normalize(X, norm="l2", copy=False)


def plot_cm(cm, title, path):
    cm_pct = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=30, ha="right")
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted faction")
    ax.set_ylabel("True faction")
    ax.set_title(title)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm_pct[i, j]:.0f}%",
                    ha="center", va="center",
                    color="white" if cm_pct[i, j] > 50 else "black",
                    fontsize=9)
    fig.colorbar(im, ax=ax, label="% of true class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


t_start = time.time()

# ---------------- Pass 1: document frequencies over full train split --------
df = np.zeros(N_FEATURES, dtype=np.int64)
train_counts = np.zeros(len(CLASSES), dtype=np.int64)
n_train = 0
t0 = time.time()
for texts, labels in iter_texts_labels(TRAIN):
    X = hv.transform(texts)
    df += np.asarray((X > 0).sum(axis=0)).ravel()
    train_counts += np.bincount(labels, minlength=len(CLASSES))
    n_train += len(texts)
    print(f"df pass: {n_train} docs", flush=True)
idf = np.log((1 + n_train) / (1 + df)) + 1
# 'balanced' is not supported by partial_fit, so compute the same weights
# explicitly: n / (n_classes * count_c), from the exact train distribution.
class_weight = {i: float(n_train) / (len(CLASSES) * int(c))
                for i, c in enumerate(train_counts)}
print(f"Pass 1 (idf) done: {n_train} docs in {time.time() - t0:.0f}s", flush=True)
print("Train class counts:", dict(zip(CLASSES, map(int, train_counts))),
      flush=True)
print("Class weights:", {CLASSES[i]: round(w, 3)
                         for i, w in class_weight.items()}, flush=True)
del df

# ---------------- Passes 2-4: 3 training epochs, both models ---------------
models = {
    "logistic_regression": SGDClassifier(
        loss="log_loss", alpha=1e-4, class_weight=class_weight,
        average=True, random_state=SEED),
    "linear_svm": SGDClassifier(
        loss="hinge", alpha=1e-4, class_weight=class_weight,
        average=True, random_state=SEED),
}
y_idx = np.arange(len(CLASSES))
for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    seen = 0
    for texts, labels in iter_texts_labels(TRAIN):
        X = tfidf_transform(texts, idf)
        for model in models.values():
            model.partial_fit(X, labels, classes=y_idx)
        seen += len(texts)
    print(f"Epoch {epoch}/{EPOCHS} done: {seen} docs in "
          f"{time.time() - t0:.0f}s", flush=True)
train_secs = time.time() - t_start

# ---------------- Pass 5: evaluate on the test split ------------------------
results = {}
t0 = time.time()
for name, model in models.items():
    y_true, y_pred = [], []
    for texts, labels in iter_texts_labels(TEST):
        X = tfidf_transform(texts, idf)
        y_true.append(labels)
        y_pred.append(model.predict(X))
    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=y_idx)
    report = classification_report(y_true, y_pred, labels=y_idx,
                                   target_names=CLASSES, output_dict=True,
                                   zero_division=0)
    results[name] = {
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
    plot_cm(cm, f"Confusion matrix — {name.replace('_', ' ').title()} "
                f"(test, row %)", f"figures/confusion_matrix_{'logreg' if name == 'logistic_regression' else 'svm'}.png")
    print(f"{name}: accuracy={results[name]['accuracy']:.4f} "
          f"macro-F1={results[name]['macro_f1']:.4f}", flush=True)
eval_secs = time.time() - t0

summary = {
    "stage": 3,
    "seed": SEED,
    "classes": CLASSES,
    "splits": {"train_n": n_train, "test_n": 33041},  # test_n = verified stage-2 count
    "train_class_counts": {c: int(n) for c, n in
                           zip(CLASSES, train_counts)},
    "class_weight": "balanced, computed explicitly as n/(7*count) — "
                    "partial_fit does not accept class_weight='balanced'",
    "vectorizer": {
        "method": "HashingVectorizer word 1-2 grams + manual smooth idf "
                  "(sklearn formula) + sublinear tf + l2 normalisation",
        "n_features": N_FEATURES,
        "note": "Streaming TF-IDF: TfidfTransformer has no partial_fit, so "
                "document frequencies were accumulated in chunks over the "
                "full training split (pass 1) and applied manually.",
    },
    "models": {
        "logistic_regression": {
            "estimator": "SGDClassifier(loss='log_loss', alpha=1e-4, "
                         "class_weight=<explicit balanced dict>, average=True)",
            "epochs": EPOCHS,
        },
        "linear_svm": {
            "estimator": "SGDClassifier(loss='hinge', alpha=1e-4, "
                         "class_weight=<explicit balanced dict>, average=True)",
            "epochs": EPOCHS,
        },
    },
    "train_seconds": round(train_secs, 1),
    "eval_seconds": round(eval_secs, 1),
    "total_seconds": round(time.time() - t_start, 1),
    "results": results,
}
with open("results/stage3_baseline_results.json", "w") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print(json.dumps({k: v for k, v in results.items()}, indent=2))
print(f"TOTAL {time.time() - t_start:.0f}s — results written to "
      "results/stage3_baseline_results.json")
