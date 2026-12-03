"""Stage 4: fine-tune bert-base-german-cased (dbmdz) on a CPU-sized
stratified subset, evaluated on the SAME test split as the stage-3
TF-IDF baselines.

Memory-safe design (VM ~6 GB RAM, 4 CPUs, no GPU):
  * Train/validation subsets are drawn by streaming the parquet splits
    in chunks with per-class reservoir sampling (seed 42) — the full
    splits are never loaded into memory.
  * Train: 1,000 speeches per class (7,000 total), balanced.
    Validation: 200 per class (1,400 total).
  * Test: the FULL stage-2 test split (33,041 speeches), streamed in
    chunks for evaluation only; only predictions are accumulated.
  * Texts truncated to 256 tokens (median speech ~204 words).
  * Plain PyTorch training loop (no Trainer/accelerate): AdamW,
    lr 2e-5, linear warmup 10% + linear decay, 2 epochs, batch 8,
    grad clip 1.0, weight decay 0.01.
  * Checkpointing: the full training state (model, optimizer,
    scheduler, step, RNG) is saved every 50 steps to
    models/bert-stage4-checkpoint/; on start the script resumes from
    the last checkpoint if one exists, so an interrupted run continues
    instead of starting over (user decision, 2026-11-30: run it over
    several days). On resume the batch order is re-seeded — a
    documented deviation from an uninterrupted run.

Outputs:
  results/stage4_bert_results.json   (config, metrics, per-class F1, CMs)
  results/stage4_results_note.md    (short results note + comparison table)
  figures/confusion_matrix_bert.png
  models/bert-stage4/               (fine-tuned weights, git-ignored)
"""
import json
import math
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
torch.set_num_threads(4)

MODEL_ID = "dbmdz/bert-base-german-cased"
LABELS = ["CDU/CSU", "SPD", "FDP", "Grüne", "DIE LINKE.", "PDS", "AfD"]
LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}
SEED = 42
MAX_LEN = 256
TRAIN_PER_CLASS = 1000
VAL_PER_CLASS = 200
EPOCHS = 2
TRAIN_BATCH = 8
EVAL_BATCH = 32
LR = 2e-5
WARMUP_RATIO = 0.10
CHUNK = 20_000
CKPT_DIR = "models/bert-stage4-checkpoint"
CKPT_FILE = os.path.join(CKPT_DIR, "checkpoint.pt")
SAVE_EVERY = 50  # steps between checkpoints
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:8.1f}s] {msg}", flush=True)


def reservoir_sample(parquet_path, per_class, seed):
    """Stream a parquet split, reservoir-sample `per_class` rows per faction."""
    rng = random.Random(seed)
    reservoirs = {lab: [] for lab in LABELS}
    seen = {lab: 0 for lab in LABELS}
    pf = pq.ParquetFile(parquet_path)
    n_rows = 0
    for batch in pf.iter_batches(batch_size=CHUNK, columns=["faction", "text"]):
        d = batch.to_pandas()
        n_rows += len(d)
        for faction, text in zip(d["faction"], d["text"]):
            if faction not in LABEL2ID or not isinstance(text, str) or not text.strip():
                continue
            seen[faction] += 1
            res = reservoirs[faction]
            if len(res) < per_class:
                res.append(text)
            else:
                j = rng.randint(0, seen[faction] - 1)
                if j < per_class:
                    res[j] = text
    texts, labels = [], []
    for lab in LABELS:
        texts.extend(reservoirs[lab])
        labels.extend([LABEL2ID[lab]] * len(reservoirs[lab]))
    order = list(range(len(texts)))
    random.Random(seed + 1).shuffle(order)
    texts = [texts[i] for i in order]
    labels = [labels[i] for i in order]
    log(f"sampled {parquet_path}: {len(texts)} rows "
        f"({ {lab: len(reservoirs[lab]) for lab in LABELS} }) from {n_rows} scanned")
    return texts, np.array(labels, dtype=np.int64)


def tokenize(texts, tokenizer, batch_size=500):
    ids, masks = [], []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i:i + batch_size], truncation=True,
                        max_length=MAX_LEN, padding="max_length",
                        return_tensors="np")
        ids.append(enc["input_ids"])
        masks.append(enc["attention_mask"])
    return (np.concatenate(ids).astype(np.int64),
            np.concatenate(masks).astype(np.int64))


@torch.no_grad()
def predict(model, loader, device="cpu"):
    model.eval()
    preds, gold = [], []
    for input_ids, attention_mask, labels in loader:
        out = model(input_ids=input_ids, attention_mask=attention_mask)
        preds.append(out.logits.argmax(dim=-1).cpu().numpy())
        gold.append(labels.numpy())
    return np.concatenate(preds), np.concatenate(gold)


def metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS))))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "per_class_f1": {
            lab: float(v) for lab, v in zip(
                LABELS, f1_score(y_true, y_pred, average=None, labels=list(range(len(LABELS)))))
        },
        "confusion_matrix": cm.tolist(),
    }


def plot_cm(cm, path, title):
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(LABELS))); ax.set_yticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS, rotation=30, ha="right")
    ax.set_yticklabels(LABELS)
    ax.set_xlabel("Predicted faction"); ax.set_ylabel("True faction")
    ax.set_title(title)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    fontsize=8, color="white" if cm_norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, label="share of true class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_checkpoint(model, optimizer, scheduler, step, epoch,
                    step_in_epoch, loss_log):
    """Persist the full training state so a later process can resume."""
    os.makedirs(CKPT_DIR, exist_ok=True)
    tmp = CKPT_FILE + ".tmp"
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "step": step, "epoch": epoch, "step_in_epoch": step_in_epoch,
        "loss_log": loss_log,
        "torch_rng": torch.get_rng_state(),
        "random_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
    }, tmp)
    os.replace(tmp, CKPT_FILE)
    log(f"checkpoint saved at step {step} (epoch {epoch + 1}, "
        f"batch {step_in_epoch})")


def main():
    log("loading tokenizer + model")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, num_labels=len(LABELS))
    model.config.id2label = {i: lab for i, lab in enumerate(LABELS)}
    model.config.label2id = LABEL2ID

    train_texts, train_labels = reservoir_sample(
        "data/processed/train.parquet", TRAIN_PER_CLASS, SEED)
    val_texts, val_labels = reservoir_sample(
        "data/processed/validation.parquet", VAL_PER_CLASS, SEED)

    log("tokenizing train/val")
    tr_ids, tr_mask = tokenize(train_texts, tokenizer)
    va_ids, va_mask = tokenize(val_texts, tokenizer)
    train_ds = TensorDataset(torch.from_numpy(tr_ids), torch.from_numpy(tr_mask),
                             torch.from_numpy(train_labels))
    val_ds = TensorDataset(torch.from_numpy(va_ids), torch.from_numpy(va_mask),
                           torch.from_numpy(val_labels))
    del train_texts, val_texts, tr_ids, tr_mask, va_ids, va_mask

    train_loader = DataLoader(train_ds, batch_size=TRAIN_BATCH, shuffle=True,
                              generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(val_ds, batch_size=EVAL_BATCH)
    steps_per_epoch = math.ceil(len(train_ds) / TRAIN_BATCH)
    total_steps = steps_per_epoch * EPOCHS
    warmup_steps = int(WARMUP_RATIO * total_steps)
    log(f"train {len(train_ds)} | val {len(val_ds)} | "
        f"{steps_per_epoch} steps/epoch x {EPOCHS} = {total_steps} steps, "
        f"warmup {warmup_steps}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    loss_log = []
    step = 0
    start_epoch, resume_step_in_epoch = 0, 0
    if os.path.exists(CKPT_FILE):
        ck = torch.load(CKPT_FILE, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state"])
        optimizer.load_state_dict(ck["optimizer_state"])
        scheduler.load_state_dict(ck["scheduler_state"])
        step = ck["step"]; start_epoch = ck["epoch"]
        resume_step_in_epoch = ck["step_in_epoch"]
        loss_log = ck["loss_log"]
        torch.set_rng_state(ck["torch_rng"])
        random.setstate(ck["random_rng"])
        np.random.set_state(ck["numpy_rng"])
        log(f"resumed from checkpoint: step {step}/{total_steps}, "
            f"epoch {start_epoch + 1}, skipping {resume_step_in_epoch} "
            f"batches")
    for epoch in range(start_epoch, EPOCHS):
        model.train()
        running, nb = 0.0, 0
        for batch_idx, (input_ids, attention_mask, labels) in enumerate(train_loader):
            if epoch == start_epoch and batch_idx < resume_step_in_epoch:
                continue
            out = model(input_ids=input_ids, attention_mask=attention_mask,
                        labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad()
            running += out.loss.item(); nb += 1; step += 1
            if step % 100 == 0:
                log(f"epoch {epoch + 1} step {step}/{total_steps} "
                    f"loss {running / nb:.4f} lr {scheduler.get_last_lr()[0]:.2e}")
                loss_log.append({"step": step, "loss": running / nb})
                running, nb = 0.0, 0
            if step % SAVE_EVERY == 0:
                save_checkpoint(model, optimizer, scheduler, step, epoch,
                                batch_idx + 1, loss_log)
        vp, vg = predict(model, val_loader)
        vm = metrics(vg, vp)
        log(f"epoch {epoch + 1} done: val acc {vm['accuracy']:.4f} "
            f"macro-F1 {vm['macro_f1']:.4f}")
        loss_log.append({"epoch": epoch + 1, "val_accuracy": vm["accuracy"],
                         "val_macro_f1": vm["macro_f1"]})
        save_checkpoint(model, optimizer, scheduler, step, epoch + 1, 0,
                        loss_log)

    # ---- final evaluation on the FULL test split, streamed ----
    # Resumable (2026-12-02, after three eval runs died with VM restarts):
    # predictions are saved after every parquet batch to
    # results/stage4_test_partial.npz; a relaunch skips the speeches
    # already evaluated (stream order and filtering are deterministic,
    # and predict() is deterministic in eval mode) and continues.
    # 2026-12-03: batch was 2000 speeches, so the first save was ~15-20
    # min into the eval and five runs died before any save (0 speeches
    # ever saved, no partial file). Batch is now 200, so a restart
    # loses at most ~1-2 min of eval work.
    PARTIAL = "results/stage4_test_partial.npz"
    log("evaluating on full test split (33,041 speeches), streamed")
    test_preds, test_gold = [], []
    n_test = 0
    if os.path.exists(PARTIAL):
        try:
            saved = np.load(PARTIAL)
            test_preds.append(saved["pred"]); test_gold.append(saved["gold"])
            n_test = int(len(saved["gold"]))
            log(f"resuming test eval: {n_test} speeches already evaluated")
        except Exception as e:
            log(f"partial eval file unreadable ({e}); starting eval from zero")
            test_preds, test_gold, n_test = [], [], 0
    to_skip = n_test
    pf = pq.ParquetFile("data/processed/test.parquet")
    for batch in pf.iter_batches(batch_size=200, columns=["faction", "text"]):
        d = batch.to_pandas()
        keep = [(t, LABEL2ID[f]) for f, t in zip(d["faction"], d["text"])
                if f in LABEL2ID and isinstance(t, str) and t.strip()]
        if to_skip:
            if to_skip >= len(keep):
                to_skip -= len(keep)
                continue
            keep = keep[to_skip:]
            to_skip = 0
        if not keep:
            continue
        texts = [t for t, _ in keep]
        labels = np.array([l for _, l in keep], dtype=np.int64)
        ids, masks = tokenize(texts, tokenizer)
        ds = TensorDataset(torch.from_numpy(ids), torch.from_numpy(masks),
                           torch.from_numpy(labels))
        loader = DataLoader(ds, batch_size=EVAL_BATCH)
        p, _ = predict(model, loader)
        test_preds.append(p); test_gold.append(labels)
        n_test += len(labels)
        with open(PARTIAL + ".tmp", "wb") as fh:
            np.savez(fh, pred=np.concatenate(test_preds),
                     gold=np.concatenate(test_gold))
        os.replace(PARTIAL + ".tmp", PARTIAL)
        log(f"test eval progress: {n_test} speeches (saved)")
    y_pred = np.concatenate(test_preds)
    y_true = np.concatenate(test_gold)
    log(f"test eval done: {len(y_true)} speeches")
    test_m = metrics(y_true, y_pred)
    log(f"TEST acc {test_m['accuracy']:.4f} macro-F1 {test_m['macro_f1']:.4f}")

    # ---- comparison with stage-3 baselines ----
    with open("results/stage3_baseline_results.json") as fh:
        s3 = json.load(fh)
    comparison = []
    for name, key in [("TF-IDF + LogReg", "logistic_regression"),
                      ("TF-IDF + Linear SVM", "linear_svm")]:
        m = s3["results"][key]
        comparison.append({"model": name, "accuracy": m["accuracy"],
                           "macro_f1": m["macro_f1"]})
    comparison.append({"model": "German BERT (fine-tuned, this stage)",
                       "accuracy": test_m["accuracy"],
                       "macro_f1": test_m["macro_f1"]})

    results = {
        "stage": 4,
        "model": MODEL_ID,
        "seed": SEED,
        "max_len_tokens": MAX_LEN,
        "epochs": EPOCHS,
        "train_batch_size": TRAIN_BATCH,
        "eval_batch_size": EVAL_BATCH,
        "learning_rate": LR,
        "warmup_ratio": WARMUP_RATIO,
        "checkpointing": ("save/resume every 50 steps "
                          "(models/bert-stage4-checkpoint/); training ran "
                          "across several sessions, batch order re-seeded "
                          "on each resume"),
        "subset": {
            "train": {"per_class": TRAIN_PER_CLASS, "total": int(len(train_ds)),
                      "note": "stratified reservoir sample of the stage-2 train split, seed 42"},
            "validation": {"per_class": VAL_PER_CLASS, "total": int(len(val_ds))},
            "test": {"total": int(len(y_true)),
                     "note": "FULL stage-2 test split, same as stage 3"},
        },
        "train_loss_log": loss_log,
        "test": test_m,
        "comparison_vs_stage3": comparison,
        "runtime_seconds": round(time.time() - T0, 1),
    }
    with open("results/stage4_bert_results.json", "w") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    if os.path.exists(PARTIAL):
        os.remove(PARTIAL)
        log("partial eval file removed (test eval complete)")
    plot_cm(np.array(test_m["confusion_matrix"]),
            "figures/confusion_matrix_bert.png",
            "German BERT — confusion matrix (test, row-normalised counts)")

    os.makedirs("models/bert-stage4", exist_ok=True)
    model.save_pretrained("models/bert-stage4")
    tokenizer.save_pretrained("models/bert-stage4")
    log("saved fine-tuned model to models/bert-stage4")
    if os.path.exists(CKPT_FILE):
        os.remove(CKPT_FILE)
        log("checkpoint removed (training complete)")
    log(f"stage 4 DONE in {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
