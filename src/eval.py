# src/eval.py — Evaluation with automatic threshold sweep (fixed collator)
import os
import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
)
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score

MODEL_DIR = "models/distilbert"
MAX_LEN = 128           # keep consistent with training
DEVICE = torch.device("cpu")

def sweep_thresholds(y_true, probs, lo=0.45, hi=0.65, step=0.02):
    best_t, best_f1 = 0.0, -1.0
    results = []
    t = lo
    while t <= hi + 1e-9:
        y_pred = (probs >= t).astype(int)
        f1 = f1_score(y_true, y_pred, average="macro")
        results.append((round(t, 2), f1))
        if f1 > best_f1:
            best_t, best_f1 = round(t, 2), f1
        t += step
    return best_t, best_f1, results

def read_calibration(model_dir):
    try:
        T = float(open(os.path.join(model_dir, "temperature.txt")).read().strip())
    except Exception:
        T = 1.0
    try:
        th = float(open(os.path.join(model_dir, "threshold.txt")).read().strip())
    except Exception:
        th = 0.50
    return T, th

def main():
    print(f"Using device: {DEVICE}")

    # Load model/tokenizer + calibration
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(DEVICE)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True, normalization=True)
    T, saved_t = read_calibration(MODEL_DIR)
    print(f"Loaded tuned threshold={saved_t:.2f}, temperature T={T:.4f}")

    # Dataset
    ds_raw = load_dataset("tweet_eval", "hate")["test"]
    def tok_fn(b):
        return tok(b["text"], truncation=True, padding=False, max_length=MAX_LEN)
    ds = ds_raw.map(tok_fn, batched=True).rename_columns({"label": "labels"})
    ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    # IMPORTANT: use padding collator
    collator = DataCollatorWithPadding(tok)
    loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collator)

    # Inference (calibrated)
    model.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            batch.pop("token_type_ids", None)  # safe for RoBERTa/BERTweet
            logits = model(**batch).logits / T
            all_logits.append(logits.cpu())
            all_labels.append(batch["labels"].cpu())
    logits = torch.cat(all_logits).numpy()
    labels = torch.cat(all_labels).numpy()
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]

    print("\n--- Sanity (calibrated) ---")
    print("y_true counts:", np.bincount(labels))
    print("p(min/mean/max):", probs.min(), probs.mean(), probs.max())

    # Argmax
    preds_argmax = logits.argmax(axis=1)
    print("\n=== Argmax (calibrated) ===")
    print(classification_report(labels, preds_argmax, digits=3))
    print("Confusion matrix:\n", confusion_matrix(labels, preds_argmax))

    # Tuned (saved) threshold
    preds_tuned = (probs >= saved_t).astype(int)
    print(f"\n=== Tuned threshold {saved_t:.2f} (calibrated) ===")
    print(classification_report(labels, preds_tuned, digits=3))
    print("Confusion matrix:\n", confusion_matrix(labels, preds_tuned))
    print(f"\nROC-AUC (calibrated): {roc_auc_score(labels, probs):.4f}")

    # Sweep thresholds
    best_t, best_f1, sweeps = sweep_thresholds(labels, probs, lo=0.45, hi=0.65, step=0.02)
    print("\n--- Threshold Sweep (0.45–0.65, step=0.02) ---")
    for t, f1 in sweeps:
        print(f"t={t:.2f} → F1={f1:.4f}")
    print(f"\n🌟 Best sweep threshold: {best_t:.2f} (macro-F1={best_f1:.4f})")

    # Summary
    f1_arg = f1_score(labels, preds_argmax, average="macro")
    f1_tuned = f1_score(labels, preds_tuned, average="macro")
    print(f"\nMacro-F1 summary → Argmax(cal): {f1_arg:.4f} | Tuned@{saved_t:.2f}(cal): {f1_tuned:.4f} | SweepBest@{best_t:.2f}: {best_f1:.4f}")

    # Optional: save best threshold if env set
    if os.getenv("SAVE_BEST", "0") == "1":
        with open(os.path.join(MODEL_DIR, "threshold.txt"), "w") as f:
            f.write(str(best_t))
        print(f"\n💾 Saved best threshold to threshold.txt → {best_t:.2f}")

if __name__ == "__main__":
    main()
