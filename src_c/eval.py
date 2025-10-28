# src_c/eval.py
import os
import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding
from torch.utils.data import DataLoader

MODEL_DIR = "models/bertweet_colab"   # <-- put your Colab-exported model folder here
BACKBONE  = "vinai/bertweet-base"
MAX_LEN   = 128
BATCH     = 64

def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def load_calibration(model_dir):
    T, thr = 1.0, 0.5
    t_path, th_path = os.path.join(model_dir, "temperature.txt"), os.path.join(model_dir, "threshold.txt")
    if os.path.exists(t_path):   T = float(open(t_path).read().strip())
    if os.path.exists(th_path):  thr = float(open(th_path).read().strip())
    return T, thr

@torch.no_grad()
def main():
    device = pick_device()
    print(f"Using device: {device}")

    tok = AutoTokenizer.from_pretrained(BACKBONE, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.to(device).eval()

    T, thr = load_calibration(MODEL_DIR)
    print(f"Loaded tuned threshold={thr}, temperature T={T}")

    ds = load_dataset("tweet_eval", "hate")
    test_ds = ds["test"]

    # tokenize
    def tok_fn(b): return tok(b["text"], truncation=True, max_length=MAX_LEN)
    test_ds = test_ds.map(tok_fn, batched=True)

    # 🔧 Normalize label column name BEFORE DataLoader:
    if "labels" not in test_ds.column_names and "label" in test_ds.column_names:
        test_ds = test_ds.rename_columns({"label": "labels"})

    # format for torch
    test_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    collator = DataCollatorWithPadding(tok)
    loader = DataLoader(test_ds, batch_size=BATCH, shuffle=False, collate_fn=collator)

    logits_all, labels_all = [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].cpu().numpy()  # always 'labels' now
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        logits_all.append(logits.cpu().numpy())
        labels_all.append(labels)

    logits = np.concatenate(logits_all, axis=0)
    y_true = np.concatenate(labels_all, axis=0)

    probs = torch.softmax(torch.tensor(logits) / T, dim=-1).numpy()[:, 1]

    print("\n--- Sanity (calibrated) ---")
    print(f"y_true counts: {np.bincount(y_true)}")
    print(f"p(min/mean/max): {probs.min():.6f} {probs.mean():.6f} {probs.max():.6f}")

    # Argmax
    y_pred_argmax = logits.argmax(axis=1)
    print("\n=== Argmax (calibrated) ===")
    print(classification_report(y_true, y_pred_argmax, digits=3))
    print("Confusion matrix:\n", confusion_matrix(y_true, y_pred_argmax))

    # Tuned threshold
    y_pred_thr = (probs >= thr).astype(int)
    print(f"\n=== Tuned threshold {thr:.2f} (calibrated) ===")
    print(classification_report(y_true, y_pred_thr, digits=3))
    print("Confusion matrix:\n", confusion_matrix(y_true, y_pred_thr))

    # AUC
    auc = roc_auc_score(y_true, probs)
    print(f"\nROC-AUC (calibrated): {auc:.4f}")

    # Small sweep
    print("\n--- Threshold Sweep (0.45–0.65, step=0.02) ---")
    best_t, best_f = thr, -1
    for t in np.linspace(0.45, 0.65, 11):
        f1 = f1_score(y_true, (probs >= t).astype(int), average="macro")
        print(f"t={t:.2f} → F1={f1:.4f}")
        if f1 > best_f:
            best_f, best_t = f1, t
    print(f"\n🌟 Best sweep threshold: {best_t:.2f} (macro-F1={best_f:.4f})")

if __name__ == "__main__":
    main()
