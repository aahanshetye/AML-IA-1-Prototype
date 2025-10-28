# src/train.py — BERTweet with stronger regularization to prevent overfitting
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import math
import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import precision_recall_fscore_support, f1_score
from collections import Counter

# ---------------- CONFIG ----------------
BACKBONE    = "vinai/bertweet-base"
MODEL_DIR   = "models/distilbert"
MAX_LEN     = 128
EPOCHS      = 10                       # ↑ increased with better early stopping
LR_HEAD     = 3e-5                     # ↓ reduced from 5e-5
LR_FULL     = 8e-6                     # ↓ reduced from 1e-5
BATCH_TRAIN = 24
BATCH_EVAL  = 64
LABEL_SMOOTH = 0.05                    
CLIP_NORM    = 0.5                     # ↓ reduced from 1.0 for stability
EARLY_STOP_PATIENCE = 3                # ↑ increased from 2
SEED = 42

# Regularization (stronger)
DROPOUT_RATE        = 0.3              # matches your original
WEIGHT_DECAY        = 0.02             # ↑ increased from 0.01
ATTENTION_DROPOUT   = 0.2              # new: dropout in attention
HIDDEN_DROPOUT      = 0.3              # explicit hidden dropout

# Loss options
USE_FOCAL          = True
FOCAL_GAMMA        = 1.5
CONF_PEN           = 0.0
FREEZE_HEAD_EPOCHS = 2
# ----------------------------------------

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)

def macro_f1(y_true, y_pred):
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"precision": p, "recall": r, "macro_f1": f1}

def label_smoothing_loss(logits, labels, smoothing=0.05):
    C = logits.size(-1)
    with torch.no_grad():
        smooth = torch.full_like(logits, smoothing / C)
        smooth.scatter_(1, labels.unsqueeze(1), 1.0 - smoothing + smoothing / C)
    log_probs = torch.log_softmax(logits, dim=-1)
    return -(smooth * log_probs).sum(dim=-1).mean()

def class_weights_from_list(labels_list):
    """Compute balanced class weights."""
    cnt = Counter(labels_list)
    n0, n1 = cnt.get(0, 1), cnt.get(1, 1)
    tot = n0 + n1
    w0 = tot / (2.0 * n0)
    w1 = tot / (2.0 * n1)
    print(f"Class distribution: 0={n0}, 1={n1} (ratio={n0/n1:.2f})")
    return torch.tensor([w0, w1], dtype=torch.float32)


def focal_loss_with_weights(logits, labels, class_weights, gamma=1.5, smoothing=0.0):
    ls = label_smoothing_loss(logits, labels, smoothing) if smoothing > 0 else 0.0
    log_probs = torch.log_softmax(logits, dim=-1)
    probs = torch.softmax(logits, dim=-1)
    pt = probs.gather(1, labels.unsqueeze(1)).squeeze(1)
    log_pt = log_probs.gather(1, labels.unsqueeze(1)).squeeze(1)
    at = class_weights.to(logits.device).gather(0, labels)  # inverse-freq weights
    loss_focal = -(at * ((1 - pt) ** gamma) * log_pt).mean()
    return loss_focal + (ls if isinstance(ls, torch.Tensor) else 0.0)

@torch.no_grad()
def evaluate_cpu(model, loader):
    model.eval()
    logits_all, labels_all = [], []
    for batch in loader:
        batch = {k: v.to("cpu") for k, v in batch.items()}
        batch.pop("token_type_ids", None)
        logits = model(**batch).logits
        logits_all.append(logits.numpy())
        labels_all.append(batch["labels"].numpy())
    logits = np.concatenate(logits_all)
    labels = np.concatenate(labels_all)
    metrics = macro_f1(labels, logits.argmax(1))
    return logits, labels, metrics

def fit_temperature(val_logits_np, val_labels_np, max_iter=100):
    """Fit temperature with more iterations for better calibration."""
    device = torch.device("cpu")
    logits = torch.tensor(val_logits_np, dtype=torch.float32, device=device)
    labels = torch.tensor(val_labels_np, dtype=torch.long, device=device)
    T = torch.nn.Parameter(torch.ones(1, dtype=torch.float32, device=device))
    opt = torch.optim.LBFGS([T], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")
    
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits / torch.clamp(T, min=0.05, max=5.0), labels)
        loss.backward()
        return loss
    
    opt.step(closure)
    final_T = float(torch.clamp(T, min=0.05, max=5.0).item())
    
    # Compute calibration metrics
    probs_before = torch.softmax(torch.tensor(val_logits_np), dim=-1).numpy()
    probs_after = torch.softmax(torch.tensor(val_logits_np) / final_T, dim=-1).numpy()
    
    return final_T

def sweep_threshold(y_true, probs, lo=0.25, hi=0.85, steps=61):
    """Sweep with wider range and more steps."""
    best_t, best_f1 = 0.5, -1
    for t in np.linspace(lo, hi, steps):
        f1 = f1_score(y_true, (probs >= t).astype(int), average="macro")
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t, best_f1

def build_optimizer(model, lr, weight_decay=0.05):
    """Build optimizer with stronger weight decay."""
    no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias"]
    params = [
        {"params": [p for n,p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": weight_decay},
        {"params": [p for n,p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(params, lr=lr, eps=1e-8)

def freeze_encoder(model, freeze=True):
    for n, p in model.named_parameters():
        if "classifier" in n:
            p.requires_grad = True
        else:
            p.requires_grad = not freeze

def configure_dropout(model, dropout_rate=0.3, attention_dropout=0.2, hidden_dropout=0.3):
    """Configure dropout rates for better regularization."""
    model.config.hidden_dropout_prob = hidden_dropout
    model.config.attention_probs_dropout_prob = attention_dropout
    model.config.classifier_dropout = dropout_rate
    
    # Apply to model (for RoBERTa/BERTweet)
    if hasattr(model, 'roberta'):
        model.roberta.config.hidden_dropout_prob = hidden_dropout
        model.roberta.config.attention_probs_dropout_prob = attention_dropout

def main():
    set_seed(SEED)
    device = torch.device("cpu")
    print("⚙️ Training on CPU (BERTweet + enhanced regularization)")

    # Load dataset
    ds_raw = load_dataset("tweet_eval", "hate")
    train_labels_raw = ds_raw["train"]["label"]

    # Tokenizer
    tok = AutoTokenizer.from_pretrained(BACKBONE, use_fast=True, normalization=True)

    def tok_fn(b): 
        return tok(b["text"], truncation=True, padding=False, max_length=MAX_LEN)
    
    ds = ds_raw.map(tok_fn, batched=True).rename_columns({"label": "labels"})
    ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    train_ds, val_ds = ds["train"], ds["validation"]
    collator = DataCollatorWithPadding(tok)
    train_loader = DataLoader(train_ds, batch_size=BATCH_TRAIN, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=BATCH_EVAL, shuffle=False, collate_fn=collator)

    # Class weights
    cw = class_weights_from_list(train_labels_raw).to(device)
    print(f"Class weights: {cw.tolist()}")

    # Model with dropout configuration
    model = AutoModelForSequenceClassification.from_pretrained(BACKBONE, num_labels=2)
    configure_dropout(model, DROPOUT_RATE, ATTENTION_DROPOUT, HIDDEN_DROPOUT)
    model.to(device, dtype=torch.float32)
    
    print(f"Regularization: dropout={DROPOUT_RATE}, attention_dropout={ATTENTION_DROPOUT}, "
          f"hidden_dropout={HIDDEN_DROPOUT}, weight_decay={WEIGHT_DECAY}")

    # Phase 1: frozen encoder
    freeze_encoder(model, freeze=True)
    opt = build_optimizer(model, lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    total_steps = EPOCHS * len(train_loader)
    sched = get_linear_schedule_with_warmup(opt, int(0.15 * total_steps), total_steps)

    best_f1, patience = -1.0, 0
    best_state = None
    cached_val = None
    epoch_history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        
        # Unfreeze at specified epoch
        if epoch == FREEZE_HEAD_EPOCHS + 1:
            freeze_encoder(model, freeze=False)
            opt = build_optimizer(model, lr=LR_FULL, weight_decay=WEIGHT_DECAY)
            sched = get_linear_schedule_with_warmup(opt, int(0.15 * total_steps), total_steps)
            print(f"🔓 Unfroze encoder (LR={LR_FULL:.2e}, wd={WEIGHT_DECAY})")

        running_loss = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            batch.pop("token_type_ids", None)
            out = model(**batch)
            logits = out.logits

            if USE_FOCAL:
                loss = focal_loss_with_weights(
                    logits, batch["labels"], cw,
                    gamma=FOCAL_GAMMA,
                    smoothing=LABEL_SMOOTH
                )
            else:
                ce = torch.nn.CrossEntropyLoss(weight=cw)(logits, batch["labels"])
                ls = label_smoothing_loss(logits, batch["labels"], LABEL_SMOOTH)
                loss = ce + ls

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            opt.step()
            sched.step()
            opt.zero_grad()
            running_loss += float(loss.item())

        avg_loss = running_loss / len(train_loader)

        # Validation
        val_logits, val_labels, metrics = evaluate_cpu(model, val_loader)
        epoch_history.append(metrics["macro_f1"])
        
        print(f"Epoch {epoch:2d}/{EPOCHS} | loss={avg_loss:.4f} | "
              f"F1={metrics['macro_f1']:.4f} (P={metrics['precision']:.4f}, R={metrics['recall']:.4f})")

        cached_val = (val_logits, val_labels)

        # Save best model
        if metrics["macro_f1"] > best_f1 + 1e-5:
            best_f1, patience = metrics["macro_f1"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            os.makedirs(MODEL_DIR, exist_ok=True)
            model.load_state_dict(best_state, strict=True)
            model.save_pretrained(MODEL_DIR)
            tok.save_pretrained(MODEL_DIR)
            print(f"✓ Saved new best model (F1={best_f1:.4f})")
        else:
            patience += 1
            if patience >= EARLY_STOP_PATIENCE:
                print(f"⏹️  Early stopping (no improvement for {EARLY_STOP_PATIENCE} epochs)")
                break

    # Load best model
    os.makedirs(MODEL_DIR, exist_ok=True)
    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
    model.save_pretrained(MODEL_DIR)
    tok.save_pretrained(MODEL_DIR)
    print(f"\n✅ Training complete! Best val F1: {best_f1:.4f}")

    # Calibration
    print("\n🌡️  Fitting temperature scaling...")
    assert cached_val is not None
    val_logits, val_labels = cached_val
    T = fit_temperature(val_logits, val_labels, max_iter=100)
    with open(os.path.join(MODEL_DIR, "temperature.txt"), "w") as f:
        f.write(str(T))
    print(f"Saved temperature: T={T:.4f}")

    # Threshold tuning
    print("\n🎯 Tuning decision threshold...")
    probs_cal = torch.softmax(torch.tensor(val_logits, dtype=torch.float32) / T, dim=-1).numpy()[:, 1]
    best_t, best_f1_cal = sweep_threshold(val_labels, probs_cal, lo=0.25, hi=0.85, steps=61)
    with open(os.path.join(MODEL_DIR, "threshold.txt"), "w") as f:
        f.write(str(best_t))
    print(f"Saved threshold: {best_t:.3f} (calibrated val F1={best_f1_cal:.4f})")

    print("\n✨ Done! Model saved to:", MODEL_DIR)

if __name__ == "__main__":
    main()