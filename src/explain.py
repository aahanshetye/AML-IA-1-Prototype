# src/explain.py — LayerIntegratedGradients for BERTweet (fixed for Streamlit)
import os
import numpy as np
import torch
from captum.attr import LayerIntegratedGradients
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "models/distilbert"
DEFAULT_MAX_LEN = 128

def _read_calibration(model_dir):
    try:
        T = float(open(os.path.join(model_dir, "temperature.txt")).read().strip())
    except Exception:
        T = 1.0
    try:
        THRESH = float(open(os.path.join(model_dir, "threshold.txt")).read().strip())
    except Exception:
        THRESH = 0.5
    return T, THRESH

def _forward(model, T, input_ids, attention_mask, target_class):
    """Forward function for attribution – returns probability for target class."""
    outputs = model(
        input_ids=input_ids.long(),
        attention_mask=attention_mask.long()
    )
    logits = outputs.logits / T
    probs = torch.softmax(logits, dim=-1)
    return probs[:, target_class]

def explain(text, model, tok, T=1.0, max_len=DEFAULT_MAX_LEN, device=torch.device("cpu")):
    """
    Returns:
        pred_label (int), prob_hate (float), tokens (List[str]), scores (np.ndarray in [-1,1])
    """
    model.eval()

    enc = tok(
        text,
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt"
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    # Pred
    with torch.no_grad():
        logits = model(
            input_ids=input_ids.long(),
            attention_mask=attention_mask.long()
        ).logits / T
        probs = torch.softmax(logits, dim=-1)
        prob1 = float(probs[0, 1].item())
        pred_label = int(torch.argmax(probs, dim=-1).item())

    # LayerIntegratedGradients over embedding layer
    if not hasattr(model, "roberta") or not hasattr(model.roberta, "embeddings"):
        raise RuntimeError("Expected a RoBERTa/BERTweet-like model with .roberta.embeddings")

    def forward_for_lig(ids, attn):
        # IMPORTANT: no torch.no_grad() here; Captum needs gradients
        return _forward(model, T, ids, attn, target_class=pred_label)

    lig = LayerIntegratedGradients(forward_for_lig, model.roberta.embeddings)

    # Compute attributions
    attributions = lig.attribute(
        inputs=input_ids.long(),
        additional_forward_args=(attention_mask.long(),),
        n_steps=24,
        internal_batch_size=1
    )
    # Aggregate across hidden dimension
    token_attr = attributions.sum(dim=-1).squeeze(0).detach().cpu().numpy()

    # Normalize to [-1, 1] (avoid div by zero)
    denom = np.max(np.abs(token_attr)) + 1e-9
    scores = token_attr / denom

    tokens = tok.convert_ids_to_tokens(input_ids.squeeze(0).tolist())
    return pred_label, prob1, tokens, scores

if __name__ == "__main__":
    # Quick sanity run on CPU
    device = torch.device("cpu")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, torch_dtype=torch.float32)
    model.eval().to(device)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True, normalization=True)
    T, _ = _read_calibration(MODEL_DIR)

    sample = "I hate this. You're awful!"
    pred, p1, toks, scrs = explain(sample, model, tok, T=T, device=device)
    print("Pred:", pred, "p(hate):", round(p1, 3))
    print("Tokens:", toks)
    print("Scores:", np.round(scrs, 3))
