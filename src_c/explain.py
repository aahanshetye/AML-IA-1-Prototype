# src_c/explain.py
import os
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from captum.attr import IntegratedGradients

MODEL_DIR = "models/bertweet_colab"
BACKBONE  = "vinai/bertweet-base"
MAX_LEN   = 128

_device = torch.device("mps") if torch.backends.mps.is_available() else (
          torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

_tok   = AutoTokenizer.from_pretrained(BACKBONE, use_fast=True)
_model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(_device).eval()

# load temperature if available
_T = 1.0
t_path = os.path.join(MODEL_DIR, "temperature.txt")
if os.path.exists(t_path):
    _T = float(open(t_path).read().strip())

@torch.no_grad()
def predict_proba(input_ids, attention_mask):
    logits = _model(input_ids=input_ids, attention_mask=attention_mask).logits
    return torch.softmax(logits / _T, dim=-1)

def _forward_on_embeds(embeds, attention_mask, target):
    # Forward using custom embeddings
    outputs = _model(inputs_embeds=embeds, attention_mask=attention_mask).logits
    # Return the logit/prob for the target class
    return (outputs / _T)[:, target]

def explain(text: str, target_class: int, max_len: int = MAX_LEN, n_steps: int = 24):
    # Tokenize
    enc = _tok(text, truncation=True, max_length=max_len, return_tensors="pt")
    input_ids = enc["input_ids"].to(_device)          # shape [1, L], long
    attention_mask = enc["attention_mask"].to(_device)

    # Get embeddings for input ids
    with torch.no_grad():
        embeds = _model.get_input_embeddings()(input_ids)   # [1, L, d]
    embeds = embeds.detach().requires_grad_(True)

    # Baseline = zero embeddings
    baseline = torch.zeros_like(embeds)

    ig = IntegratedGradients(lambda e: _forward_on_embeds(e, attention_mask, target_class))
    attributions, delta = ig.attribute(inputs=embeds,
                                       baselines=baseline,
                                       n_steps=n_steps,
                                       return_convergence_delta=True)

    # Aggregate token attributions by L1 norm across hidden dim
    token_scores = attributions.abs().sum(dim=-1).squeeze(0)  # [L]
    token_scores = token_scores / (token_scores.sum() + 1e-8)
    tokens = _tok.convert_ids_to_tokens(input_ids.squeeze(0).tolist())
    return tokens, token_scores.detach().cpu().numpy(), float(delta.detach().cpu().numpy())

__all__ = ["explain", "predict_proba", "MAX_LEN"]
