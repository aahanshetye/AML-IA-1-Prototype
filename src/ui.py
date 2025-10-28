# src/ui.py — Streamlit UI (fixed dtype + cleaner attributions)
import os
import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from explain import explain  # uses LayerIntegratedGradients

MODEL_DIR = "models/distilbert"
BACKBONE = "vinai/bertweet-base"
MAX_LEN = 128
DEVICE = torch.device("cpu")  # keep CPU for Streamlit stability

st.set_page_config(page_title="Hate Speech Detector (BERTweet)", layout="centered")

@st.cache_resource
def load_pipe():
    # Load model safely on CPU with explicit dtype; avoid meta tensors
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR,
        dtype=torch.float32,
        low_cpu_mem_usage=False
    )
    model.eval().to(DEVICE)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True, normalization=True)

    # Calibration params
    try:
        with open(os.path.join(MODEL_DIR, "temperature.txt")) as f:
            T = float(f.read().strip())
    except Exception:
        T = 1.0
    try:
        with open(os.path.join(MODEL_DIR, "threshold.txt")) as f:
            THRESH = float(f.read().strip())
    except Exception:
        THRESH = 0.5

    return tok, model, T, THRESH

tok, model, T, THRESH = load_pipe()

st.title("Hate Speech & Abusive Language Detector (BERTweet)")
st.caption(f"Threshold={THRESH:.2f} · Temperature={T:.2f} · Device={DEVICE}")

text = st.text_area("Enter text", height=140, placeholder="Type or paste a tweet / message…")

if st.button("Analyze") and text.strip():
    # Predict + explain
    pred_label, prob1, tokens, scores = explain(
        text,
        model=model,
        tok=tok,
        T=T,
        max_len=MAX_LEN,
        device=DEVICE,
    )

    st.subheader(f"Prediction: {'HATE' if pred_label == 1 else 'NON-HATE'} (p(hate)={prob1:.3f})")

    # --- Token heatmap (hide special/pad tokens) ---
    def colorize(tok, s):
        # s ∈ [-1, 1]; green positive, red negative
        if s >= 0:
            alpha = min(1.0, float(s))
            return f"<span style='background:rgba(0,200,0,{alpha:.2f}); padding:2px 4px; border-radius:4px'>{tok}</span>"
        else:
            alpha = min(1.0, float(-s))
            return f"<span style='background:rgba(200,0,0,{alpha:.2f}); padding:2px 4px; border-radius:4px'>{tok}</span>"

    # Filter out padding / special tokens for cleaner view
    filtered = [(t, s) for t, s in zip(tokens, scores) if t not in {"<pad>", "<s>", "</s>"}]
    safe_tokens = [t.replace("<", "&lt;").replace(">", "&gt;") for t, _ in filtered]
    html = " ".join(colorize(t, s) for t, (_, s) in zip(safe_tokens, filtered))

    st.markdown(html, unsafe_allow_html=True)
    st.caption("Token attributions via LayerIntegratedGradients (w.r.t. embedding layer).")
