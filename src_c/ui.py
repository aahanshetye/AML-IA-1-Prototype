# src_c/ui.py
import os
import numpy as np
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from explain import explain, predict_proba, MAX_LEN

MODEL_DIR = "models/bertweet_colab"
BACKBONE  = "vinai/bertweet-base"

st.set_page_config(page_title="Hate Speech Detector", layout="centered")

# Load tokenizer/model once
@st.cache_resource
def load_artifacts():
    tok = AutoTokenizer.from_pretrained(BACKBONE, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    device = torch.device("mps") if torch.backends.mps.is_available() else (
             torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    model.to(device).eval()
    # load temperature / threshold if exist
    T = 1.0
    t_path = os.path.join(MODEL_DIR, "temperature.txt")
    if os.path.exists(t_path):
        T = float(open(t_path).read().strip())
    thr = 0.5
    th_path = os.path.join(MODEL_DIR, "threshold.txt")
    if os.path.exists(th_path):
        thr = float(open(th_path).read().strip())
    return tok, model, device, T, thr

tok, model, device, T, default_thr = load_artifacts()

st.title("Hate Speech & Abusive Language Demo (BERTweet)")
st.caption("Colab-trained model • Calibrated probabilities • Token attributions (Integrated Gradients)")

text = st.text_area("Enter a tweet/text", height=140,
                    value="I hate you 🤬 go away.")

thr = st.slider("Decision threshold (probability of class=HATE)", 0.10, 0.90, float(default_thr), 0.01)

if st.button("Analyze"):
    if not text.strip():
        st.warning("Please enter some text.")
        st.stop()

    # Encode and predict
    enc = tok(text, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        probs = torch.softmax(logits / T, dim=-1).cpu().numpy()[0]
    p_hate = float(probs[1])

    pred = int(p_hate >= thr)
    label = "HATE" if pred == 1 else "NOT HATE"
    st.markdown(f"### Prediction: **{label}**")
    st.write(f"Probability(HATE) = **{p_hate:.3f}**  |  Threshold = **{thr:.2f}**  |  Temp = **{T:.2f}**")

    # Explain
    try:
        tokens, scores, delta = explain(text, target_class=pred, max_len=MAX_LEN)
        st.write("**Top influential tokens:**")
        # sort by contribution
        pairs = [(tok, float(s)) for tok, s in zip(tokens, scores)]
        # remove special tokens
        pairs = [(t, s) for (t, s) in pairs if t not in tok.all_special_tokens and s > 1e-6]
        pairs = sorted(pairs, key=lambda x: x[1], reverse=True)[:15]
        for t, s in pairs:
            st.write(f"{t}: {s:.4f}")
        st.caption(f"IG convergence delta: {delta:.4f}")
    except Exception as e:
        st.error(f"Attribution failed: {e}")
