# Model Card: Hate Speech & Abusive Language Detection — TweetEval + BERTweet Prototype

## Model Overview

| Field | Description |
|--------|--------------|
| **Model Name** | BERTweet Hate Speech Detection (TweetEval-Finetuned) |
| **Version** | v1.0 — October 2025 |
| **Developed by** | Aahan Shetye (KJSCE IT, Advanced Machine Learning IA-1 Project) |
| **Base Architecture** | `vinai/bertweet-base` (pretrained RoBERTa variant on 850M English tweets) |
| **Task Type** | Binary text classification — Hate Speech vs Non-Hate |
| **Languages Supported** | English (Twitter domain) |
| **Framework** | PyTorch + HuggingFace Transformers |
| **Explainability** | Integrated Gradients (Captum) — token-level attribution |
| **Deployment UI** | Streamlit Web Interface (`src/ui.py`) |
| **License** | Academic / Educational use only |

---

## Intended Use

**Primary goal:** Detect hate or abusive language in tweets and short social media posts.  
**Users:** Researchers, educators, moderators, developers exploring ethical AI/NLP.  
**Intended environment:** Educational, research, or small-scale moderation demos (non-production).  
**Input:** Short text (tweet, post, comment).  
**Output:**
- Prediction label: Hate or Not Hate  
- Confidence probability: Calibrated via temperature scaling  
- Explanations: Highlighted tokens that contributed to the decision  

### ✅ Appropriate Use
- Research in toxic language detection  
- Classroom or lab projects for explainable AI  
- Testing content moderation algorithms  
- Educational visualization of transformer-based NLP models  

### ⚠️ Out-of-Scope / Misuse
- Automated large-scale moderation without human oversight  
- Application in non-English or multi-lingual contexts  
- Legal or disciplinary decision-making without verification  

---

## Model Architecture

Input (tweet text)
→ BERTweet Tokenizer
→ Transformer Encoder (BERTweet-base)
→ Dropout (0.3)
→ Linear Classification Head (2 units)
→ Softmax → Probability

**Loss Function:** Weighted focal loss (γ = 1.5) + label smoothing (ε = 0.05)  
**Optimizer:** AdamW  
**Regularization:** Dropout 0.3, Weight Decay 0.02, Gradient Clipping 0.5  
**Training:** 2 frozen-head epochs + full unfreeze fine-tuning  
**Scheduler:** Linear warm-up (15%)  
**Calibration:** Temperature scaling (validation)  
**Threshold tuning:** Macro-F1 sweep (0.45–0.65 range)

---

## Training Data

| Dataset | Description | Samples | Labels |
|----------|--------------|----------|--------|
| **TweetEval (Hate subset)** | Benchmark for hate/offensive tweet classification | Train: ~9,000<br>Val: ~3,000<br>Test: ~1,000 | Binary: 0 = Not Hate, 1 = Hate |

**Preprocessing:** Lower-casing, URL/user normalization, emoji preservation.  
**Imbalance ratio:** ~1.38 : 1 (normal : hate).  
**Data Source:** TweetEval (Barbieri et al., 2020).  
**Tokenization:** BERTweet fast tokenizer (`vinai/bertweet-base`).

---

## Evaluation Results

| Metric | Validation | Test | Comments |
|---------|-------------|------|-----------|
| **Macro-F1** | 0.81 (best val) | 0.61–0.67 | Robust vs dataset baseline |
| **ROC-AUC** | 0.76 | 0.72–0.75 | Good discrimination |
| **Accuracy** | ~0.60 | ~0.58–0.62 | Reflects class imbalance |
| **Best Threshold (τ)** | 0.65 | — | Found by F1 sweep |
| **Temperature (T)** | 1.96 | — | Calibrated for confidence reliability |

### Confusion Matrix (Test @ τ=0.65)
| | Predicted Not Hate | Predicted Hate |
|---|---|---|
| **True Not Hate (1718)** | 701 | 1017 |
| **True Hate (1252)** | 113 | 1139 |

---

## Explainability (XAI)

**Method:** Integrated Gradients (Captum).  
**Baseline:** Zero embedding baseline.  
**Interpretation:** Tokens contributing most positively to “hate” class are highlighted red in UI.  
**Use:** Supports human review — allows moderators or researchers to see *why* a tweet was flagged.

**Example:**
> “Go back to your country you idiot 😡” →  
> **Highlights:** “back”, “country”, “idiot”, “😡”

---

## Ethical Considerations

### ⚖️ Bias & Fairness
- Model may over-rely on identity terms (e.g., nationality, religion).  
- No explicit debiasing was performed.  
- Fairness testing across demographic subgroups pending.

### 💬 Interpretability
- Explanations are post-hoc (not causal).  
- Should be interpreted as indicative, not definitive evidence.

### 🧑‍⚖️ Human Oversight
- Model intended to *assist*, not replace, human moderators.  
- False positives (benign text flagged) and false negatives (implicit hate missed) must be manually reviewed.

---

## Limitations
- Dataset coverage: Only English Twitter data; not generalizable to Reddit, YouTube, or multilingual domains.  
- Binary schema: Does not differentiate between hate types (sexism, racism, etc.).  
- Bias risk: May pick up correlations between protected group terms and hate label.  
- Sarcasm & implicit hate: Limited contextual understanding; sarcasm often misclassified.  
- Explainability fidelity: Token attributions indicate correlations, not causes.  

---

## Future Improvements
- Merge OLID + HASOC datasets for broader coverage.  
- Extend to multi-class and multilingual classification (XLM-R or HateBERT).  
- Add character-CNN layer to capture misspellings/elongations.  
- Use counterfactual data augmentation for fairness robustness.  
- Collect human feedback via UI for continual learning.