import streamlit as st, joblib
from lime.lime_text import LimeTextExplainer
import numpy as np

st.set_page_config(page_title="HS-Light (SVM)", layout="centered")
st.title("HS-Light: Hate/Abusive Language Detector — SVM (with LIME)")

pipe = joblib.load("models/svm_char.pkl")
labels = ["non-hate", "hate"]
explainer = LimeTextExplainer(class_names=labels)

txt = st.text_area("Enter text:", height=160)
if st.button("Analyze") and txt.strip():
    prob = pipe.predict_proba([txt])[0]
    pred = int(np.argmax(prob))
    st.write(f"**Prediction:** {labels[pred]} | **Confidence:** {prob[pred]:.3f}")

    exp = explainer.explain_instance(txt, pipe.predict_proba, num_features=10)
    st.subheader("Top contributing features")
    st.write(exp.as_list())
