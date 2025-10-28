from fastapi import FastAPI
from pydantic import BaseModel
import torch, numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

app = FastAPI()
MODEL_DIR = "models/distilbert"
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

class Item(BaseModel):
    text: str

@app.post("/predict")
def predict(item: Item):
    enc = tok(item.text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, dim=-1).numpy().flatten()
    pred = int(np.argmax(probs))
    return {"label": "hate" if pred == 1 else "non-hate", "confidence": float(probs[pred])}
