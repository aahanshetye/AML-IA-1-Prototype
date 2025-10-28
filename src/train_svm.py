from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import joblib

ds = load_dataset("tweet_eval", "hate")
X_train, y_train = ds["train"]["text"], ds["train"]["label"]
X_val, y_val = ds["validation"]["text"], ds["validation"]["label"]

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), analyzer="char_wb", min_df=2, max_features=100000)),
    ("clf", SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=10, random_state=42))
]).fit(X_train, y_train)

pred = pipe.predict(X_val)
print(classification_report(y_val, pred, digits=3))
joblib.dump(pipe, "models/svm_char.pkl")
