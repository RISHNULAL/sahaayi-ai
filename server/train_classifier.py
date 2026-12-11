from pathlib import Path
import csv
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
rows = list(csv.DictReader((ROOT / "data" / "mood_dataset.csv").open(encoding="utf-8")))
if len(rows) < 16 or not all(row.get("text") and row.get("mood") for row in rows):
    raise SystemExit("Mood dataset is missing required examples.")
model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=3000, sublinear_tf=True)),
    ("classifier", LogisticRegression(max_iter=300, class_weight="balanced", random_state=42)),
])
model.fit([row["text"] for row in rows], [row["mood"] for row in rows])
path = ROOT / "models" / "mood_classifier.joblib"
joblib.dump(model, path, compress=3)
print(f"Saved {path.name} using {len(rows)} examples. This lightweight classifier is reflective guidance, not a clinical assessment.")
