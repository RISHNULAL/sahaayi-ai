"""Train a calibrated bilingual/Manglish classifier on the 50,000-sample Sahaaya dataset."""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from build_dataset import DATASET_PATH, SCENARIOS, build_dataset

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "mood_classifier.joblib"
CRISIS_LABEL = "crisis_self_harm_violence"


def load_dataset(path: Path) -> tuple[list[str], list[str]]:
    if not path.exists():
        build_dataset()
    texts: list[str] = []
    labels: list[str] = []
    expected = set(SCENARIOS.keys())
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            text = (item.get("text") or "").strip()
            label = (item.get("label") or "").strip()
            if text and label in expected:
                texts.append(text)
                labels.append(label)
    if len(texts) < 50000:
        build_dataset()
        return load_dataset(path)
    return texts, labels


def build_pipeline() -> Pipeline:
    features = FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                ngram_range=(1, 3),
                max_features=20000,
                sublinear_tf=True,
                dtype=np.float32,
            ),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=25000,
                sublinear_tf=True,
                dtype=np.float32,
            ),
        ),
    ])
    base = LinearSVC(C=1.0, class_weight="balanced", random_state=42)
    calibrated = CalibratedClassifierCV(estimator=base, cv=3, method="sigmoid")
    return Pipeline([
        ("features", features),
        ("classifier", calibrated),
    ])


def main() -> None:
    started = time.perf_counter()
    texts, labels = load_dataset(DATASET_PATH)
    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=42
    )

    eval_pipe = build_pipeline()
    eval_pipe.fit(X_train, y_train)
    val_preds = eval_pipe.predict(X_val)

    acc = accuracy_score(y_val, val_preds)
    macro_f1 = f1_score(y_val, val_preds, average="macro")
    crisis_recall = float(recall_score(y_val, val_preds, labels=[CRISIS_LABEL], average=None)[0])

    full_pipe = build_pipeline()
    full_pipe.fit(texts, labels)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(full_pipe, MODEL_PATH, compress=3)

    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    elapsed = time.perf_counter() - started
    print(
        f"Validation ({len(X_val)} samples): accuracy={acc:.4f}, macro_f1={macro_f1:.4f}, "
        f"{CRISIS_LABEL}_recall={crisis_recall:.4f}"
    )
    print(f"Saved {MODEL_PATH.name} ({size_mb:.2f} MB) on {len(texts)} samples in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
