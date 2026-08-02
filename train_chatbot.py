"""Train the ML fallback classifier for the retail-support chatbot."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


BASE_DIR = Path(__file__).resolve().parent
INTENTS_PATH = BASE_DIR / "data" / "intents.json"
MODEL_PATH = BASE_DIR / "models" / "chatbot_model.pkl"


def load_training_data() -> tuple[list[str], list[str]]:
    """Load and validate the custom retail FAQ intent dataset."""
    with INTENTS_PATH.open(encoding="utf-8") as intents_file:
        payload: dict[str, list[dict[str, Any]]] = json.load(intents_file)
    intents = payload.get("intents", [])
    if len(intents) < 2:
        raise ValueError("data/intents.json must contain at least two intents.")

    patterns: list[str] = []
    labels: list[str] = []
    for intent in intents:
        tag = intent.get("tag")
        intent_patterns = intent.get("patterns", [])
        responses = intent.get("responses", [])
        if not isinstance(tag, str) or not tag or not intent_patterns or not responses:
            raise ValueError("Every intent must provide a tag, patterns, and at least one response.")
        patterns.extend(intent_patterns)
        labels.extend([tag] * len(intent_patterns))
    return patterns, labels


def train() -> None:
    patterns, labels = load_training_data()
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2))),
            ("classifier", LogisticRegression(C=25, max_iter=1000, random_state=42)),
        ]
    )
    model.fit(patterns, labels)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Trained {len(set(labels))} intents from {len(patterns)} patterns.")
    print(f"Saved chatbot model to {MODEL_PATH}")


if __name__ == "__main__":
    train()
