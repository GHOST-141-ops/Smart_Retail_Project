"""Inference service for the trained customer-review sentiment model."""

from __future__ import annotations

import re
import string
from pathlib import Path
from typing import Any

import joblib
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


class SentimentService:
    """Load and use the TF-IDF + Logistic Regression sentiment artifacts."""

    def __init__(self, model_path: Path, vectorizer_path: Path) -> None:
        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)

    @staticmethod
    def clean_text(text: str) -> str:
        """Apply the preprocessing used by the sentiment-training notebook."""
        try:
            stop_words = set(stopwords.words("english"))
            lemmatizer = WordNetLemmatizer()
        except LookupError as error:
            raise RuntimeError(
                "Missing NLTK data. Run: python -m nltk.downloader stopwords wordnet omw-1.4"
            ) from error

        text = text.lower()
        text = re.sub(r"http\S+|www\S+", "", text)
        text = re.sub(r"<.*?>", "", text)
        text = re.sub(r"\d+", "", text)
        text = text.translate(str.maketrans("", "", string.punctuation)).strip()
        words = [word for word in text.split() if word not in stop_words]
        return " ".join(lemmatizer.lemmatize(word) for word in words)

    def analyze(self, text: str) -> dict[str, Any]:
        cleaned_text = self.clean_text(text)
        features = self.vectorizer.transform([cleaned_text])
        prediction = int(self.model.predict(features)[0])
        probabilities = self.model.predict_proba(features)[0]

        return {
            "predicted_sentiment": "Positive" if prediction == 1 else "Negative",
            "confidence": round(float(max(probabilities)), 4),
        }
