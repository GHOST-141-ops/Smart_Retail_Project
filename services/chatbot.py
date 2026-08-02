"""Hybrid retail-support chatbot: exact FAQ rules plus ML intent fallback."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import joblib


class ChatbotService:
    """Serve FAQ answers with exact pattern matching and an intent classifier."""

    def __init__(self, intents_path: Path, model_path: Path, confidence_threshold: float = 0.3) -> None:
        with intents_path.open(encoding="utf-8") as intents_file:
            self.intents = json.load(intents_file)["intents"]
        self.intent_by_tag = {intent["tag"]: intent for intent in self.intents}
        self.model = joblib.load(model_path)
        self.confidence_threshold = confidence_threshold

    def _rule_based_match(self, message: str) -> dict[str, Any] | None:
        normalized_message = message.lower()
        for intent in self.intents:
            for pattern in intent["patterns"]:
                if re.search(rf"\b{re.escape(pattern.lower())}\b", normalized_message):
                    return intent
        return None

    def reply(self, message: str, sentiment: dict[str, Any]) -> dict[str, Any]:
        intent = self._rule_based_match(message)
        matched_by = "rule"
        confidence: float | None = 1.0

        if intent is None:
            probabilities = self.model.predict_proba([message])[0]
            best_index = int(probabilities.argmax())
            confidence = float(probabilities[best_index])
            predicted_tag = str(self.model.classes_[best_index])
            intent = self.intent_by_tag[predicted_tag]
            matched_by = "ml"

            if confidence < self.confidence_threshold:
                return {
                    "bot_reply": (
                        "I’m not fully sure I understood that. I can help with orders, returns, "
                        "shipping, payments, store information, or product questions."
                    ),
                    "intent": "fallback",
                    "intent_confidence": round(confidence, 4),
                    "matched_by": "fallback",
                }

        reply = intent["responses"][0]
        if sentiment["predicted_sentiment"] == "Negative" and intent["tag"] not in {"greeting", "goodbye"}:
            reply = f"I’m sorry this has been frustrating. {reply}"

        return {
            "bot_reply": reply,
            "intent": intent["tag"],
            "intent_confidence": round(confidence, 4) if confidence is not None else None,
            "matched_by": matched_by,
        }
