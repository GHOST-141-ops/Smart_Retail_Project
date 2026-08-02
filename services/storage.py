"""Small SQLite storage layer for demo visit, review, and chat analytics."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


class RetailStorage:
    """Persist demo activity so dashboard statistics are calculated, not hard-coded."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connection(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS visits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    customer_id TEXT,
                    customer_name TEXT,
                    status TEXT NOT NULL,
                    match_distance REAL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS reviews (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    sentiment TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS chat_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    sentiment TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    def log_visit(self, result: dict[str, Any]) -> None:
        with self._connection() as connection:
            connection.execute(
                """INSERT INTO visits (customer_id, customer_name, status, match_distance)
                   VALUES (?, ?, ?, ?)""",
                (
                    result.get("customer_id"),
                    result.get("customer_name"),
                    result["status"],
                    result.get("match_distance"),
                ),
            )

    def log_review(self, text: str, sentiment: dict[str, Any]) -> None:
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO reviews (text, sentiment, confidence) VALUES (?, ?, ?)",
                (text, sentiment["predicted_sentiment"], sentiment["confidence"]),
            )

    def log_chat(self, message: str, intent: str, sentiment: str) -> None:
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO chat_logs (message, intent, sentiment) VALUES (?, ?, ?)",
                (message, intent, sentiment),
            )

    def dashboard_stats(self) -> dict[str, Any]:
        with self._connection() as connection:
            total_visits = connection.execute("SELECT COUNT(*) FROM visits").fetchone()[0]
            recognized_visits = connection.execute(
                "SELECT COUNT(*) FROM visits WHERE status = 'recognized'"
            ).fetchone()[0]
            total_reviews = connection.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
            positive_reviews = connection.execute(
                "SELECT COUNT(*) FROM reviews WHERE sentiment = 'Positive'"
            ).fetchone()[0]
            chat_messages = connection.execute("SELECT COUNT(*) FROM chat_logs").fetchone()[0]

        positive_rate = round((positive_reviews / total_reviews) * 100, 2) if total_reviews else 0.0
        return {
            "total_store_visits": total_visits,
            "recognized_customer_visits": recognized_visits,
            "total_reviews_analyzed": total_reviews,
            "positive_feedback_rate": positive_rate,
            "chat_messages": chat_messages,
        }
