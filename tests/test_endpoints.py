"""Integration tests for the endpoints that do not need a computer-vision runtime."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from main import create_app


class RetailApiTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory()
        self.app = create_app(
            {
                "TESTING": True,
                "DATABASE_PATH": Path(self.temp_directory.name) / "retail.db",
            }
        )
        self.client = TestClient(self.app)
        self.client.__enter__()  # Start FastAPI's lifespan so models load once for the test class.

    def tearDown(self) -> None:
        self.client.__exit__(None, None, None)
        self.temp_directory.cleanup()

    def test_sentiment_analysis_is_logged(self) -> None:
        response = self.client.post(
            "/analyze-sentiment", json={"text": "Excellent quality and perfect fitting."}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["predicted_sentiment"], "Positive")

        stats = self.client.get("/dashboard/stats").json()
        self.assertEqual(stats["total_reviews_analyzed"], 1)

    def test_chatbot_uses_trained_ml_fallback(self) -> None:
        response = self.client.post("/chatbot", json={"message": "Can I pay with UPI?"})
        body = response.json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(body["intent"], "payment_methods")
        self.assertEqual(body["matched_by"], "ml")

    def test_chatbot_uses_exact_faq_rule(self) -> None:
        response = self.client.post("/chatbot", json={"message": "What are your store hours?"})
        body = response.json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(body["intent"], "store_hours")
        self.assertEqual(body["matched_by"], "rule")

    def test_requests_validate_required_input(self) -> None:
        self.assertEqual(self.client.post("/chatbot", json={}).status_code, 422)
        self.assertEqual(self.client.post("/analyze-sentiment", json={}).status_code, 422)
        self.assertEqual(self.client.post("/classify-product").status_code, 422)
        self.assertEqual(self.client.post("/recognize-face").status_code, 422)

    def test_api_key_protects_api_routes_but_not_dashboard(self) -> None:
        protected_app = create_app(
            {
                "TESTING": True,
                "DATABASE_PATH": Path(self.temp_directory.name) / "protected-retail.db",
                "API_KEY": "demo-secret",
            }
        )
        with TestClient(protected_app) as client:
            self.assertEqual(client.get("/").status_code, 200)
            self.assertEqual(client.get("/dashboard/stats").status_code, 401)
            self.assertEqual(
                client.get("/dashboard/stats", headers={"X-API-Key": "demo-secret"}).status_code,
                200,
            )


if __name__ == "__main__":
    unittest.main()
