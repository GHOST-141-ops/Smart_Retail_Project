"""FastAPI entry point for the Smart Retail & Customer Intelligence Platform."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from services.chatbot import ChatbotService
from services.sentiment import SentimentService
from services.storage import RetailStorage
from services.vision import FaceRecognitionService, ProductClassifierService


BASE_DIR = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 5 * 1024 * 1024


class SentimentRequest(BaseModel):
    """Validated request body for customer-review sentiment analysis."""

    text: str = Field(min_length=1, max_length=5_000, description="Customer review text")


class ChatRequest(BaseModel):
    """Validated request body for retail-support chatbot messages."""

    message: str = Field(min_length=1, max_length=2_000, description="Customer message")


def _load_optional_service(
    loader: Callable[..., Any], *arguments: Any
) -> tuple[Any | None, str | None]:
    """Keep the API available if an optional CV dependency is unavailable."""
    try:
        return loader(*arguments), None
    except Exception as error:  # The health endpoint reports the unavailable model.
        return None, str(error)


def _build_services(config: dict[str, Any]) -> dict[str, Any]:
    """Load every saved artifact once when the API starts."""
    storage = RetailStorage(Path(config["DATABASE_PATH"]))
    sentiment_service = SentimentService(
        BASE_DIR / "models" / "sentiment_model.pkl", BASE_DIR / "models" / "vectorizer.pkl"
    )
    chatbot_service = ChatbotService(
        BASE_DIR / "data" / "intents.json", BASE_DIR / "models" / "chatbot_model.pkl"
    )
    product_service, product_load_error = _load_optional_service(
        ProductClassifierService, BASE_DIR / "models" / "product_classifier.h5"
    )
    face_service, face_load_error = _load_optional_service(
        FaceRecognitionService, BASE_DIR / "models" / "face_db.pkl"
    )
    return {
        "storage": storage,
        "sentiment": sentiment_service,
        "chatbot": chatbot_service,
        "product": product_service,
        "face": face_service,
        "product_load_error": product_load_error,
        "face_load_error": face_load_error,
    }


def create_app(test_config: dict[str, Any] | None = None) -> FastAPI:
    """Create the API, dashboard, and model services.

    ``test_config`` lets the automated tests use an isolated SQLite database and
    avoids coupling test data to the dashboard's demo records.
    """
    config: dict[str, Any] = {
        "DATABASE_PATH": BASE_DIR / "data" / "retail.db",
        "API_KEY": os.getenv("SMART_RETAIL_API_KEY"),
    }
    if test_config:
        config.update(test_config)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.services = _build_services(config)
        yield

    app = FastAPI(
        title="Smart Retail & Customer Intelligence API",
        version="1.0.0",
        description=(
            "Unified API for product classification, returning-customer recognition, "
            "review sentiment, retail FAQ support, and demo analytics."
        ),
        lifespan=lifespan,
    )
    app.state.config = config
    app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
    templates = Jinja2Templates(directory=BASE_DIR / "templates")

    @app.middleware("http")
    async def validate_api_key(request: Request, call_next: Callable[..., Any]) -> Any:
        """Optionally require an API key for API routes, but not the dashboard/docs."""
        public_paths = {"/", "/docs", "/openapi.json", "/redoc"}
        configured_api_key = request.app.state.config.get("API_KEY")
        if (
            configured_api_key
            and request.url.path not in public_paths
            and not request.url.path.startswith("/static/")
            and request.headers.get("X-API-Key") != configured_api_key
        ):
            return JSONResponse(
                status_code=401, content={"error": "A valid X-API-Key header is required."}
            )
        return await call_next(request)

    @app.exception_handler(StarletteHTTPException)
    async def json_http_errors(request: Request, error: StarletteHTTPException) -> JSONResponse:
        """Return a small consistent JSON error body for application errors."""
        await http_exception_handler(request, error)
        return JSONResponse(status_code=error.status_code, content={"error": error.detail})

    @app.exception_handler(RequestValidationError)
    async def json_validation_errors(
        request: Request, error: RequestValidationError
    ) -> JSONResponse:
        """Give the dashboard a concise message while preserving validation details."""
        return JSONResponse(
            status_code=422,
            content={"error": "Invalid request input.", "detail": error.errors()},
        )

    def services(request: Request) -> dict[str, Any]:
        return request.app.state.services

    async def uploaded_image(file: UploadFile = File(...)) -> bytes:
        """Read and size-check an image upload before passing it to a CV service."""
        if not file.filename:
            raise HTTPException(status_code=400, detail="An image file is required in the 'file' field.")
        if file.content_type and not file.content_type.startswith("image/"):
            raise HTTPException(status_code=415, detail="The uploaded file must be an image.")
        file_bytes = await file.read()
        if not file_bytes:
            raise HTTPException(status_code=400, detail="The uploaded image is empty.")
        if len(file_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="The uploaded image must be 5 MB or smaller.")
        return file_bytes

    @app.get("/", include_in_schema=False)
    def dashboard(request: Request) -> Any:
        return templates.TemplateResponse(request=request, name="index.html")

    @app.get("/health", tags=["System"])
    def health(request: Request) -> dict[str, Any]:
        current_services = services(request)
        return {
            "status": "ok",
            "models": {
                "sentiment": "loaded",
                "chatbot": "loaded",
                "product_classifier": "loaded" if current_services["product"] else "unavailable",
                "face_recognition": "loaded" if current_services["face"] else "unavailable",
            },
            "model_load_errors": {
                key: value
                for key, value in {
                    "product_classifier": current_services["product_load_error"],
                    "face_recognition": current_services["face_load_error"],
                }.items()
                if value
            },
        }

    @app.post("/analyze-sentiment", tags=["NLP"])
    def analyze_sentiment(payload: SentimentRequest, request: Request) -> dict[str, Any]:
        text = payload.text.strip()
        if not text:
            raise HTTPException(status_code=422, detail="The 'text' field cannot be blank.")
        try:
            sentiment = services(request)["sentiment"].analyze(text)
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        services(request)["storage"].log_review(text, sentiment)
        return {"text": text, **sentiment}

    @app.post("/chatbot", tags=["Chatbot"])
    def chatbot(payload: ChatRequest, request: Request) -> dict[str, Any]:
        message = payload.message.strip()
        if not message:
            raise HTTPException(status_code=422, detail="The 'message' field cannot be blank.")
        try:
            sentiment = services(request)["sentiment"].analyze(message)
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        chatbot_response = services(request)["chatbot"].reply(message, sentiment)
        services(request)["storage"].log_chat(
            message, chatbot_response["intent"], sentiment["predicted_sentiment"]
        )
        return {"customer_message": message, **sentiment, **chatbot_response}

    @app.post("/classify-product", tags=["Computer vision"])
    async def classify_product(request: Request, file: UploadFile = File(...)) -> dict[str, Any]:
        file_bytes = await uploaded_image(file)
        product_service = services(request)["product"]
        if product_service is None:
            raise HTTPException(
                status_code=503,
                detail="Product classifier is unavailable. Check /health for the model-loading error.",
            )
        try:
            return product_service.classify(file_bytes)
        except Exception as error:
            raise HTTPException(status_code=400, detail=f"Could not process this product image: {error}") from error

    @app.post("/recognize-face", tags=["Computer vision"])
    async def recognize_face(request: Request, file: UploadFile = File(...)) -> dict[str, Any]:
        file_bytes = await uploaded_image(file)
        face_service = services(request)["face"]
        if face_service is None:
            raise HTTPException(
                status_code=503,
                detail="Face-recognition service is unavailable. Check /health for the model-loading error.",
            )
        try:
            result = face_service.recognize(file_bytes)
        except Exception as error:
            raise HTTPException(status_code=400, detail=f"Could not process this face image: {error}") from error
        services(request)["storage"].log_visit(result)
        return result

    @app.get("/dashboard/stats", tags=["Dashboard"])
    def get_stats(request: Request) -> dict[str, Any]:
        return services(request)["storage"].dashboard_stats()

    return app


app = create_app()
