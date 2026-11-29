"""
Wine Cultivar Classification API.

Run from the src/ directory:
    uvicorn main:app --reload
"""
import logging
import secrets
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, Security, status
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

import config
from predict import ModelNotLoadedError, ModelService
from schemas import (
    BatchPredictionResponse,
    BatchRequest,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
    ReloadResponse,
    WineFeatures,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("wine_api")


# --------------------------------------------------------------------------- #
# Lifespan: load the model ONCE when the server starts (not on every request)
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(app: FastAPI):
    service = ModelService(config.MODEL_PATH)
    try:
        service.load()
        logger.info("Loaded model %s from %s", service.metadata["model_version"], config.MODEL_PATH)
    except FileNotFoundError:
        # Start anyway so /health can report the problem instead of crashing.
        logger.error("Model file not found at %s - run `python train.py` first", config.MODEL_PATH)
    app.state.model_service = service
    yield
    logger.info("Shutting down")


tags_metadata = [
    {"name": "health", "description": "Liveness / readiness checks."},
    {"name": "prediction", "description": "Classify wine samples into one of three cultivars."},
    {"name": "model", "description": "Inspect and manage the served model."},
]

app = FastAPI(
    title="Wine Cultivar Classifier API",
    description="Serves a RandomForest model trained on the UCI Wine dataset.",
    version="2.0.0",
    lifespan=lifespan,
    openapi_tags=tags_metadata,
)


# --------------------------------------------------------------------------- #
# Middleware: request ID + latency header + access log
# --------------------------------------------------------------------------- #
@app.middleware("http")
async def add_request_context(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", uuid.uuid4().hex[:12])
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    logger.info(
        "id=%s %s %s -> %d (%.2f ms)",
        request_id, request.method, request.url.path, response.status_code, elapsed_ms,
    )
    return response


# --------------------------------------------------------------------------- #
# Error handling
# --------------------------------------------------------------------------- #
@app.exception_handler(ModelNotLoadedError)
async def model_not_loaded_handler(request: Request, exc: ModelNotLoadedError):
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "Model is not loaded. Train it with `python train.py` and call POST /model/reload."},
    )


# --------------------------------------------------------------------------- #
# Dependencies
# --------------------------------------------------------------------------- #
def get_model_service(request: Request) -> ModelService:
    return request.app.state.model_service


api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(api_key: str | None = Security(api_key_header)) -> None:
    # compare_digest avoids leaking the key through response-time differences.
    # Compare bytes: with str args it raises TypeError on non-ASCII input (-> 500).
    if api_key is None or not secrets.compare_digest(api_key.encode(), config.API_KEY.encode()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing X-API-Key")


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/", tags=["health"])
async def root():
    return {"service": app.title, "version": app.version, "docs": "/docs", "health": "/health"}


@app.get("/health", response_model=HealthResponse, tags=["health"],
         responses={503: {"model": HealthResponse, "description": "Model not loaded"}})
async def health(service: ModelService = Depends(get_model_service)):
    """Returns 200 when the model is loaded and ready, 503 otherwise."""
    if not service.is_loaded:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=HealthResponse(status="unavailable", model_loaded=False).model_dump(),
        )
    return HealthResponse(status="healthy", model_loaded=True,
                          model_version=service.metadata["model_version"])


# NOTE: prediction routes are plain `def`, not `async def`. Model inference is
# CPU-bound; FastAPI runs sync handlers in a thread pool so they don't block
# the event loop while other requests are being served.
@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(sample: WineFeatures, service: ModelService = Depends(get_model_service)):
    """Classify a single wine sample."""
    result = service.predict([sample.to_row()])[0]
    return PredictionResponse(**result, model_version=service.metadata["model_version"])


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["prediction"])
def predict_batch(batch: BatchRequest, service: ModelService = Depends(get_model_service)):
    """Classify up to MAX_BATCH_SIZE samples in one request (single vectorised model call)."""
    results = service.predict([s.to_row() for s in batch.samples])
    return BatchPredictionResponse(
        model_version=service.metadata["model_version"], count=len(results), predictions=results
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["model"])
async def model_info(service: ModelService = Depends(get_model_service)):
    """Metadata and held-out test metrics for the model currently being served."""
    return ModelInfoResponse(**service.metadata)


@app.post("/model/reload", response_model=ReloadResponse, tags=["model"],
          dependencies=[Depends(require_api_key)])
def reload_model(service: ModelService = Depends(get_model_service)):
    """
    Hot-reload the model file from disk without restarting the server
    (e.g. after re-running train.py). Requires the `X-API-Key` header.
    """
    previous = service.metadata["model_version"] if service.is_loaded else None
    try:
        current = service.reload()["model_version"]
    except FileNotFoundError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"Model file not found at {config.MODEL_PATH}")
    logger.info("Model reloaded: %s -> %s", previous, current)
    return ReloadResponse(status="reloaded", previous_version=previous, current_version=current)
