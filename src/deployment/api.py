"""FastAPI deployment module for model serving."""

import os
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from stock_forecast.src.utils.config import Config
from stock_forecast.src.utils.logger import get_logger

logger = get_logger("deployment.api")

# Pydantic models for request/response
class PredictionRequest(BaseModel):
    features: List[List[float]] = Field(..., description="Sequence of feature vectors")
    model_name: str = Field("bilstm", description="Model to use for prediction")
    return_confidence: bool = Field(False, description="Return prediction intervals")


class PredictionResponse(BaseModel):
    predictions: List[float]
    model_name: str
    inference_time_ms: float
    confidence_intervals: Optional[List[Dict[str, float]]] = None


class HealthResponse(BaseModel):
    status: str
    models_loaded: List[str]
    version: str


class ModelService:
    """Model loading and inference service."""

    def __init__(self, config: Config):
        self.config = config
        self.models: Dict[str, Any] = {}
        self.model_dir = config.get("deployment.model_dir", "models/saved")

    def load_model(self, name: str, path: Optional[str] = None):
        """Load a model from disk."""
        import tensorflow as tf

        if path is None:
            path = os.path.join(self.model_dir, f"{name}_model.keras")

        if not os.path.exists(path):
            logger.warning(f"Model not found: {path}")
            return False

        try:
            self.models[name] = tf.keras.models.load_model(path)
            logger.info(f"Loaded model: {name}")
            return True
        except Exception as e:
            logger.error(f"Failed to load {name}: {e}")
            return False

    def load_all_models(self):
        """Load all available models."""
        for name in ["cnn", "rnn", "lstm", "bilstm", "gru", "gnn", "xgboost", "stacked"]:
            self.load_model(name)

    def predict(self, model_name: str, features: np.ndarray) -> np.ndarray:
        """Generate predictions."""
        if model_name not in self.models:
            raise HTTPException(status_code=404, detail=f"Model not loaded: {model_name}")

        model = self.models[model_name]
        features = np.array(features, dtype=np.float32)

        if features.ndim == 2:
            features = features.reshape(1, *features.shape)

        predictions = model.predict(features, verbose=0).flatten()
        return predictions

    def predict_with_uncertainty(
        self, model_name: str, features: np.ndarray, n_samples: int = 100
    ) -> tuple:
        """Generate predictions with Monte Carlo dropout uncertainty."""
        import tensorflow as tf

        if model_name not in self.models:
            raise HTTPException(status_code=404, detail=f"Model not loaded: {model_name}")

        model = self.models[model_name]
        features = np.array(features, dtype=np.float32)
        if features.ndim == 2:
            features = features.reshape(1, *features.shape)

        # Monte Carlo dropout
        predictions = []
        for _ in range(n_samples):
            preds = model(features, training=True).numpy().flatten()
            predictions.append(preds)

        predictions = np.array(predictions)
        mean_pred = predictions.mean(axis=0)
        std_pred = predictions.std(axis=0)

        confidence_level = 0.95
        z_score = 1.96
        ci_lower = mean_pred - z_score * std_pred
        ci_upper = mean_pred + z_score * std_pred

        return mean_pred, ci_lower, ci_upper


def create_app(config: Optional[Config] = None) -> FastAPI:
    """Create and configure FastAPI application."""
    if config is None:
        config = Config()

    service = ModelService(config)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service.load_all_models()
        yield

    app = FastAPI(
        title="Stock Market Forecasting API",
        description="Enterprise deep learning stock price prediction service",
        version=config.get("project.version", "2.0.0"),
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    async def health():
        return HealthResponse(
            status="healthy",
            models_loaded=list(service.models.keys()),
            version=config.get("project.version", "2.0.0"),
        )

    @app.post("/predict", response_model=PredictionResponse)
    async def predict(request: PredictionRequest):
        start = time.time()

        features = np.array(request.features, dtype=np.float32)
        name = request.model_name.lower()

        if request.return_confidence:
            preds, ci_lower, ci_upper = service.predict_with_uncertainty(name, features)
            intervals = [{"lower": float(l), "upper": float(u)} for l, u in zip(ci_lower, ci_upper)]
            return PredictionResponse(
                predictions=[float(p) for p in preds],
                model_name=name,
                inference_time_ms=(time.time() - start) * 1000,
                confidence_intervals=intervals,
            )
        else:
            preds = service.predict(name, features)
            return PredictionResponse(
                predictions=[float(p) for p in preds],
                model_name=name,
                inference_time_ms=(time.time() - start) * 1000,
            )

    @app.get("/models")
    async def list_models():
        return {
            "loaded_models": list(service.models.keys()),
            "available_models": ["cnn", "rnn", "lstm", "bilstm", "gru", "gnn", "xgboost", "stacked"],
        }

    @app.post("/models/{model_name}/load")
    async def load_model_endpoint(model_name: str):
        success = service.load_model(model_name)
        if success:
            return {"status": "loaded", "model": model_name}
        raise HTTPException(status_code=404, detail=f"Could not load {model_name}")

    return app
