"""Model training orchestration module."""

import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from stock_forecast.src.models.base import BaseModel
from stock_forecast.src.models.factory import create_model
from stock_forecast.src.utils.config import Config
from stock_forecast.src.utils.io_utils import save_json, save_pickle
from stock_forecast.src.utils.logger import get_logger

logger = get_logger("training")


class ModelTrainer:
    """Orchestrates training of multiple models with consistent interface."""

    def __init__(self, config: Config):
        self.config = config
        self.results: Dict[str, Dict] = {}
        self.models: Dict[str, BaseModel] = {}

    def train_model(
        self,
        name: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        model_config: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """Train a single model."""
        logger.info(f"Training {name}...")
        start_time = time.time()

        if model_config is None:
            model_config = self.config.section("models").get(name.lower().replace("-", ""), {})

        model = create_model(name, model_config)
        input_shape = X_train.shape[1:]
        model.build(input_shape)

        history = model.train(X_train, y_train, X_val, y_val)
        train_time = time.time() - start_time

        # Store
        self.models[name] = model
        self.results[name] = {
            "train_time": train_time,
            "history": history,
        }

        logger.info(f"{name} trained in {train_time:.1f}s")
        return self.results[name]

    def train_all(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        model_names: Optional[List[str]] = None,
    ) -> Dict[str, Dict]:
        """Train all configured models."""
        if model_names is None:
            model_names = ["CNN", "RNN", "LSTM", "Bi-LSTM", "GRU", "GNN", "XGBoost"]

        logger.info(f"Training {len(model_names)} models...")
        for name in model_names:
            try:
                self.train_model(name, X_train, y_train, X_val, y_val)
            except Exception as e:
                logger.error(f"Failed to train {name}: {e}")
                self.results[name] = {"error": str(e)}

        return self.results

    def save_models(self, directory: str):
        """Save all trained models."""
        os.makedirs(directory, exist_ok=True)
        for name, model in self.models.items():
            try:
                ext = "json" if name.lower() == "xgboost" else "keras"
                path = os.path.join(directory, f"{name.lower().replace('-', '_')}_model.{ext}")
                model.save(path)
            except Exception as e:
                logger.error(f"Failed to save {name}: {e}")

    def save_results(self, path: str):
        """Save training results."""
        save_json(self.results, path)
