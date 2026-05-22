"""XGBoost gradient boosting model implementation."""

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
import xgboost as xgb

from stock_forecast.src.models.base import BaseModel
from stock_forecast.src.utils.logger import get_logger

logger = get_logger("models.xgboost")


class XGBoostModel(BaseModel):
    """XGBoost regressor as structured baseline."""

    def __init__(self, config: Optional[Dict] = None):
        super().__init__("XGBoost", config)

    def build(self, input_shape: Tuple[int, ...] = None):
        self._model = xgb.XGBRegressor(
            n_estimators=self.config.get("n_estimators", 500),
            max_depth=self.config.get("max_depth", 6),
            learning_rate=self.config.get("learning_rate", 0.05),
            subsample=self.config.get("subsample", 0.8),
            colsample_bytree=self.config.get("colsample_bytree", 0.8),
            reg_alpha=self.config.get("reg_alpha", 0.1),
            reg_lambda=self.config.get("reg_lambda", 1.0),
            early_stopping_rounds=self.config.get("early_stopping_rounds", 20),
            n_jobs=self.config.get("n_jobs", -1),
            random_state=self.config.get("random_state", 42),
        )
        return self._model

    def _flatten(self, X: np.ndarray) -> np.ndarray:
        """Flatten sequences for tree-based model."""
        if X.ndim == 3:
            return X.reshape(X.shape[0], -1)
        return X

    def train(self, X_train, y_train, X_val=None, y_val=None, **kwargs):
        if self._model is None:
            self.build()

        X_train_flat = self._flatten(X_train)

        fit_kwargs = {"verbose": False}
        if X_val is not None and y_val is not None:
            fit_kwargs["eval_set"] = [(self._flatten(X_val), y_val)]

        self._model.fit(X_train_flat, y_train, **fit_kwargs)
        self._is_trained = True

        history = {"best_iteration": getattr(self._model, "best_iteration", self.config.get("n_estimators", 500))}
        self.history = history
        return history

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Model not built")
        return self._model.predict(self._flatten(X))

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        self._model.save_model(path)
        logger.info(f"XGBoost model saved: {path}")

    def load(self, path: str):
        self._model = xgb.Booster()
        self._model.load_model(path)
        self._is_trained = True
        logger.info(f"XGBoost model loaded: {path}")

    def feature_importance(self) -> Dict[str, float]:
        """Return feature importance scores."""
        if self._model is None:
            raise RuntimeError("Model not trained")
        importance = self._model.feature_importances_
        return {f"feature_{i}": float(v) for i, v in enumerate(importance)}
