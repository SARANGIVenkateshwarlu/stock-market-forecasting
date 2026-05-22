"""Stacked ensemble with meta-learner."""

import time
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit

from stock_forecast.src.models.base import BaseModel
from stock_forecast.src.models.factory import create_model
from stock_forecast.src.utils.config import Config
from stock_forecast.src.utils.io_utils import save_pickle
from stock_forecast.src.utils.logger import get_logger

logger = get_logger("ensemble")


class StackedEnsemble(BaseModel):
    """Stacked ensemble combining predictions from multiple base models."""

    def __init__(self, config: Config, meta_learner: str = "ridge", meta_alpha: float = 1.0):
        super().__init__("StackedEnsemble")
        self.config = config
        self.meta_learner_type = meta_learner
        self.meta_alpha = meta_alpha
        self.meta_learner = None
        self.base_models: Dict[str, BaseModel] = {}
        self.cv_folds = config.get("ensemble.cv_folds", 3)
        self.include_models = config.get(
            "ensemble.include_models",
            ["cnn", "lstm", "bilstm", "gru", "gnn", "xgboost"],
        )

    def build(self, input_shape=None):
        """Build meta-learner (no base models to build here)."""
        if self.meta_learner_type == "ridge":
            self.meta_learner = Ridge(alpha=self.meta_alpha)
        else:
            raise ValueError(f"Unsupported meta-learner: {self.meta_learner_type}")
        self._model = self.meta_learner
        return self.meta_learner

    def _flatten_if_needed(self, model_name: str, X: np.ndarray) -> np.ndarray:
        """XGBoost needs flattened input."""
        if model_name.lower() == "xgboost" and X.ndim == 3:
            return X.reshape(X.shape[0], -1)
        return X

    def _get_oof_predictions(
        self,
        model_name: str,
        X: np.ndarray,
        y: np.ndarray,
        X_test: np.ndarray,
    ) -> tuple:
        """Generate out-of-fold predictions using time series cross-validation."""
        n = len(X)
        oof_preds = np.zeros(n)

        # Time series CV
        fold_size = n // (self.cv_folds + 1)

        for fold in range(self.cv_folds):
            train_end = fold_size * (fold + 1)
            val_start = train_end
            val_end = min(train_end + fold_size, n)

            if val_end <= val_start + 10:
                continue

            X_tr, y_tr = X[:train_end], y[:train_end]
            X_val = X[val_start:val_end]

            model_config = self.config.section("models").get(model_name, {})
            model = create_model(model_name, model_config)
            model.build(X_tr.shape[1:])
            model.train(X_tr, y_tr, verbose=0)
            oof_preds[val_start:val_end] = model.predict(
                self._flatten_if_needed(model_name, X_val)
            )

        # Final model on full training data
        final_model = create_model(model_name, model_config)
        final_model.build(X.shape[1:])
        final_model.train(X, y, verbose=0)
        test_preds = final_model.predict(
            self._flatten_if_needed(model_name, X_test)
        )

        self.base_models[model_name] = final_model
        return oof_preds, test_preds

    def train(self, X_train, y_train, X_val=None, y_val=None, **kwargs):
        """Train stacked ensemble."""
        if X_val is None:
            raise ValueError("XGBoost and ensemble require validation/test data")

        logger.info(f"Building stacked ensemble with {len(self.include_models)} models...")
        start = time.time()

        # Build meta-learner
        self.build()

        # Collect meta-features
        meta_train = []
        meta_test = []

        for name in self.include_models:
            try:
                logger.info(f"  Generating OOF predictions for {name}...")
                oof, test_p = self._get_oof_predictions(name, X_train, y_train, X_val)
                meta_train.append(oof)
                meta_test.append(test_p)
            except Exception as e:
                logger.error(f"    Failed: {e}")

        if not meta_train:
            raise RuntimeError("No base models succeeded")

        meta_X = np.column_stack(meta_train)
        meta_X_test = np.column_stack(meta_test)

        # Train meta-learner
        self.meta_learner.fit(meta_X, y_train)
        self._is_trained = True

        train_time = time.time() - start
        logger.info(f"Ensemble trained in {train_time:.1f}s")

        return {
            "weights": dict(zip(self.include_models, self.meta_learner.coef_)),
            "train_time": train_time,
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate predictions using base models and meta-learner."""
        if not self._is_trained:
            raise RuntimeError("Ensemble not trained")

        meta_features = []
        for name in self.include_models:
            if name in self.base_models:
                preds = self.base_models[name].predict(
                    self._flatten_if_needed(name, X)
                )
                meta_features.append(preds)

        meta_X = np.column_stack(meta_features)
        return self.meta_learner.predict(meta_X)

    def save(self, path: str):
        """Save ensemble artifacts."""
        import os
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        save_pickle(
            {
                "meta_learner": self.meta_learner,
                "base_model_names": list(self.base_models.keys()),
                "weights": self.meta_learner.coef_.tolist() if hasattr(self.meta_learner, "coef_") else [],
            },
            path,
        )

    def load(self, path: str):
        """Load ensemble artifacts."""
        from stock_forecast.src.utils.io_utils import load_pickle
        data = load_pickle(path)
        self.meta_learner = data["meta_learner"]
        self._model = self.meta_learner
        self._is_trained = True
