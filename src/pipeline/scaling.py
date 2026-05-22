"""Data scaling and train/test splitting with temporal awareness."""

from typing import Dict, Tuple

import numpy as np
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from stock_forecast.src.utils.logger import get_logger
from stock_forecast.src.utils.io_utils import save_pickle

logger = get_logger("pipeline.scaling")


SCALERS = {
    "robust": RobustScaler,
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
}


class TemporalSplitter:
    """Time-series aware data splitting to prevent data leakage."""

    def __init__(
        self,
        train_ratio: float = 0.65,
        val_ratio: float = 0.15,
        test_ratio: float = 0.20,
    ):
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio

    def split(self, X: np.ndarray, y: np.ndarray) -> Dict[str, np.ndarray]:
        """Split data temporally."""
        n = len(X)
        train_end = int(n * self.train_ratio)
        val_end = train_end + int(n * self.val_ratio)

        splits = {
            "X_train": X[:train_end],
            "y_train": y[:train_end],
            "X_val": X[train_end:val_end],
            "y_val": y[train_end:val_end],
            "X_test": X[val_end:],
            "y_test": y[val_end:],
        }

        logger.info(
            f"Temporal split: train={len(splits['X_train'])}, "
            f"val={len(splits['X_val'])}, test={len(splits['X_test'])}"
        )
        return splits

    def walk_forward_split(
        self, X: np.ndarray, y: np.ndarray, n_splits: int = 5
    ):
        """Generate walk-forward validation splits."""
        from sklearn.model_selection import TimeSeriesSplit

        tscv = TimeSeriesSplit(n_splits=n_splits)
        for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
            yield fold, X[train_idx], y[train_idx], X[test_idx], y[test_idx]


class SequenceScaler:
    """Scale sequences while preserving temporal structure."""

    def __init__(self, scaler_type: str = "robust"):
        if scaler_type not in SCALERS:
            raise ValueError(f"Unknown scaler: {scaler_type}. Use: {list(SCALERS.keys())}")
        self.scaler_X = SCALERS[scaler_type]()
        self.scaler_y = SCALERS[scaler_type]()
        self._scaler_type = scaler_type

    def fit_transform(self, splits: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Fit scalers on training data and transform all splits."""
        # Reshape for 2D scaling
        n_features = splits["X_train"].shape[2]

        X_train_2d = splits["X_train"].reshape(-1, n_features)
        X_val_2d = splits["X_val"].reshape(-1, n_features)
        X_test_2d = splits["X_test"].reshape(-1, n_features)

        X_train_scaled = self.scaler_X.fit_transform(X_train_2d).reshape(splits["X_train"].shape)
        X_val_scaled = self.scaler_X.transform(X_val_2d).reshape(splits["X_val"].shape)
        X_test_scaled = self.scaler_X.transform(X_test_2d).reshape(splits["X_test"].shape)

        y_train_scaled = self.scaler_y.fit_transform(splits["y_train"].reshape(-1, 1)).flatten()
        y_val_scaled = self.scaler_y.transform(splits["y_val"].reshape(-1, 1)).flatten()
        y_test_scaled = self.scaler_y.transform(splits["y_test"].reshape(-1, 1)).flatten()

        logger.info(f"Scaled features with {self._scaler_type} scaler")

        return {
            "X_train": X_train_scaled,
            "y_train": y_train_scaled,
            "X_val": X_val_scaled,
            "y_val": y_val_scaled,
            "X_test": X_test_scaled,
            "y_test": y_test_scaled,
        }

    def inverse_transform_y(self, y: np.ndarray) -> np.ndarray:
        """Inverse transform predictions back to original scale."""
        return self.scaler_y.inverse_transform(y.reshape(-1, 1)).flatten()

    def save(self, path: str):
        """Save scalers to disk."""
        save_pickle({"X": self.scaler_X, "y": self.scaler_y, "type": self._scaler_type}, path)
        logger.info(f"Scalers saved to {path}")
