"""Abstract base class for all forecasting models."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

import numpy as np


class BaseModel(ABC):
    """Unified interface for all forecasting models."""

    def __init__(self, name: str, config: Optional[Dict] = None):
        self.name = name
        self.config = config or {}
        self._model: Optional[Any] = None
        self._is_trained = False
        self.history: Optional[Dict] = None

    @abstractmethod
    def build(self, input_shape: Tuple[int, ...]) -> Any:
        """Build and compile the model. Returns the compiled model."""
        pass

    @abstractmethod
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs,
    ) -> Dict:
        """Train the model. Returns training history."""
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate predictions."""
        pass

    @abstractmethod
    def save(self, path: str):
        """Save model to disk."""
        pass

    @abstractmethod
    def load(self, path: str):
        """Load model from disk."""
        pass

    @property
    def is_trained(self) -> bool:
        return self._is_trained

    def summary(self) -> str:
        """Return model summary string."""
        if self._model is None:
            return f"{self.name}: Not built yet"
        try:
            return self._model.summary()
        except Exception:
            return f"{self.name}: {type(self._model).__name__}"
