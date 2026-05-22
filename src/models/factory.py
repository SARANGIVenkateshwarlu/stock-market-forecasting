"""Model factory for creating model instances from configuration."""

from typing import Dict, Optional

from stock_forecast.src.models.base import BaseModel
from stock_forecast.src.models.dl_models import (
    BiLSTMModel,
    CNNModel,
    GRUModel,
    GNNModel,
    LSTMModel,
    RNNModel,
)
from stock_forecast.src.models.xgboost_model import XGBoostModel

MODEL_REGISTRY = {
    "cnn": CNNModel,
    "rnn": RNNModel,
    "lstm": LSTMModel,
    "bilstm": BiLSTMModel,
    "gru": GRUModel,
    "gnn": GNNModel,
    "xgboost": XGBoostModel,
}


def create_model(name: str, config: Optional[Dict] = None) -> BaseModel:
    """Factory function to create a model instance by name."""
    name_lower = name.lower().replace("-", "").replace("_", "")
    mapping = {
        "cnn": "cnn",
        "rnn": "rnn",
        "lstm": "lstm",
        "bilstm": "bilstm",
        "bilistm": "bilstm",
        "gru": "gru",
        "gnn": "gnn",
        "xgboost": "xgboost",
        "xgb": "xgboost",
    }
    key = mapping.get(name_lower)
    if key is None or key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model: {name}. Available: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[key](config)


def list_models() -> Dict[str, str]:
    """List all available models with descriptions."""
    return {
        "cnn": "Convolutional Neural Network",
        "rnn": "Vanilla Recurrent Neural Network",
        "lstm": "Long Short-Term Memory",
        "bilstm": "Bidirectional LSTM",
        "gru": "Gated Recurrent Unit",
        "gnn": "Graph Neural Network",
        "xgboost": "XGBoost Gradient Boosting",
    }
