"""Tests for model architectures."""

import numpy as np
import pytest

from stock_forecast.src.models.factory import create_model, list_models


class TestModelFactory:
    """Test model factory and architectures."""

    @pytest.fixture
    def sample_data(self):
        """Generate sample sequence data."""
        np.random.seed(42)
        X_train = np.random.randn(100, 60, 12).astype(np.float32)
        y_train = np.random.randn(100).astype(np.float32)
        X_val = np.random.randn(20, 60, 12).astype(np.float32)
        y_val = np.random.randn(20).astype(np.float32)
        return X_train, y_train, X_val, y_val

    def test_list_models(self):
        """Test model registry listing."""
        models = list_models()
        assert len(models) == 7
        assert "lstm" in models
        assert "bilstm" in models

    def test_create_cnn(self, sample_data):
        """Test CNN creation and training."""
        X_train, y_train, X_val, y_val = sample_data
        model = create_model("cnn")
        model.build(X_train.shape[1:])
        history = model.train(X_train[:20], y_train[:20], X_val[:10], y_val[:10])
        assert model.is_trained
        preds = model.predict(X_val[:5])
        assert len(preds) == 5

    def test_create_lstm(self, sample_data):
        """Test LSTM creation and training."""
        X_train, y_train, X_val, y_val = sample_data
        model = create_model("lstm")
        model.build(X_train.shape[1:])
        history = model.train(X_train[:20], y_train[:20], X_val[:10], y_val[:10])
        assert model.is_trained
        preds = model.predict(X_val[:5])
        assert len(preds) == 5

    def test_create_bilstm(self, sample_data):
        """Test Bi-LSTM creation."""
        X_train, y_train, X_val, y_val = sample_data
        model = create_model("bilstm")
        model.build(X_train.shape[1:])
        assert model._model is not None

    def test_create_xgboost(self, sample_data):
        """Test XGBoost creation and training."""
        X_train, y_train, X_val, y_val = sample_data
        model = create_model("xgboost")
        model.build()
        history = model.train(X_train[:50], y_train[:50], X_val[:10], y_val[:10])
        assert model.is_trained
        preds = model.predict(X_val[:5])
        assert len(preds) == 5
