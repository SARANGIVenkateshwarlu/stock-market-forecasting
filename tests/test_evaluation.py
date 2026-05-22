"""Tests for evaluation module."""

import numpy as np
import pytest

from stock_forecast.src.evaluation.evaluator import (
    DriftDetector,
    Evaluator,
    MetricsCalculator,
    RegimeDetector,
    RiskAnalyzer,
)


class TestMetricsCalculator:
    """Test metrics calculation."""

    def test_perfect_prediction(self):
        """Test metrics with perfect predictions."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        metrics = MetricsCalculator.calculate(y_true, y_pred)
        assert metrics["mse"] == pytest.approx(0.0, abs=1e-6)
        assert metrics["rmse"] == pytest.approx(0.0, abs=1e-6)
        assert metrics["mae"] == pytest.approx(0.0, abs=1e-6)
        assert metrics["r2"] == pytest.approx(1.0, abs=1e-6)

    def test_directional_accuracy(self):
        """Test directional accuracy."""
        y_true = np.array([1.0, 2.0, 1.0, 2.0, 1.0])
        y_pred = np.array([1.0, 2.0, 1.5, 2.5, 0.5])
        metrics = MetricsCalculator.calculate(y_true, y_pred)
        assert metrics["directional_accuracy"] == 100.0


class TestRegimeDetector:
    """Test regime detection."""

    def test_bull_detection(self):
        """Test bull market detection."""
        prices = np.cumsum(np.random.randn(100) * 0.5 + 0.2) + 100
        regimes = RegimeDetector.detect(prices)
        assert len(regimes) == len(prices)
        assert all(r in ["bull", "bear", "sideways", "unknown"] for r in regimes)


class TestDriftDetector:
    """Test drift detection."""

    def test_no_drift(self):
        """Test with identical distributions."""
        ref = np.random.randn(1000)
        cur = np.random.randn(1000)
        drift, p_val = DriftDetector.kolmogorov_smirnov(ref, cur)
        assert not drift

    def test_drift_detected(self):
        """Test with shifted distribution."""
        ref = np.random.randn(1000)
        cur = np.random.randn(1000) + 5
        drift, p_val = DriftDetector.kolmogorov_smirnov(ref, cur)
        assert drift
