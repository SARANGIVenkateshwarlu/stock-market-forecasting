"""Comprehensive evaluation module: metrics, risk, regime, drift."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from stock_forecast.src.utils.logger import get_logger

logger = get_logger("evaluation")


class MetricsCalculator:
    """Calculate all evaluation metrics."""

    METRICS = ["mse", "rmse", "mae", "r2", "mape", "directional_accuracy"]

    @staticmethod
    def calculate(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate all metrics."""
        mse = float(mean_squared_error(y_true, y_pred))
        rmse = float(np.sqrt(mse))
        mae = float(mean_absolute_error(y_true, y_pred))
        r2 = float(r2_score(y_true, y_pred))
        mape = float(np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100)

        # Directional accuracy
        if len(y_true) > 1 and len(y_pred) > 1:
            actual_dir = np.diff(y_true) > 0
            pred_dir = np.diff(y_pred) > 0
            dir_acc = float(np.mean(actual_dir == pred_dir) * 100)
        else:
            dir_acc = 0.0

        return {
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "mape": mape,
            "directional_accuracy": dir_acc,
        }

    @staticmethod
    def to_table(results: Dict[str, Dict]) -> pd.DataFrame:
        """Convert results dict to comparison DataFrame."""
        table_data = []
        for model_name, metrics in results.items():
            row = {"Model": model_name}
            for metric in MetricsCalculator.METRICS:
                row[metric.upper()] = metrics.get(metric, np.nan)
            table_data.append(row)
        return pd.DataFrame(table_data)


class RiskAnalyzer:
    """Calculate risk-adjusted performance metrics."""

    @staticmethod
    def calculate(
        predictions: np.ndarray,
        actual_prices: np.ndarray,
        risk_free_rate: float = 0.02,
    ) -> Dict[str, float]:
        """Calculate risk metrics."""
        # Strategy returns
        signal = np.diff(predictions) > 0
        returns = np.diff(actual_prices) / (actual_prices[:-1] + 1e-8)
        strategy_returns = np.where(signal, returns, -returns)

        # Sharpe ratio
        excess = strategy_returns - risk_free_rate / 252
        sharpe = float(np.sqrt(252) * np.mean(excess) / (np.std(excess) + 1e-8))

        # Maximum drawdown
        cum = np.cumprod(1 + strategy_returns)
        peak = np.maximum.accumulate(cum)
        drawdown = (cum - peak) / peak
        max_dd = float(drawdown.min() * 100)

        # Win rate
        win_rate = float(np.mean(strategy_returns > 0) * 100)

        # Volatility (annualized)
        volatility = float(np.std(strategy_returns) * np.sqrt(252) * 100)

        return {
            "sharpe_ratio": sharpe,
            "max_drawdown_pct": max_dd,
            "win_rate_pct": win_rate,
            "volatility_ann_pct": volatility,
        }


class RegimeDetector:
    """Detect market regimes for regime-aware evaluation."""

    @staticmethod
    def detect(
        prices: np.ndarray,
        short_window: int = 20,
        long_window: int = 50,
    ) -> np.ndarray:
        """Detect bull/bear/sideways regimes."""
        prices_series = pd.Series(prices)
        ma_short = prices_series.rolling(short_window).mean()
        ma_long = prices_series.rolling(long_window).mean()

        regimes = []
        for i in range(len(prices)):
            if pd.isna(ma_short.iloc[i]) or pd.isna(ma_long.iloc[i]):
                regimes.append("unknown")
            elif ma_short.iloc[i] > ma_long.iloc[i] * 1.02:
                regimes.append("bull")
            elif ma_short.iloc[i] < ma_long.iloc[i] * 0.98:
                regimes.append("bear")
            else:
                regimes.append("sideways")

        return np.array(regimes)

    @staticmethod
    def regime_aware_metrics(
        y_true: np.ndarray, y_pred: np.ndarray, regimes: np.ndarray
    ) -> Dict[str, Dict]:
        """Calculate metrics per regime."""
        results = {}
        for regime in ["bull", "bear", "sideways"]:
            mask = regimes == regime
            if mask.sum() > 5:
                results[regime] = MetricsCalculator.calculate(y_true[mask], y_pred[mask])
        return results


class DriftDetector:
    """Simple drift detection using statistical tests."""

    @staticmethod
    def kolmogorov_smirnov(
        reference: np.ndarray, current: np.ndarray, threshold: float = 0.05
    ) -> Tuple[bool, float]:
        """KS test for distribution drift."""
        try:
            from scipy import stats
            statistic, p_value = stats.ks_2samp(reference, current)
            drift_detected = p_value < threshold
            return drift_detected, float(p_value)
        except ImportError:
            # Fallback: compare means
            mean_diff = abs(np.mean(reference) - np.mean(current))
            std_ref = np.std(reference) + 1e-8
            z_score = mean_diff / std_ref
            return z_score > 2.0, float(z_score)

    @staticmethod
    def population_stability_index(
        reference: np.ndarray, current: np.ndarray, bins: int = 10
    ) -> Tuple[bool, float]:
        """Calculate Population Stability Index."""
        ref_hist, bin_edges = np.histogram(reference, bins=bins)
        cur_hist, _ = np.histogram(current, bins=bin_edges)

        ref_pct = ref_hist / (ref_hist.sum() + 1e-8)
        cur_pct = cur_hist / (cur_hist.sum() + 1e-8)

        psi = np.sum((ref_pct - cur_pct) * np.log((ref_pct + 1e-8) / (cur_pct + 1e-8)))
        drift_detected = psi > 0.25  # Industry standard threshold
        return drift_detected, float(psi)


class Evaluator:
    """Main evaluation orchestrator."""

    def __init__(self, config=None):
        self.config = config
        self.metrics_calc = MetricsCalculator()
        self.risk_analyzer = RiskAnalyzer()
        self.regime_detector = RegimeDetector()
        self.drift_detector = DriftDetector()

    def evaluate_model(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str = "",
        prices: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Full evaluation of a single model."""
        results = {
            "model": model_name,
            "metrics": self.metrics_calc.calculate(y_true, y_pred),
        }

        # Risk metrics
        if prices is not None and len(prices) > 1:
            results["risk"] = self.risk_analyzer.calculate(y_pred, prices)

        # Regime-aware
        if prices is not None and len(prices) > 50:
            regimes = self.regime_detector.detect(prices)
            results["regime_metrics"] = self.regime_detector.regime_aware_metrics(
                y_true, y_pred, regimes
            )

        # Drift detection (predictions vs actual)
        if len(y_true) > 30 and len(y_pred) > 30:
            mid = len(y_true) // 2
            drift, p_val = self.drift_detector.kolmogorov_smirnov(
                y_true[:mid], y_true[mid:]
            )
            results["drift"] = {"detected": drift, "p_value": p_val}

        return results

    def evaluate_all(
        self,
        y_true: np.ndarray,
        predictions: Dict[str, np.ndarray],
        prices: Optional[np.ndarray] = None,
    ) -> Dict[str, Dict]:
        """Evaluate all models."""
        all_results = {}
        for name, preds in predictions.items():
            try:
                all_results[name] = self.evaluate_model(y_true, preds, name, prices)
            except Exception as e:
                logger.error(f"Evaluation failed for {name}: {e}")
                all_results[name] = {"error": str(e)}
        return all_results

    def generate_report(self, results: Dict[str, Dict], output_path: str):
        """Generate JSON evaluation report."""
        from stock_forecast.src.utils.io_utils import save_json
        save_json(results, output_path)
        logger.info(f"Evaluation report saved: {output_path}")
