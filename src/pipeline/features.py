"""Technical indicator feature engineering module."""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from stock_forecast.src.utils.logger import get_logger

logger = get_logger("pipeline.features")


class FeatureEngineer:
    """Compute technical indicators and transform features for model input."""

    def __init__(
        self,
        ma_windows: List[int] = None,
        rsi_window: int = 14,
        macd_fast: int = 12,
        macd_slow: int = 26,
        macd_signal: int = 9,
        bb_window: int = 20,
        bb_num_std: float = 2.0,
        atr_window: int = 14,
        volume_ma_window: int = 20,
        compute_obv: bool = True,
    ):
        self.ma_windows = ma_windows or [10, 20, 50]
        self.rsi_window = rsi_window
        self.macd_fast = macd_fast
        self.macd_slow = macd_slow
        self.macd_signal = macd_signal
        self.bb_window = bb_window
        self.bb_num_std = bb_num_std
        self.atr_window = atr_window
        self.volume_ma_window = volume_ma_window
        self.compute_obv = compute_obv

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute all technical indicators."""
        data = df.copy()
        close = data["close"]
        high = data["high"]
        low = data["low"]
        volume = data["volume"]

        # Moving Averages
        for w in self.ma_windows:
            data[f"ma_{w}"] = close.rolling(w).mean()

        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)
        avg_gain = gain.rolling(self.rsi_window).mean()
        avg_loss = loss.rolling(self.rsi_window).mean()
        rs = avg_gain / avg_loss.replace(0, np.inf)
        data["rsi"] = 100 - (100 / (1 + rs))

        # MACD
        ema_fast = close.ewm(span=self.macd_fast, adjust=False).mean()
        ema_slow = close.ewm(span=self.macd_slow, adjust=False).mean()
        data["macd"] = ema_fast - ema_slow
        data["macd_signal"] = data["macd"].ewm(span=self.macd_signal, adjust=False).mean()

        # Bollinger Bands
        bb_ma = close.rolling(self.bb_window).mean()
        bb_std = close.rolling(self.bb_window).std()
        data["bb_upper"] = bb_ma + self.bb_num_std * bb_std
        data["bb_lower"] = bb_ma - self.bb_num_std * bb_std
        data["bb_width"] = (data["bb_upper"] - data["bb_lower"]) / bb_ma.replace(0, np.nan)
        data["bb_pct"] = (close - data["bb_lower"]) / (data["bb_upper"] - data["bb_lower"]).replace(0, np.nan)

        # ATR
        tr1 = high - low
        tr2 = (high - close.shift()).abs()
        tr3 = (low - close.shift()).abs()
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        data["atr"] = true_range.rolling(self.atr_window).mean()

        # Volume indicators
        vol_ma = volume.rolling(self.volume_ma_window).mean()
        data["volume_ratio"] = volume / vol_ma.replace(0, np.nan)

        # OBV
        if self.compute_obv:
            obv = [0]
            for i in range(1, len(close)):
                if close.iloc[i] > close.iloc[i - 1]:
                    obv.append(obv[-1] + volume.iloc[i])
                elif close.iloc[i] < close.iloc[i - 1]:
                    obv.append(obv[-1] - volume.iloc[i])
                else:
                    obv.append(obv[-1])
            data["obv"] = obv

        logger.info(f"Engineered {len(self.feature_columns(data))} features")
        return data

    def feature_columns(self, df: pd.DataFrame) -> List[str]:
        """Return list of feature column names."""
        base = ["close"]
        base += [f"ma_{w}" for w in self.ma_windows]
        base += ["rsi", "macd", "macd_signal", "bb_upper", "bb_lower", "bb_width", "bb_pct", "atr", "volume_ratio"]
        if self.compute_obv and "obv" in df.columns:
            base.append("obv")
        return [c for c in base if c in df.columns]

    def create_sequences(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str = "close",
        seq_length: int = 60,
    ) -> Dict[str, np.ndarray]:
        """Create sliding window sequences."""
        data = df[feature_cols].dropna()
        target = df.loc[data.index, target_col].values
        values = data.values

        X, y = [], []
        for i in range(seq_length, len(values)):
            X.append(values[i - seq_length : i])
            y.append(target[i])

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.float32)

        logger.info(f"Created sequences: X={X.shape}, y={y.shape}")
        return {"X": X, "y": y}

    def compute_feature_importance_from_correlation(self, df: pd.DataFrame, feature_cols: List[str], target_col: str = "close") -> pd.Series:
        """Compute feature importance based on correlation with target."""
        correlations = df[feature_cols + [target_col]].corr()[target_col].drop(target_col)
        return correlations.abs().sort_values(ascending=False)
