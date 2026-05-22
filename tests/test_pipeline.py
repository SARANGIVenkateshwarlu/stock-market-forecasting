"""Tests for data pipeline modules."""

import numpy as np
import pandas as pd
import pytest

from stock_forecast.src.pipeline.ingestion import DataIngestor, DataIngestionError
from stock_forecast.src.pipeline.preprocessing import DataCleaner
from stock_forecast.src.pipeline.features import FeatureEngineer
from stock_forecast.src.pipeline.scaling import SequenceScaler, TemporalSplitter


class TestDataIngestion:
    """Test data ingestion module."""

    def test_load_sample_data(self, tmp_path):
        """Test loading a valid CSV file."""
        df_sample = pd.DataFrame({
            "date": pd.date_range("2020-01-01", periods=100, freq="B"),
            "open": np.random.uniform(100, 200, 100),
            "high": np.random.uniform(100, 200, 100),
            "low": np.random.uniform(100, 200, 100),
            "close": np.random.uniform(100, 200, 100),
            "volume": np.random.randint(1000000, 10000000, 100),
        })
        df_sample["high"] = np.maximum(df_sample[["open", "high", "low", "close"]].max(axis=1), df_sample["high"])
        df_sample["low"] = np.minimum(df_sample[["open", "high", "low", "close"]].min(axis=1), df_sample["low"])

        csv_path = tmp_path / "test_data.csv"
        df_sample.to_csv(csv_path, index=False)

        ingestor = DataIngestor(str(csv_path))
        df = ingestor.load()
        assert len(df) == 100
        assert all(c in df.columns for c in ["open", "high", "low", "close", "volume"])

    def test_validation(self, tmp_path):
        """Test data validation."""
        df_sample = pd.DataFrame({
            "date": pd.date_range("2020-01-01", periods=300, freq="B"),
            "open": np.random.uniform(100, 200, 300),
            "high": np.random.uniform(100, 200, 300),
            "low": np.random.uniform(100, 200, 300),
            "close": np.random.uniform(100, 200, 300),
            "volume": np.random.randint(1000000, 10000000, 300),
        })
        df_sample["high"] = np.maximum(df_sample[["open", "high", "low", "close"]].max(axis=1), df_sample["high"])
        df_sample["low"] = np.minimum(df_sample[["open", "high", "low", "close"]].min(axis=1), df_sample["low"])

        csv_path = tmp_path / "test_data.csv"
        df_sample.to_csv(csv_path, index=False)

        ingestor = DataIngestor(str(csv_path))
        df = ingestor.load()
        passed, issues = ingestor.validate(df)
        assert passed
        assert len(issues) == 0


class TestFeatureEngineer:
    """Test feature engineering."""

    def test_feature_creation(self):
        """Test that all features are created."""
        df = pd.DataFrame({
            "open": np.random.uniform(100, 200, 300),
            "high": np.random.uniform(100, 200, 300),
            "low": np.random.uniform(100, 200, 300),
            "close": np.random.uniform(100, 200, 300),
            "volume": np.random.randint(1000000, 10000000, 300),
        })
        df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
        df["low"] = df[["open", "high", "low", "close"]].min(axis=1)

        engineer = FeatureEngineer()
        df_feat = engineer.transform(df)
        feature_cols = engineer.feature_columns(df_feat)

        assert len(feature_cols) >= 10
        assert "rsi" in feature_cols
        assert "macd" in feature_cols
        assert "ma_10" in feature_cols

    def test_sequence_creation(self):
        """Test sliding window sequences."""
        df = pd.DataFrame({
            "open": np.random.uniform(100, 200, 300),
            "high": np.random.uniform(100, 200, 300),
            "low": np.random.uniform(100, 200, 300),
            "close": np.random.uniform(100, 200, 300),
            "volume": np.random.randint(1000000, 10000000, 300),
        })
        df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
        df["low"] = df[["open", "high", "low", "close"]].min(axis=1)

        engineer = FeatureEngineer()
        df_feat = engineer.transform(df)
        feature_cols = engineer.feature_columns(df_feat)
        seq_data = engineer.create_sequences(df_feat, feature_cols, seq_length=60)

        assert seq_data["X"].shape[0] > 0
        assert seq_data["X"].shape[1] == 60
        assert seq_data["X"].shape[2] == len(feature_cols)
        assert len(seq_data["y"]) == seq_data["X"].shape[0]
