"""Data ingestion module for loading and validating raw data."""

import os
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

from stock_forecast.src.utils.logger import get_logger

logger = get_logger("pipeline.ingestion")


class DataIngestionError(Exception):
    """Raised when data ingestion fails validation."""
    pass


class DataIngestor:
    """Handles loading and initial validation of stock market data."""

    REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]
    OPTIONAL_COLUMNS = ["adj_close", "adj_high", "adj_low", "adj_open", "adj_volume"]

    def __init__(
        self,
        filepath: str,
        date_column: str = "date",
        target_column: str = "close",
        symbol_column: Optional[str] = None,
    ):
        self.filepath = filepath
        self.date_column = date_column
        self.target_column = target_column
        self.symbol_column = symbol_column
        self._data: Optional[pd.DataFrame] = None

    def load(self) -> pd.DataFrame:
        """Load CSV, parse dates, and return validated DataFrame."""
        if not os.path.exists(self.filepath):
            raise DataIngestionError(f"File not found: {self.filepath}")

        df = pd.read_csv(self.filepath)
        logger.info(f"Loaded raw data: {len(df)} rows, {len(df.columns)} columns")

        # Standardize column names
        df.columns = df.columns.str.lower().str.strip()

        # Detect and parse date column
        date_cols = [c for c in df.columns if self.date_column in c]
        if date_cols:
            df[date_cols[0]] = pd.to_datetime(df[date_cols[0]], utc=True)
            df = df.sort_values(date_cols[0]).reset_index(drop=True)
            self.date_column = date_cols[0]

        # Validate required columns
        missing = [c for c in self.REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise DataIngestionError(f"Missing required columns: {missing}")

        # Convert to numeric
        for col in self.REQUIRED_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        self._data = df
        logger.info(f"Data validated: {len(df)} rows from {df[self.date_column].min()} to {df[self.date_column].max()}")
        return df

    def validate(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """Run comprehensive validation checks. Returns (passed, issues)."""
        issues = []

        # Check for negative prices
        for col in ["open", "high", "low", "close"]:
            if (df[col] <= 0).any():
                issues.append(f"Negative/zero values in {col}")

        # Check for NaN in critical columns
        for col in self.REQUIRED_COLUMNS:
            if df[col].isna().any():
                n_nan = df[col].isna().sum()
                issues.append(f"{n_nan} NaN values in {col}")

        # Check for price consistency (low <= close <= high)
        invalid = ((df["low"] > df["close"]) | (df["close"] > df["high"])).sum()
        if invalid > 0:
            issues.append(f"{invalid} rows with price inconsistency (low <= close <= high violated)")

        # Check for gaps in trading days
        if self.date_column in df.columns:
            business_days = pd.date_range(df[self.date_column].min(), df[self.date_column].max(), freq="B")
            actual_days = pd.to_datetime(df[self.date_column]).dt.date
            missing_days = len(business_days) - len(actual_days.unique())
            if missing_days > 0:
                issues.append(f"{missing_days} missing trading days detected")

        # Check minimum data length
        if len(df) < 252:
            issues.append(f"Insufficient data: {len(df)} rows (minimum 252)")

        passed = len(issues) == 0
        if passed:
            logger.info("All validation checks passed")
        else:
            logger.warning(f"Validation found {len(issues)} issues")
            for issue in issues:
                logger.warning(f"  - {issue}")

        return passed, issues
