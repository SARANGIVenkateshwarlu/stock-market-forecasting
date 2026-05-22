"""Data cleaning and preprocessing module."""

from typing import Optional

import numpy as np
import pandas as pd

from stock_forecast.src.utils.logger import get_logger

logger = get_logger("pipeline.preprocessing")


class DataCleaner:
    """Handles data cleaning: missing values, outliers, deduplication."""

    def __init__(
        self,
        handle_missing: str = "ffill",
        outlier_method: str = "iqr",
        outlier_threshold: float = 3.0,
    ):
        self.handle_missing = handle_missing
        self.outlier_method = outlier_method
        self.outlier_threshold = outlier_threshold

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply full cleaning pipeline."""
        df = df.copy()
        initial_rows = len(df)

        # Remove duplicates
        df = df.drop_duplicates(subset=[c for c in df.columns if "date" in c.lower()], keep="first")
        dupes_removed = initial_rows - len(df)
        if dupes_removed > 0:
            logger.info(f"Removed {dupes_removed} duplicate rows")

        # Handle missing values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if self.handle_missing == "ffill":
            df[numeric_cols] = df[numeric_cols].ffill().bfill()
        elif self.handle_missing == "interpolate":
            df[numeric_cols] = df[numeric_cols].interpolate(method="linear").ffill().bfill()
        elif self.handle_missing == "drop":
            df = df.dropna(subset=numeric_cols)

        n_missing = df[numeric_cols].isna().sum().sum()
        if n_missing > 0:
            logger.warning(f"{n_missing} missing values remain after cleaning")
        else:
            logger.info("All missing values handled")

        return df.reset_index(drop=True)

    def detect_outliers(self, df: pd.DataFrame, column: str = "close") -> pd.Series:
        """Detect outliers using IQR or Z-score method."""
        if self.outlier_method == "iqr":
            q1 = df[column].quantile(0.25)
            q3 = df[column].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            return (df[column] < lower) | (df[column] > upper)
        elif self.outlier_method == "zscore":
            z_scores = (df[column] - df[column].mean()) / df[column].std()
            return z_scores.abs() > self.outlier_threshold
        return pd.Series(False, index=df.index)
