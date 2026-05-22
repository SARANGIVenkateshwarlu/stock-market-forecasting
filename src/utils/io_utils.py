"""I/O utilities for data persistence."""

import json
import pickle
from pathlib import Path
from typing import Any, Union

import joblib
import numpy as np
import pandas as pd


def save_json(data: Any, path: Union[str, Path], indent: int = 2):
    """Save data to JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    class_encoder = lambda o: float(o) if isinstance(o, (np.integer, np.floating)) else str(o)
    with open(path, "w") as f:
        json.dump(data, f, indent=indent, default=class_encoder)


def load_json(path: Union[str, Path]) -> Any:
    """Load data from JSON file."""
    with open(path, "r") as f:
        return json.load(f)


def save_pickle(data: Any, path: Union[str, Path]):
    """Save data with pickle."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(data, f)


def load_pickle(path: Union[str, Path]) -> Any:
    """Load data from pickle file."""
    with open(path, "rb") as f:
        return pickle.load(f)


def save_joblib(data: Any, path: Union[str, Path]):
    """Save data with joblib (efficient for numpy arrays)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(data, path)


def load_joblib(path: Union[str, Path]) -> Any:
    """Load data from joblib file."""
    return joblib.load(path)


def save_csv(df: pd.DataFrame, path: Union[str, Path], index: bool = False):
    """Save DataFrame to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)


def load_csv(path: Union[str, Path], **kwargs) -> pd.DataFrame:
    """Load DataFrame from CSV."""
    return pd.read_csv(path, **kwargs)
