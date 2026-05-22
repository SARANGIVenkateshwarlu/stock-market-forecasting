"""Hyperparameter optimization using Optuna."""

from typing import Any, Dict, Optional

import numpy as np
import optuna
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import Bidirectional, Dense, Dropout, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2

from stock_forecast.src.utils.config import Config
from stock_forecast.src.utils.logger import get_logger

logger = get_logger("optimization")

# Suppress verbose Optuna logging
optuna.logging.set_verbosity(optuna.logging.WARNING)


class HyperparameterOptimizer:
    """Bayesian hyperparameter optimization with Optuna."""

    def __init__(self, config: Config):
        self.config = config
        self.study_name = config.get("optimization.study_name", "optimization")
        self.direction = config.get("optimization.direction", "minimize")
        self.n_trials = config.get("optimization.n_trials", 50)
        self.timeout = config.get("optimization.timeout", 3600)

    def optimize_bilstm(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> Dict[str, Any]:
        """Optimize Bi-LSTM hyperparameters."""

        def objective(trial):
            tf.random.set_seed(42)

            units_1 = trial.suggest_int("units_1", 64, 256, step=32)
            units_2 = trial.suggest_int("units_2", 32, 128, step=16)
            dropout = trial.suggest_float("dropout", 0.1, 0.5, step=0.05)
            lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
            batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])

            model = Sequential([
                Bidirectional(
                    LSTM(units_1, return_sequences=True, kernel_regularizer=l2(1e-3)),
                    input_shape=X_train.shape[1:],
                ),
                Dropout(dropout),
                Bidirectional(LSTM(units_2, kernel_regularizer=l2(1e-3))),
                Dropout(dropout),
                Dense(32, activation="relu"),
                Dense(1),
            ])
            model.compile(optimizer=Adam(lr), loss="mse")

            callbacks = [
                EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=0),
                ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-7, verbose=0),
            ]

            history = model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=100,
                batch_size=batch_size,
                callbacks=callbacks,
                verbose=0,
            )
            return min(history.history["val_loss"])

        sampler = optuna.samplers.TPESampler(seed=42)
        study = optuna.create_study(
            direction=self.direction,
            study_name=self.study_name,
            sampler=sampler,
        )

        logger.info(f"Starting optimization: {self.n_trials} trials")
        study.optimize(objective, n_trials=self.n_trials, timeout=self.timeout, n_jobs=1)

        logger.info(f"Best val_loss: {study.best_value:.6f}")
        logger.info(f"Best params: {study.best_params}")

        return {
            "best_params": study.best_params,
            "best_value": study.best_value,
            "n_trials": len(study.trials),
            "study_name": self.study_name,
        }

    def optimize_gru(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> Dict[str, Any]:
        """Optimize GRU hyperparameters."""

        def objective(trial):
            tf.random.set_seed(42)

            units = trial.suggest_int("units", 64, 256, step=32)
            dropout = trial.suggest_float("dropout", 0.1, 0.5, step=0.05)
            lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
            batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])

            model = Sequential([
                tf.keras.layers.GRU(units, return_sequences=False, kernel_regularizer=l2(1e-3), input_shape=X_train.shape[1:]),
                Dropout(dropout),
                Dense(1),
            ])
            model.compile(optimizer=Adam(lr), loss="mse")

            callbacks = [
                EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=0),
            ]

            history = model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=80,
                batch_size=batch_size,
                callbacks=callbacks,
                verbose=0,
            )
            return min(history.history["val_loss"])

        sampler = optuna.samplers.TPESampler(seed=42)
        study = optuna.create_study(direction=self.direction, sampler=sampler)
        study.optimize(objective, n_trials=self.n_trials, timeout=self.timeout, n_jobs=1)

        return {
            "best_params": study.best_params,
            "best_value": study.best_value,
            "n_trials": len(study.trials),
        }
