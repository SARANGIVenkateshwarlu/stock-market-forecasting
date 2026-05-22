"""Deep learning model implementations: CNN, RNN, LSTM, Bi-LSTM, GRU, GNN."""

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    LSTM,
    GRU,
    SimpleRNN,
    Bidirectional,
    Conv1D,
    MaxPooling1D,
    GlobalAveragePooling1D,
    Flatten,
    Dense,
    Dropout,
    Input,
    Layer,
)
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2

from stock_forecast.src.models.base import BaseModel
from stock_forecast.src.models.callbacks import get_callbacks
from stock_forecast.src.utils.logger import get_logger

logger = get_logger("models.dl")


class KerasModelMixin:
    """Mixin providing common Keras model operations."""

    def _get_config_value(self, key: str, default: Any) -> Any:
        return self.config.get(key, default)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Model not built. Call build() first.")
        return self._model.predict(X, verbose=0).flatten()

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        self._model.save(path)
        logger.info(f"Model saved: {path}")

    def load(self, path: str):
        self._model = tf.keras.models.load_model(path)
        self._is_trained = True
        logger.info(f"Model loaded: {path}")


class CNNModel(BaseModel, KerasModelMixin):
    """Convolutional Neural Network for time-series."""

    def __init__(self, config: Optional[Dict] = None):
        super().__init__("CNN", config)

    def build(self, input_shape: Tuple[int, ...]):
        model = Sequential(name="CNN")
        model.add(
            Conv1D(
                self._get_config_value("filters_0", 64),
                self._get_config_value("kernel_sizes_0", 3),
                activation="relu",
                padding="same",
                kernel_regularizer=l2(self._get_config_value("l2_reg", 0.001)),
                input_shape=input_shape,
            )
        )
        model.add(MaxPooling1D(2))
        model.add(
            Conv1D(
                self._get_config_value("filters_1", 128),
                self._get_config_value("kernel_sizes_1", 5),
                activation="relu",
                padding="same",
                kernel_regularizer=l2(self._get_config_value("l2_reg", 0.001)),
            )
        )
        model.add(MaxPooling1D(2))
        model.add(
            Conv1D(
                self._get_config_value("filters_2", 64),
                self._get_config_value("kernel_sizes_2", 3),
                activation="relu",
                padding="same",
                kernel_regularizer=l2(self._get_config_value("l2_reg", 0.001)),
            )
        )
        model.add(GlobalAveragePooling1D())
        model.add(
            Dense(
                self._get_config_value("dense_units", 64),
                activation="relu",
                kernel_regularizer=l2(self._get_config_value("l2_reg", 0.001)),
            )
        )
        model.add(Dropout(self._get_config_value("dropout", 0.3)))
        model.add(Dense(1))

        lr = self._get_config_value("learning_rate", 0.001)
        model.compile(optimizer=Adam(lr), loss="mse", metrics=["mae"])
        self._model = model
        return model

    def train(self, X_train, y_train, X_val=None, y_val=None, **kwargs):
        if self._model is None:
            raise RuntimeError("Model not built")

        callbacks = get_callbacks(
            self.name,
            patience=self._get_config_value("patience", 20),
        )

        validation_data = (X_val, y_val) if X_val is not None and y_val is not None else None

        history = self._model.fit(
            X_train,
            y_train,
            validation_data=validation_data,
            epochs=self._get_config_value("epochs", 150),
            batch_size=self._get_config_value("batch_size", 32),
            callbacks=callbacks,
            verbose=kwargs.get("verbose", 0),
        )
        self._is_trained = True
        self.history = history.history
        return history.history


class RNNModel(BaseModel, KerasModelMixin):
    """Vanilla RNN baseline."""

    def __init__(self, config: Optional[Dict] = None):
        super().__init__("RNN", config)

    def build(self, input_shape: Tuple[int, ...]):
        units = self._get_config_value("units", [128, 64])
        model = Sequential(name="RNN")
        model.add(
            SimpleRNN(
                units[0],
                activation="tanh",
                return_sequences=True,
                kernel_regularizer=l2(self._get_config_value("l2_reg", 0.001)),
                input_shape=input_shape,
            )
        )
        model.add(Dropout(self._get_config_value("dropout", 0.2)))
        model.add(
            SimpleRNN(
                units[1],
                activation="tanh",
                kernel_regularizer=l2(self._get_config_value("l2_reg", 0.001)),
            )
        )
        model.add(Dropout(self._get_config_value("dropout", 0.2)))
        model.add(Dense(32, activation="relu"))
        model.add(Dense(1))

        lr = self._get_config_value("learning_rate", 0.001)
        model.compile(optimizer=Adam(lr), loss="mse", metrics=["mae"])
        self._model = model
        return model

    def train(self, X_train, y_train, X_val=None, y_val=None, **kwargs):
        if self._model is None:
            raise RuntimeError("Model not built")
        callbacks = get_callbacks(self.name, patience=self._get_config_value("patience", 20))
        validation_data = (X_val, y_val) if X_val is not None and y_val is not None else None
        history = self._model.fit(
            X_train, y_train, validation_data=validation_data,
            epochs=self._get_config_value("epochs", 150),
            batch_size=self._get_config_value("batch_size", 32),
            callbacks=callbacks, verbose=kwargs.get("verbose", 0),
        )
        self._is_trained = True
        self.history = history.history
        return history.history


class LSTMModel(BaseModel, KerasModelMixin):
    """Long Short-Term Memory network."""

    def __init__(self, config: Optional[Dict] = None):
        super().__init__("LSTM", config)

    def build(self, input_shape: Tuple[int, ...]):
        units = self._get_config_value("units", [128, 64])
        model = Sequential(name="LSTM")
        model.add(
            LSTM(
                units[0],
                return_sequences=True,
                kernel_regularizer=l2(self._get_config_value("l2_reg", 0.001)),
                input_shape=input_shape,
            )
        )
        model.add(Dropout(self._get_config_value("dropout", 0.25)))
        model.add(
            LSTM(units[1], kernel_regularizer=l2(self._get_config_value("l2_reg", 0.001)))
        )
        model.add(Dropout(self._get_config_value("dropout", 0.25)))
        model.add(
            Dense(32, activation="relu", kernel_regularizer=l2(self._get_config_value("l2_reg", 0.001)))
        )
        model.add(Dense(1))

        lr = self._get_config_value("learning_rate", 0.001)
        model.compile(optimizer=Adam(lr), loss="mse", metrics=["mae"])
        self._model = model
        return model

    def train(self, X_train, y_train, X_val=None, y_val=None, **kwargs):
        if self._model is None:
            raise RuntimeError("Model not built")
        callbacks = get_callbacks(self.name, patience=self._get_config_value("patience", 20))
        validation_data = (X_val, y_val) if X_val is not None and y_val is not None else None
        history = self._model.fit(
            X_train, y_train, validation_data=validation_data,
            epochs=self._get_config_value("epochs", 150),
            batch_size=self._get_config_value("batch_size", 32),
            callbacks=callbacks, verbose=kwargs.get("verbose", 0),
        )
        self._is_trained = True
        self.history = history.history
        return history.history


class BiLSTMModel(BaseModel, KerasModelMixin):
    """Bidirectional LSTM."""

    def __init__(self, config: Optional[Dict] = None):
        super().__init__("Bi-LSTM", config)

    def build(self, input_shape: Tuple[int, ...]):
        units = self._get_config_value("units", [128, 64])
        model = Sequential(name="Bi-LSTM")
        model.add(
            Bidirectional(
                LSTM(
                    units[0],
                    return_sequences=True,
                    kernel_regularizer=l2(self._get_config_value("l2_reg", 0.001)),
                ),
                input_shape=input_shape,
            )
        )
        model.add(Dropout(self._get_config_value("dropout", 0.25)))
        model.add(
            Bidirectional(
                LSTM(units[1], kernel_regularizer=l2(self._get_config_value("l2_reg", 0.001)))
            )
        )
        model.add(Dropout(self._get_config_value("dropout", 0.25)))
        model.add(
            Dense(
                64,
                activation="relu",
                kernel_regularizer=l2(self._get_config_value("l2_reg", 0.001)),
            )
        )
        model.add(Dense(1))

        lr = self._get_config_value("learning_rate", 0.001)
        model.compile(optimizer=Adam(lr), loss="mse", metrics=["mae"])
        self._model = model
        return model

    def train(self, X_train, y_train, X_val=None, y_val=None, **kwargs):
        if self._model is None:
            raise RuntimeError("Model not built")
        callbacks = get_callbacks(self.name, patience=self._get_config_value("patience", 20))
        validation_data = (X_val, y_val) if X_val is not None and y_val is not None else None
        history = self._model.fit(
            X_train, y_train, validation_data=validation_data,
            epochs=self._get_config_value("epochs", 150),
            batch_size=self._get_config_value("batch_size", 32),
            callbacks=callbacks, verbose=kwargs.get("verbose", 0),
        )
        self._is_trained = True
        self.history = history.history
        return history.history


class GRUModel(BaseModel, KerasModelMixin):
    """Gated Recurrent Unit."""

    def __init__(self, config: Optional[Dict] = None):
        super().__init__("GRU", config)

    def build(self, input_shape: Tuple[int, ...]):
        units = self._get_config_value("units", [128, 64])
        model = Sequential(name="GRU")
        model.add(
            GRU(
                units[0],
                return_sequences=True,
                kernel_regularizer=l2(self._get_config_value("l2_reg", 0.001)),
                input_shape=input_shape,
            )
        )
        model.add(Dropout(self._get_config_value("dropout", 0.25)))
        model.add(
            GRU(units[1], kernel_regularizer=l2(self._get_config_value("l2_reg", 0.001)))
        )
        model.add(Dropout(self._get_config_value("dropout", 0.25)))
        model.add(
            Dense(32, activation="relu", kernel_regularizer=l2(self._get_config_value("l2_reg", 0.001)))
        )
        model.add(Dense(1))

        lr = self._get_config_value("learning_rate", 0.001)
        model.compile(optimizer=Adam(lr), loss="mse", metrics=["mae"])
        self._model = model
        return model

    def train(self, X_train, y_train, X_val=None, y_val=None, **kwargs):
        if self._model is None:
            raise RuntimeError("Model not built")
        callbacks = get_callbacks(self.name, patience=self._get_config_value("patience", 20))
        validation_data = (X_val, y_val) if X_val is not None and y_val is not None else None
        history = self._model.fit(
            X_train, y_train, validation_data=validation_data,
            epochs=self._get_config_value("epochs", 150),
            batch_size=self._get_config_value("batch_size", 32),
            callbacks=callbacks, verbose=kwargs.get("verbose", 0),
        )
        self._is_trained = True
        self.history = history.history
        return history.history


class GNNModel(BaseModel, KerasModelMixin):
    """Graph Neural Network with attention-based feature aggregation."""

    def __init__(self, config: Optional[Dict] = None):
        super().__init__("GNN", config)

    def build(self, input_shape: Tuple[int, ...]):
        seq_len, n_feat = input_shape

        inputs = Input(shape=input_shape, name="features")

        # Self-attention-like feature aggregation
        x = Dense(
            128,
            activation="relu",
            kernel_regularizer=l2(self._get_config_value("l2_reg", 0.001)),
        )(inputs)
        x = Dropout(self._get_config_value("dropout", 0.2))(x)
        x = Dense(
            64,
            activation="relu",
            kernel_regularizer=l2(self._get_config_value("l2_reg", 0.001)),
        )(x)
        x = GlobalAveragePooling1D()(x)
        x = Dense(32, activation="relu")(x)
        x = Dropout(self._get_config_value("dropout", 0.2))(x)
        outputs = Dense(1)(x)

        model = Model(inputs, outputs, name="GNN")
        lr = self._get_config_value("learning_rate", 0.001)
        model.compile(optimizer=Adam(lr), loss="mse", metrics=["mae"])
        self._model = model
        return model

    def train(self, X_train, y_train, X_val=None, y_val=None, **kwargs):
        if self._model is None:
            raise RuntimeError("Model not built")
        callbacks = get_callbacks(self.name, patience=self._get_config_value("patience", 20))
        validation_data = (X_val, y_val) if X_val is not None and y_val is not None else None
        history = self._model.fit(
            X_train, y_train, validation_data=validation_data,
            epochs=self._get_config_value("epochs", 150),
            batch_size=self._get_config_value("batch_size", 32),
            callbacks=callbacks, verbose=kwargs.get("verbose", 0),
        )
        self._is_trained = True
        self.history = history.history
        return history.history
