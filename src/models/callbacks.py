"""Training callbacks factory."""

import os
from typing import List, Optional

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    TensorBoard,
)

from stock_forecast.src.utils.logger import get_logger

logger = get_logger("models.callbacks")


def get_callbacks(
    model_name: str,
    checkpoint_dir: str = "models/checkpoints",
    log_dir: str = "logs/tensorboard",
    patience: int = 20,
    reduce_lr_patience: int = 10,
    reduce_lr_factor: float = 0.5,
    min_lr: float = 1e-6,
    monitor: str = "val_loss",
    use_tensorboard: bool = False,
) -> List:
    """Create standard training callbacks."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    cb_list = [
        EarlyStopping(
            monitor=monitor,
            patience=patience,
            restore_best_weights=True,
            verbose=0,
        ),
        ReduceLROnPlateau(
            monitor=monitor,
            factor=reduce_lr_factor,
            patience=reduce_lr_patience,
            min_lr=min_lr,
            verbose=0,
        ),
        ModelCheckpoint(
            filepath=os.path.join(checkpoint_dir, f"{model_name}_best.keras"),
            monitor=monitor,
            save_best_only=True,
            verbose=0,
        ),
    ]

    if use_tensorboard:
        cb_list.append(
            TensorBoard(
                log_dir=os.path.join(log_dir, model_name),
                histogram_freq=1,
            )
        )

    return cb_list
