"""Reproducibility utilities for deterministic experiments."""

import os
import random
from typing import Optional

import numpy as np
import tensorflow as tf


def set_seed(seed: int = 42):
    """Set all random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def configure_gpu(memory_limit: Optional[int] = None):
    """Configure GPU settings for TensorFlow."""
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
                if memory_limit:
                    tf.config.set_logical_device_configuration(
                        gpu,
                        [tf.config.LogicalDeviceConfiguration(memory_limit=memory_limit)],
                    )
            print(f"[GPU] Configured {len(gpus)} GPU(s)")
        except RuntimeError as e:
            print(f"[GPU] Warning: {e}")
    else:
        print("[GPU] No GPU available, using CPU")
