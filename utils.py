import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf


def set_seed(seed: int = 42) -> None:
    """Set random seeds to make runs as reproducible as practical."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def configure_gpu_memory_growth() -> None:
    """Avoid reserving all GPU memory at process startup when possible."""
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            # The runtime may already have initialized the device.
            pass
