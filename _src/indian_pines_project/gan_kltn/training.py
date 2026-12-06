from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import tensorflow as tf


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


class ShuffledBatchSampler:
    def __init__(self, size: int, batch_size: int, rng: np.random.Generator):
        self.size = size
        self.batch_size = batch_size
        self.rng = rng
        self.order = rng.permutation(size)
        self.cursor = 0

    def next(self) -> np.ndarray:
        if self.cursor + self.batch_size > self.size:
            self.order = self.rng.permutation(self.size)
            self.cursor = 0
        out = self.order[self.cursor : self.cursor + self.batch_size]
        self.cursor += self.batch_size
        return out


class BalancedBatchSampler:
    def __init__(self, labels: np.ndarray, batch_size: int, rng: np.random.Generator):
        self.class_indices = [np.flatnonzero(labels == c) for c in range(int(labels.max()) + 1)]
        self.batch_size = batch_size
        self.rng = rng

    def next(self) -> np.ndarray:
        classes = self.rng.integers(0, len(self.class_indices), size=self.batch_size)
        return np.asarray([self.rng.choice(self.class_indices[c]) for c in classes], dtype=np.int64)


def save_json(value: dict | list, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def predict_in_batches(model, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
    return model.predict(x, batch_size=batch_size, verbose=0)

