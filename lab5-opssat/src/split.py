"""Хронологический split и подготовка окон по каналу."""
from __future__ import annotations

import numpy as np

from src import config


def split_train(train: np.ndarray, window: int, val_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    """Хвост train — validation; минимум два окна, если длина позволяет."""
    n = len(train)
    n_val = max(int(round(n * val_fraction)), 2 * window)
    n_val = min(n_val, max(window, n - window))
    if n_val >= n:
        n_val = max(window, n // 5)
    return train[:-n_val], train[-n_val:]


def channel_split(train: np.ndarray, test: np.ndarray, window: int, val_fraction: float) -> dict:
    fit_part, val_part = split_train(train, window, val_fraction)
    return {
        "train_full": train,
        "fit": fit_part,
        "val": val_part,
        "test": test,
        "n_train": int(len(train)),
        "n_fit": int(len(fit_part)),
        "n_val": int(len(val_part)),
        "n_test": int(len(test)),
        "val_start": int(len(fit_part)),
        "test_start": int(len(train)),
    }


def window_counts(split: dict, window: int) -> dict:
    def count(length: int, stride: int) -> int:
        return max(0, (length - window) // stride + 1) if length >= window else 0

    return {
        "train": count(split["n_fit"], config.TRAIN_STRIDE),
        "val": count(split["n_val"], 2),
        "test": count(split["n_test"], config.EVAL_STRIDE),
    }
