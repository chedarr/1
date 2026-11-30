"""Feature-wise нормировка ошибки реконструкции по train."""
from __future__ import annotations

import numpy as np

EPS = 1e-6


def robust_stats(errors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Медиана и MAD по каждому признаку; MAD приводится к sigma-масштабу."""
    errors = np.asarray(errors, dtype=np.float64)
    if errors.ndim != 2:
        raise ValueError("ожидается матрица (T, F)")
    median = np.nanmedian(errors, axis=0)
    mad = np.nanmedian(np.abs(errors - median), axis=0)
    scale = 1.4826 * mad
    scale = np.where(np.abs(scale) < EPS, 1.0, scale)
    return median.astype(np.float32), scale.astype(np.float32)


def normalize_errors(
    errors: np.ndarray, median: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    """Абсолютная ошибка, делённая на train-масштаб каждого признака."""
    errors = np.asarray(errors, dtype=np.float32)
    median = np.asarray(median, dtype=np.float32)
    scale = np.asarray(scale, dtype=np.float32)
    return np.abs(errors - median) / np.maximum(scale, EPS)


def feature_weights(errors: np.ndarray) -> np.ndarray:
    """Веса, обратные train-MAD; нормированы в сумму 1."""
    _, scale = robust_stats(errors)
    weights = 1.0 / np.maximum(scale, EPS)
    total = float(weights.sum())
    if not np.isfinite(total) or total <= 0:
        return np.full(len(weights), 1.0 / len(weights), dtype=np.float32)
    return (weights / total).astype(np.float32)
