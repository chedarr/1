"""Окна и покадровые ошибки реконструкции."""
from __future__ import annotations

from typing import Callable

import numpy as np


def make_windows(array: np.ndarray, window: int, stride: int) -> np.ndarray:
    """(n, window, n_features); окна не выходят за границы массива."""
    if len(array) < window:
        return np.empty((0, window, array.shape[1]), dtype=array.dtype)
    starts = range(0, len(array) - window + 1, stride)
    return np.stack([array[start:start + window] for start in starts])


def reconstruction_scores(
    predict: Callable[[np.ndarray], np.ndarray],
    array: np.ndarray,
    window: int,
    stride: int,
    batch_size: int = 256,
    mode: str = "mean",
    return_matrix: bool = False,
):
    """Покадровая ошибка реконструкции: ошибка окна размазывается по его точкам.

    mode="mean"   — среднее |Δ| по всем признакам (основной вариант);
    mode="target" — |Δ| только по целевому признаку (столбец 0);
    return_matrix=True дополнительно возвращает матрицу (n_points, n_features)
    усреднённых по окнам абсолютных ошибок — для sensitivity-анализа вариантов.

    Точки, не покрытые ни одним окном, получают NaN.
    """
    if mode not in ("mean", "target"):
        raise ValueError(f"неизвестный режим ошибки: {mode}")
    starts = list(range(0, len(array) - window + 1, stride))
    total = np.zeros((len(array), array.shape[1]), dtype=np.float64)
    count = np.zeros(len(array), dtype=np.float64)

    for offset in range(0, len(starts), batch_size):
        chunk = starts[offset:offset + batch_size]
        batch = np.stack([array[start:start + window] for start in chunk]).astype(np.float32)
        recon = predict(batch)
        errors = np.abs(recon - batch)
        for row, start in enumerate(chunk):
            total[start:start + window] += errors[row]
            count[start:start + window] += 1

    matrix = np.full((len(array), array.shape[1]), np.nan, dtype=np.float64)
    covered = count > 0
    matrix[covered] = total[covered] / count[covered, None]
    if mode == "target":
        result = matrix[:, 0].copy()
    else:
        result = matrix.mean(axis=1)
    if return_matrix:
        return result, matrix
    return result


def point_reconstruction_scores(
    predict: Callable[[np.ndarray], np.ndarray],
    array: np.ndarray,
    window: int,
    batch_size: int = 256,
    mode: str = "mean",
    return_matrix: bool = False,
):
    """Ошибка реконструкции **на точке**: только последняя точка окна.

    Для каждого t строится ровно одно окно ``[t-window+1, ..., t]``
    (шаг 1), поэтому ошибка точки не усредняется по соседним окнам.
    ``mode="mean"`` — среднее |Δ| по признакам в точке t;
    ``mode="target"`` — |Δ| только по признаку 0.
    Точки до ``window-1`` не имеют полного окна и получают NaN.
    """
    if mode not in ("mean", "target"):
        raise ValueError(f"неизвестный режим ошибки: {mode}")
    n_points, n_features = array.shape
    matrix = np.full((n_points, n_features), np.nan, dtype=np.float64)
    if n_points < window:
        result = matrix[:, 0].copy() if mode == "target" else matrix.mean(axis=1)
        return (result, matrix) if return_matrix else result

    starts = np.arange(0, n_points - window + 1, 1)
    for offset in range(0, len(starts), batch_size):
        chunk = starts[offset:offset + batch_size]
        batch = np.stack([array[start:start + window] for start in chunk]).astype(np.float32)
        recon = predict(batch)
        errors = np.abs(recon - batch)
        matrix[chunk + window - 1] = errors[:, -1, :]

    if mode == "target":
        result = matrix[:, 0].copy()
    else:
        result = matrix.mean(axis=1)
    if return_matrix:
        return result, matrix
    return result


def first_valid(scores: np.ndarray) -> int:
    valid = np.flatnonzero(~np.isnan(scores))
    return int(valid[0]) if len(valid) else len(scores)
