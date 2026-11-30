"""Причинные временные признаки для переписанной лабы №5.

Каждый исходный признак раскладывается в семь: исходное значение, первая и
вторая разности, локальная медиана, MAD, дисперсия и отклонение от локального
среднего. Все статистики считаются по прошлому окну, без будущих значений.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_SUFFIXES = (
    "orig",
    "diff1",
    "diff2",
    "roll_median",
    "roll_mad",
    "roll_var",
    "roll_diff_mean",
)


def feature_names(n_original: int, width: int = 10) -> list[str]:
    """Устойчивые имена признаков; исходные имена датасета не сохраняются."""
    return [
        f"f{index:02d}_{suffix}"
        for index in range(n_original)
        for suffix in FEATURE_SUFFIXES
    ]


def _rolling_mad(frame: pd.DataFrame, width: int) -> pd.DataFrame:
    def mad(values: np.ndarray) -> float:
        center = float(np.median(values))
        return float(np.median(np.abs(values - center)))

    return frame.rolling(width, min_periods=1).apply(mad, raw=True)


def build_temporal_features(values: np.ndarray, width: int = 10) -> np.ndarray:
    """(T, F) -> (T, 7F), причинно.

    Локальные статистики включают текущую точку и предыдущие ``width - 1``.
    Первая разность в точке 0 равна 0; вторая разность в точках 0 и 1 равна 0.
    """
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("ожидается матрица (T, F)")
    if len(values) == 0:
        return np.empty((0, values.shape[1] * len(FEATURE_SUFFIXES)), dtype=np.float32)

    frame = pd.DataFrame(values)
    diff1 = frame.diff().fillna(0.0)
    diff2 = diff1.diff().fillna(0.0)
    median = frame.rolling(width, min_periods=1).median()
    mad = _rolling_mad(frame, width)
    var = frame.rolling(width, min_periods=1).var(ddof=0).fillna(0.0)
    mean = frame.rolling(width, min_periods=1).mean()
    diff_mean = frame - mean

    pieces = [frame, diff1, diff2, median, mad, var, diff_mean]
    # Interleave by feature: f0_orig, f0_diff1, ..., f1_orig, ...
    stacked = np.stack([piece.to_numpy(dtype=np.float32) for piece in pieces], axis=2)
    return stacked.reshape(len(values), -1).astype(np.float32, copy=False)


def fit_scaler(values: np.ndarray, kind: str = "standard") -> dict:
    """Fit StandardScaler/RobustScaler only on train rows."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        raise ValueError("нельзя обучить scaler на пустом массиве")
    if kind == "standard":
        center = np.mean(values, axis=0)
        scale = np.std(values, axis=0, ddof=0)
    elif kind == "robust":
        center = np.median(values, axis=0)
        q75, q25 = np.percentile(values, [75, 25], axis=0)
        scale = (q75 - q25) / 1.349
    else:
        raise ValueError(f"неизвестный scaler: {kind}")
    scale = np.where(np.abs(scale) < 1e-8, 1.0, scale)
    return {
        "kind": kind,
        "center": center.astype(np.float32),
        "scale": scale.astype(np.float32),
        "n_rows": int(len(values)),
        "n_features": int(values.shape[1]),
    }


def transform(values: np.ndarray, scaler: dict) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    center = np.asarray(scaler["center"], dtype=np.float32)
    scale = np.asarray(scaler["scale"], dtype=np.float32)
    return ((values - center) / scale).astype(np.float32, copy=False)


def scaler_payload(scaler: dict) -> dict:
    return {
        "kind": scaler["kind"],
        "n_rows": scaler["n_rows"],
        "n_features": scaler["n_features"],
        "center_first": [float(x) for x in scaler["center"][:8]],
        "scale_first": [float(x) for x in scaler["scale"][:8]],
    }
