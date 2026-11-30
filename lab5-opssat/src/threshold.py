"""Пороги: квантиль validation-ошибок и причинный динамический порог."""
from __future__ import annotations

import numpy as np
import pandas as pd


def fill_invalid(scores: np.ndarray, fallback: float) -> np.ndarray:
    filled = np.asarray(scores, dtype=float).copy()
    bad = ~np.isfinite(filled)
    filled[bad] = fallback
    return filled


def quantile_threshold(val_scores: np.ndarray, quantile: float = 0.99) -> float:
    values = np.asarray(val_scores, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return 0.0
    return float(np.quantile(values, quantile))


def dynamic_threshold(
    scores: np.ndarray,
    fallback: float,
    window: int = 288,
    k: float = 4.0,
) -> np.ndarray:
    """Порог по прошлым значениям: median + k * 1.4826 * MAD, сдвиг на шаг.

    Текущая точка в статистику не входит, поэтому метки не используются.
    """
    series = pd.Series(fill_invalid(scores, fallback), dtype=float)
    min_periods = max(16, window // 8)
    median = series.rolling(window, min_periods=min_periods).median()
    mad = (series - median).abs().rolling(window, min_periods=min_periods).median()
    threshold = (median + k * 1.4826 * mad).shift(1)
    threshold = threshold.fillna(fallback)
    return np.maximum(threshold.to_numpy(), 0.0)
