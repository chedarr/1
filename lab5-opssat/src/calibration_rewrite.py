"""Калибровка порога: q99, EVT/POT, conformal и hysteresis."""
from __future__ import annotations

import numpy as np
from scipy import stats

from src.threshold import fill_invalid, quantile_threshold


def evt_threshold(
    validation_scores: np.ndarray,
    tail_probability: float = 0.01,
    initial_quantile: float = 0.95,
) -> dict:
    """Peaks Over Threshold: GPD по превышениям над validation q95.

    Возвращает порог с оценкой хвостовой вероятности 1 %. Если GPD не
    сходится, используется q99; это фиксируется в payload.
    """
    values = np.asarray(validation_scores, dtype=np.float64)
    values = values[np.isfinite(values)]
    fallback = float(quantile_threshold(values, 1.0 - tail_probability))
    if len(values) < 100:
        return {"value": fallback, "method": "evt_fallback_small", "tail_probability": tail_probability}
    base = float(np.quantile(values, initial_quantile))
    excess = values[values > base] - base
    if len(excess) < 30 or np.allclose(excess, 0):
        return {"value": fallback, "method": "evt_fallback_excess", "tail_probability": tail_probability}
    try:
        shape, loc, scale = stats.genpareto.fit(excess, floc=0.0)
        zeta = len(excess) / len(values)
        ratio = tail_probability / max(zeta, 1e-9)
        if ratio >= 1.0:
            return {"value": fallback, "method": "evt_fallback_ratio", "tail_probability": tail_probability}
        quantile = stats.genpareto.isf(ratio, shape, loc=0.0, scale=scale)
        value = float(base + quantile)
        if not np.isfinite(value) or value <= base:
            return {"value": fallback, "method": "evt_fallback_value", "tail_probability": tail_probability}
        return {
            "value": value,
            "method": "evt_pot",
            "tail_probability": float(tail_probability),
            "base_threshold": base,
            "shape": float(shape),
            "scale": float(scale),
            "n_excess": int(len(excess)),
            "zeta": float(zeta),
        }
    except Exception:
        return {"value": fallback, "method": "evt_fallback_fit", "tail_probability": tail_probability}


def conformal_threshold(validation_scores: np.ndarray, alpha: float = 0.01) -> dict:
    """Split-conformal порог с конечной поправкой."""
    values = np.sort(np.asarray(validation_scores, dtype=np.float64))
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {"value": 0.0, "method": "conformal", "alpha": alpha}
    index = int(np.ceil((len(values) + 1) * (1.0 - alpha))) - 1
    index = min(max(index, 0), len(values) - 1)
    return {
        "value": float(values[index]),
        "method": "conformal",
        "alpha": float(alpha),
        "n_validation": int(len(values)),
    }


def q99_threshold(validation_scores: np.ndarray) -> dict:
    return {"value": float(quantile_threshold(validation_scores, 0.99)), "method": "q99"}


def hysteresis_mask(
    scores: np.ndarray,
    high: float,
    low: float,
    min_duration: int = 5,
) -> np.ndarray:
    """Двухпороговый детектор: high запускает, low удерживает, короткие — отбрасываются."""
    if low > high:
        raise ValueError("low threshold не может быть выше high")
    values = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0)
    mask = np.zeros(len(values), dtype=bool)
    active = False
    start = 0
    for index, value in enumerate(values):
        if not active and value > high:
            active = True
            start = index
        elif active and value < low:
            if index - start >= min_duration:
                mask[start:index] = True
            active = False
    if active and len(values) - start >= min_duration:
        mask[start:] = True
    return mask


def calibrate(
    validation_scores: np.ndarray,
    test_scores: np.ndarray,
    method: str = "q99",
    low_quantile: float = 0.95,
    min_duration: int = 1,
) -> dict:
    """Фиксирует порог по validation и возвращает test-mask/детали.

    SMAP/MSL идут с шагом 10 минут, поэтому 5 минут — это меньше одного
    отсчёта; min_duration=1 не отбрасывает ни одного сработавшего события.
    """
    validation_scores = fill_invalid(validation_scores, 0.0)
    test_scores = fill_invalid(test_scores, 0.0)
    if method == "q99":
        info = q99_threshold(validation_scores)
        high = info["value"]
        mask = np.asarray(test_scores) > high
        info["low"] = None
    elif method == "evt":
        info = evt_threshold(validation_scores)
        high = info["value"]
        mask = np.asarray(test_scores) > high
        info["low"] = None
    elif method == "conformal":
        info = conformal_threshold(validation_scores)
        high = info["value"]
        mask = np.asarray(test_scores) > high
        info["low"] = None
    elif method == "hysteresis":
        high = float(quantile_threshold(validation_scores, 0.99))
        low = float(quantile_threshold(validation_scores, low_quantile))
        mask = hysteresis_mask(test_scores, high, low, min_duration)
        info = {
            "value": high,
            "method": "hysteresis",
            "high": high,
            "low": low,
            "min_duration": int(min_duration),
        }
    else:
        raise ValueError(f"неизвестный метод калибровки: {method}")
    return {
        "info": info,
        "mask": np.asarray(mask, dtype=bool),
        "high": float(high) if "high" not in info else float(info["high"]),
        "low": info.get("low"),
    }
