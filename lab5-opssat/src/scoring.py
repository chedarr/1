"""Агрегация per-feature ошибок в anomaly score."""
from __future__ import annotations

import numpy as np

from src.error_zscore import normalize_errors


def _clean(errors: np.ndarray) -> np.ndarray:
    values = np.asarray(errors, dtype=np.float32)
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def mean_score(errors: np.ndarray) -> np.ndarray:
    return _clean(errors).mean(axis=1)


def max_score(errors: np.ndarray) -> np.ndarray:
    return _clean(errors).max(axis=1)


def topk_score(errors: np.ndarray, k: int = 5) -> np.ndarray:
    values = _clean(errors)
    k = max(1, min(int(k), values.shape[1]))
    partition = np.partition(values, -k, axis=1)[:, -k:]
    return partition.mean(axis=1)


def weighted_score(errors: np.ndarray, weights: np.ndarray) -> np.ndarray:
    values = _clean(errors)
    weights = np.asarray(weights, dtype=np.float32).reshape(1, -1)
    weights = weights / np.maximum(weights.sum(), 1e-8)
    return (values * weights).sum(axis=1)


def zscore_score(errors: np.ndarray, median: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return normalize_errors(_clean(errors), median, scale).mean(axis=1)


def aggregate_score(
    errors: np.ndarray,
    mode: str = "mean",
    k: int = 5,
    weights: np.ndarray | None = None,
    median: np.ndarray | None = None,
    scale: np.ndarray | None = None,
) -> np.ndarray:
    if mode == "mean":
        return mean_score(errors)
    if mode == "max":
        return max_score(errors)
    if mode == "topk":
        return topk_score(errors, k)
    if mode == "weighted":
        if weights is None:
            raise ValueError("weighted score требует weights")
        return weighted_score(errors, weights)
    if mode == "zscore":
        if median is None or scale is None:
            raise ValueError("zscore score требует median и scale")
        return zscore_score(errors, median, scale)
    raise ValueError(f"неизвестный режим score: {mode}")


def standardize_component(values: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, dict]:
    """Причинная нормировка компонента по validation-распределению."""
    reference = np.asarray(reference, dtype=np.float64)
    reference = reference[np.isfinite(reference)]
    center = float(np.median(reference)) if len(reference) else 0.0
    mad = float(np.median(np.abs(reference - center))) if len(reference) else 1.0
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < 1e-6:
        scale = float(np.std(reference)) if len(reference) else 1.0
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    return ((np.asarray(values, dtype=np.float32) - center) / scale).astype(np.float32), {
        "center": center,
        "scale": float(scale),
    }


def hybrid_score(
    recon: np.ndarray,
    pred: np.ndarray,
    temporal: np.ndarray | None = None,
    alpha: float = 0.5,
    beta: float = 0.5,
    gamma: float = 0.0,
    ref_recon: np.ndarray | None = None,
    ref_pred: np.ndarray | None = None,
    ref_temporal: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """S = alpha*recon + beta*pred + gamma*temporal после validation-нормировки."""
    ref_recon = recon if ref_recon is None else ref_recon
    ref_pred = pred if ref_pred is None else ref_pred
    recon_z, recon_stats = standardize_component(recon, ref_recon)
    pred_z, pred_stats = standardize_component(pred, ref_pred)
    result = alpha * recon_z + beta * pred_z
    payload = {"alpha": float(alpha), "beta": float(beta), "gamma": float(gamma),
               "recon": recon_stats, "pred": pred_stats}
    if temporal is not None and gamma:
        temporal_z, temporal_stats = standardize_component(
            temporal, temporal if ref_temporal is None else ref_temporal
        )
        result = result + gamma * temporal_z
        payload["temporal"] = temporal_stats
    return result.astype(np.float32), payload


def broadcast_window(values: np.ndarray, window: int, stride: int, length: int) -> np.ndarray:
    """Размазать оконный скаляр по его точкам и усреднить по перекрытиям."""
    out = np.zeros(length, dtype=np.float32)
    counts = np.zeros(length, dtype=np.float32)
    for index, value in enumerate(values):
        start = index * stride
        end = min(start + window, length)
        if start >= length:
            break
        out[start:end] += float(value)
        counts[start:end] += 1.0
    return out / np.maximum(counts, 1.0)
