# -*- coding: utf-8 -*-
"""Train-only access for Round F-final.

The candidate path reuses the exact cached A4 feature arrays. The cache is a
single npz per channel that also contains a test array, but this module never
opens that key. Only `train`, `center` and `scale` are accessed here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src import config
from src.features_rewrite import build_temporal_features, fit_scaler
from src.split import split_train

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "processed" / "features_rewrite"
WINDOW = 64
VAL_FRACTION = 0.15


def cache_path(channel: str) -> Path:
    return CACHE / f"{channel}_standard.npz"


def load_cached_train(channel: str) -> dict:
    """Load train array and scaler metadata; never access the `test` key."""
    path = cache_path(channel)
    with np.load(path, allow_pickle=False) as data:
        train = np.asarray(data["train"], dtype=np.float32)
        center = np.asarray(data["center"], dtype=np.float32)
        scale = np.asarray(data["scale"], dtype=np.float32)
    return {"train": train, "center": center, "scale": scale}


def load_raw_train(channel: str) -> np.ndarray:
    return np.load(config.TRAIN_DIR / f"{channel}.npy").astype(np.float32)


def load_candidate_train_validation(channel: str, window: int = WINDOW) -> dict:
    cached = load_cached_train(channel)
    fit, val = split_train(cached["train"], window, VAL_FRACTION)
    return {
        "fit": fit,
        "val": val,
        "center": cached["center"],
        "scale": cached["scale"],
        "n_fit": int(len(fit)),
        "n_val": int(len(val)),
        "preprocessing": "reuse_exact_a4_cache",
    }


def fit_scaler_masked(values: np.ndarray, kind: str = "standard") -> dict:
    """NaN-aware standard scaler.

    NaN rows are excluded per feature before computing mean/std(ddof=0).
    The historical A4 arrays contain no NaN, so this returns the same
    parameters as the custom A4 scaler on those arrays.
    """
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"expected 2-D array, got {array.shape}")
    n_features = array.shape[1]
    center = np.zeros(n_features, dtype=np.float64)
    scale = np.ones(n_features, dtype=np.float64)
    n_seen = np.zeros(n_features, dtype=np.int64)
    for j in range(n_features):
        column = array[:, j]
        finite = np.isfinite(column)
        n_seen[j] = int(finite.sum())
        if not finite.any():
            continue
        values_j = column[finite]
        center[j] = float(values_j.mean())
        std = float(values_j.std(ddof=0))
        scale[j] = 1.0 if abs(std) < 1e-8 else std
    return {
        "kind": kind,
        "center": center.astype(np.float32),
        "scale": scale.astype(np.float32),
        "n_seen": n_seen,
        "n_features": int(n_features),
        "nan_aware": True,
    }


def transform(values: np.ndarray, scaler: dict) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    center = np.asarray(scaler["center"], dtype=np.float32)
    scale = np.asarray(scaler["scale"], dtype=np.float32)
    return ((array - center) / scale).astype(np.float32)


def raw_mad_unique_train(values: np.ndarray) -> np.ndarray:
    """Raw MAD per feature over unique time points, no 1.4826 factor."""
    array = np.asarray(values, dtype=np.float64)
    median = np.median(array, axis=0)
    return np.median(np.abs(array - median), axis=0)


def check_cached_scaler(channel: str) -> dict:
    """Rebuild the historical scaler from raw train and compare to cache."""
    raw = build_temporal_features(load_raw_train(channel))
    fit, _ = split_train(raw, WINDOW, VAL_FRACTION)
    historical = fit_scaler(fit, "standard")
    masked = fit_scaler_masked(fit)
    cached = load_cached_train(channel)
    return {
        "channel": channel,
        "n_features": int(fit.shape[1]),
        "n_fit": int(len(fit)),
        "nan_aware_vs_historical_center_max_abs_diff": float(
            np.max(np.abs(masked["center"].astype(np.float64)
                           - historical["center"].astype(np.float64)))
        ),
        "nan_aware_vs_historical_scale_max_abs_diff": float(
            np.max(np.abs(masked["scale"].astype(np.float64)
                           - historical["scale"].astype(np.float64)))
        ),
        "cached_vs_historical_center_max_abs_diff": float(
            np.max(np.abs(cached["center"].astype(np.float64)
                           - historical["center"].astype(np.float64)))
        ),
        "cached_vs_historical_scale_max_abs_diff": float(
            np.max(np.abs(cached["scale"].astype(np.float64)
                           - historical["scale"].astype(np.float64)))
        ),
        "n_samples_seen": int(masked["n_seen"].min()),
        "n_samples_seen_match": bool(np.all(masked["n_seen"] == len(fit))),
    }
