"""Загрузка каналов, меток и разбор anomaly_sequences."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config


def parse_sequences(value) -> list[tuple[int, int]]:
    """Строка '[[s, e], ...]' -> список включительных интервалов."""
    if isinstance(value, str):
        raw = json.loads(value)
    else:
        raw = value
    result = []
    for item in raw:
        start, end = int(item[0]), int(item[1])
        if end < start:
            start, end = end, start
        result.append((start, end))
    return result


def load_labels() -> pd.DataFrame:
    frame = pd.read_csv(config.LABELS)
    frame = frame.drop_duplicates("chan_id", keep="first").reset_index(drop=True)
    frame["sequences"] = frame["anomaly_sequences"].map(parse_sequences)
    frame["n_segments"] = frame["sequences"].map(len)
    frame["n_points"] = frame["sequences"].map(lambda s: sum(e - b + 1 for b, e in s))
    return frame


def evaluated_channels() -> list[str]:
    """81 канал: все строки CSV после дедупликации, у которых есть train и test."""
    frame = load_labels()
    channels = []
    for cid in frame["chan_id"]:
        if (config.TRAIN_DIR / f"{cid}.npy").exists() and (config.TEST_DIR / f"{cid}.npy").exists():
            channels.append(cid)
    return channels


def load_channel(cid: str) -> tuple[np.ndarray, np.ndarray]:
    train = np.load(config.TRAIN_DIR / f"{cid}.npy").astype(np.float32)
    test = np.load(config.TEST_DIR / f"{cid}.npy").astype(np.float32)
    return train, test


def point_labels(length: int, sequences: list[tuple[int, int]]) -> np.ndarray:
    labels = np.zeros(length, dtype=np.int8)
    for start, end in sequences:
        lo = max(0, start)
        hi = min(length - 1, end)
        if lo <= hi:
            labels[lo:hi + 1] = 1
    return labels


def class_list(value) -> list[str]:
    """'[point, contextual]' -> ['point', 'contextual']."""
    text = str(value).strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    return [part.strip() for part in text.split(",") if part.strip()]


def label_row(cid: str) -> pd.Series:
    frame = load_labels()
    matches = frame[frame["chan_id"] == cid]
    if matches.empty:
        raise KeyError(f"нет метки для канала {cid}")
    return matches.iloc[0]
