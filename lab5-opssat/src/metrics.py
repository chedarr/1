"""Point-wise и event-wise метрики обнаружения аномалий."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def event_intervals(mask: np.ndarray, gap: int = 0) -> list[tuple[int, int]]:
    """Непрерывные интервалы True; интервалы с разрывом <= gap объединяются."""
    mask = np.asarray(mask).astype(bool)
    if not mask.any():
        return []
    index = np.flatnonzero(mask)
    breaks = np.flatnonzero(np.diff(index) > 1)
    starts = np.r_[index[0], index[breaks + 1]]
    ends = np.r_[index[breaks], index[-1]]
    merged: list[tuple[int, int]] = []
    for start, end in zip(starts, ends):
        start, end = int(start), int(end)
        if merged and start - merged[-1][1] - 1 <= gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _overlap(first: tuple[int, int], second: tuple[int, int]) -> bool:
    return first[0] <= second[1] and second[0] <= first[1]


def match_events(
    predicted: list[tuple[int, int]], truth: list[tuple[int, int]]
) -> tuple[int, int]:
    """Сколько предсказанных и сколько истинных событий имеют пересечение."""
    matched_pred = sum(any(_overlap(p, t) for t in truth) for p in predicted)
    matched_true = sum(any(_overlap(p, t) for p in predicted) for t in truth)
    return int(matched_pred), int(matched_true)


def fbeta(precision: float, recall: float, beta: float) -> float:
    if precision <= 0 or recall <= 0:
        return 0.0
    beta2 = beta * beta
    return float((1 + beta2) * precision * recall / (beta2 * precision + recall))


def point_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    labels = np.asarray(labels).astype(bool)
    prediction = np.asarray(scores) > threshold
    tp = int(np.sum(prediction & labels))
    fp = int(np.sum(prediction & ~labels))
    fn = int(np.sum(~prediction & labels))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    auc = None
    if labels.any() and (~labels).any():
        auc = float(roc_auc_score(labels, scores))
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": auc,
    }


def event_metrics(
    labels: np.ndarray, scores: np.ndarray, threshold: float,
    beta: float = 0.5, gap: int = 0,
) -> dict:
    predicted = event_intervals(np.asarray(scores) > threshold, gap)
    truth = event_intervals(np.asarray(labels) > 0, gap)
    matched_pred, matched_true = match_events(predicted, truth)
    precision = matched_pred / len(predicted) if predicted else 0.0
    recall = matched_true / len(truth) if truth else 0.0
    return {
        "n_pred": len(predicted),
        "n_true": len(truth),
        "matched_pred": matched_pred,
        "matched_true": matched_true,
        "precision": float(precision),
        "recall": float(recall),
        "fbeta": fbeta(precision, recall, beta),
    }


def evaluate(
    labels: np.ndarray, scores: np.ndarray, threshold: float,
    beta: float = 0.5, gap: int = 0,
) -> dict:
    return {
        "threshold": float(np.asarray(threshold).reshape(-1)[0]) if np.ndim(threshold) else float(threshold),
        "point": point_metrics(labels, scores, threshold),
        "event": event_metrics(labels, scores, threshold, beta, gap),
    }


def point_metrics_mask(labels: np.ndarray, prediction: np.ndarray, scores: np.ndarray | None = None) -> dict:
    """Point-метрики по готовой бинарной маске (для hysteresis)."""
    labels = np.asarray(labels).astype(bool)
    prediction = np.asarray(prediction).astype(bool)
    tp = int(np.sum(prediction & labels))
    fp = int(np.sum(prediction & ~labels))
    fn = int(np.sum(~prediction & labels))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    auc = None
    if scores is not None and labels.any() and (~labels).any():
        auc = float(roc_auc_score(labels, scores))
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": auc,
    }


def event_metrics_mask(
    labels: np.ndarray, prediction: np.ndarray, beta: float = 0.5, gap: int = 0
) -> dict:
    predicted = event_intervals(np.asarray(prediction, dtype=bool), gap)
    truth = event_intervals(np.asarray(labels) > 0, gap)
    matched_pred, matched_true = match_events(predicted, truth)
    precision = matched_pred / len(predicted) if predicted else 0.0
    recall = matched_true / len(truth) if truth else 0.0
    return {
        "n_pred": len(predicted),
        "n_true": len(truth),
        "matched_pred": matched_pred,
        "matched_true": matched_true,
        "precision": float(precision),
        "recall": float(recall),
        "fbeta": fbeta(precision, recall, beta),
    }


def evaluate_mask(
    labels: np.ndarray, prediction: np.ndarray, scores: np.ndarray | None = None,
    beta: float = 0.5, gap: int = 0, threshold: float = 0.0,
) -> dict:
    return {
        "threshold": float(threshold),
        "point": point_metrics_mask(labels, prediction, scores),
        "event": event_metrics_mask(labels, prediction, beta, gap),
    }


def aggregate(per_channel: dict, beta: float = 0.5) -> dict:
    """Три агрегации по каналам: micro, macro (среднее) и median (медиана).

    Ни одна из агрегаций не объявляется главной: micro взвешивает каналы по
    числу точек/событий, macro и median дают каждому каналу равный вес.
    """
    tp = fp = fn = 0
    n_pred = n_true = matched_pred = matched_true = 0
    aucs, precisions, recalls, f1s = [], [], [], []
    event_precisions, event_recalls, fbetas = [], [], []

    for metrics in per_channel.values():
        point = metrics["point"]
        event = metrics["event"]
        tp += point["tp"]
        fp += point["fp"]
        fn += point["fn"]
        n_pred += event["n_pred"]
        n_true += event["n_true"]
        matched_pred += event["matched_pred"]
        matched_true += event["matched_true"]
        if point.get("roc_auc") is not None:
            aucs.append(point["roc_auc"])
        precisions.append(point["precision"])
        recalls.append(point["recall"])
        f1s.append(point["f1"])
        event_precisions.append(event["precision"])
        event_recalls.append(event["recall"])
        fbetas.append(event["fbeta"])

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    point_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    event_precision = matched_pred / n_pred if n_pred else 0.0
    event_recall = matched_true / n_true if n_true else 0.0
    return {
        "n_channels": len(per_channel),
        "point": {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(point_f1),
        },
        "event": {
            "n_pred": n_pred, "n_true": n_true,
            "matched_pred": matched_pred, "matched_true": matched_true,
            "precision": float(event_precision),
            "recall": float(event_recall),
            "fbeta": fbeta(event_precision, event_recall, beta),
        },
        "macro": {
            "precision": float(np.mean(precisions)) if precisions else 0.0,
            "recall": float(np.mean(recalls)) if recalls else 0.0,
            "f1": float(np.mean(f1s)) if f1s else 0.0,
            "event_precision": float(np.mean(event_precisions)) if event_precisions else 0.0,
            "event_recall": float(np.mean(event_recalls)) if event_recalls else 0.0,
            "fbeta": float(np.mean(fbetas)) if fbetas else 0.0,
            "roc_auc": float(np.mean(aucs)) if aucs else None,
        },
        "median": {
            "precision": float(np.median(precisions)) if precisions else 0.0,
            "recall": float(np.median(recalls)) if recalls else 0.0,
            "f1": float(np.median(f1s)) if f1s else 0.0,
            "event_precision": float(np.median(event_precisions)) if event_precisions else 0.0,
            "event_recall": float(np.median(event_recalls)) if event_recalls else 0.0,
            "fbeta": float(np.median(fbetas)) if fbetas else 0.0,
            "roc_auc": float(np.median(aucs)) if aucs else None,
        },
    }
