# -*- coding: utf-8 -*-
"""Unified Round F-final scoring, thresholding, event matching and bootstrap.

This module is independent of the historical Round F evaluator. The historical
any-overlap matcher in `src.metrics` is left untouched for A4 historical.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

EVENT_BETA = 0.5
IOU_TOLERANCE = 1e-12
ZERO_DIVISION = 0


def event_intervals(mask: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous True intervals [start, end], inclusive."""
    array = np.asarray(mask).astype(bool)
    if not array.any():
        return []
    index = np.flatnonzero(array)
    breaks = np.flatnonzero(np.diff(index) > 1)
    starts = np.r_[index[0], index[breaks + 1]]
    ends = np.r_[index[breaks], index[-1]]
    return [(int(start), int(end)) for start, end in zip(starts, ends)]


def _stable_sorted(intervals: list[tuple[int, int]]) -> list[tuple[int, int, int]]:
    tagged = [(int(start), int(end), index)
              for index, (start, end) in enumerate(intervals)]
    return sorted(tagged, key=lambda row: (row[0], row[1], row[2]))


def _iou(first: tuple[int, int], second: tuple[int, int]) -> float:
    inter = min(first[1], second[1]) - max(first[0], second[0]) + 1
    if inter <= 0:
        return 0.0
    union = (first[1] - first[0] + 1) + (second[1] - second[0] + 1) - inter
    return float(inter) / float(union)


def match_events_one_to_one(
    predicted: list[tuple[int, int]], truth: list[tuple[int, int]]
) -> dict:
    """Maximum-cardinality then maximum-sum-IoU matching.

    Hungarian assignment with dummy columns. A real match has cost
    -(BIG + IoU); a dummy is 0; a non-overlapping real pair is prohibitive.
    BIG is larger than any possible IoU sum, so cardinality is maximized first.
    A tiny deterministic term breaks exact IoU ties by (pred, truth) index.
    """
    pred = _stable_sorted(predicted)
    true = _stable_sorted(truth)
    n_pred, n_true = len(pred), len(true)
    if n_pred == 0 or n_true == 0:
        return {
            "pairs": [], "matched_pred": 0, "matched_true": 0,
            "iou_sum": 0.0, "n_pred": n_pred, "n_true": n_true,
        }
    big = float(n_pred + n_true + 1)
    cost = np.full((n_pred, n_true + n_pred), 1e6, dtype=np.float64)
    for i, (p_start, p_end, _) in enumerate(pred):
        for j, (t_start, t_end, _) in enumerate(true):
            iou = round(_iou((p_start, p_end), (t_start, t_end)), 12)
            if iou > 0.0:
                tie = 1e-13 * (i * (n_true + 1) + j) / max(1, n_pred * (n_true + 1))
                cost[i, j] = -(big + iou) + tie
        cost[i, n_true + i] = 0.0
    rows, cols = linear_sum_assignment(cost)
    pairs = []
    for i, j in zip(rows.tolist(), cols.tolist()):
        if j >= n_true:
            continue
        p_start, p_end, p_orig = pred[i]
        t_start, t_end, t_orig = true[j]
        iou = round(_iou((p_start, p_end), (t_start, t_end)), 12)
        if iou > 0.0:
            pairs.append({
                "pred_index": int(p_orig), "true_index": int(t_orig),
                "iou": float(iou),
            })
    pairs.sort(key=lambda row: (row["pred_index"], row["true_index"]))
    return {
        "pairs": pairs,
        "matched_pred": len(pairs),
        "matched_true": len(pairs),
        "iou_sum": float(sum(row["iou"] for row in pairs)),
        "n_pred": n_pred,
        "n_true": n_true,
    }


def fbeta_from_counts(tp: float, fp: float, fn: float, beta: float = EVENT_BETA) -> float:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if precision <= 0.0 or recall <= 0.0:
        return 0.0
    beta2 = beta * beta
    return float((1.0 + beta2) * precision * recall
                 / (beta2 * precision + recall))


def event_metrics_one_to_one(
    labels: np.ndarray, prediction: np.ndarray, beta: float = EVENT_BETA
) -> dict:
    pred_intervals = event_intervals(prediction)
    true_intervals = event_intervals(np.asarray(labels) > 0)
    match = match_events_one_to_one(pred_intervals, true_intervals)
    precision = (match["matched_pred"] / match["n_pred"]
                 if match["n_pred"] else 0.0)
    recall = (match["matched_true"] / match["n_true"]
              if match["n_true"] else 0.0)
    false_positives = match["n_pred"] - match["matched_pred"]
    false_negatives = match["n_true"] - match["matched_true"]
    return {
        "n_pred": match["n_pred"],
        "n_true": match["n_true"],
        "matched_pred": match["matched_pred"],
        "matched_true": match["matched_true"],
        "precision": float(precision),
        "recall": float(recall),
        "fbeta": fbeta_from_counts(match["matched_pred"], false_positives,
                                   false_negatives, beta),
        "iou_sum": match["iou_sum"],
        "pairs": match["pairs"],
        "gap": 0,
        "matching": "one_to_one_maximum_cardinality_then_maximum_weight",
    }


def point_counts(labels: np.ndarray, prediction: np.ndarray) -> dict:
    labels = np.asarray(labels).astype(bool)
    prediction = np.asarray(prediction).astype(bool)
    return {
        "tp": int(np.sum(prediction & labels)),
        "fp": int(np.sum(prediction & ~labels)),
        "fn": int(np.sum(~prediction & labels)),
    }


def point_f1_from_counts(tp: float, fp: float, fn: float) -> float:
    denominator = 2.0 * tp + fp + fn
    return float(2.0 * tp / denominator) if denominator > 0 else 0.0


def point_metrics_micro(labels: np.ndarray, prediction: np.ndarray) -> dict:
    counts = point_counts(labels, prediction)
    return {**counts, "f1": point_f1_from_counts(**counts)}


def quantile_threshold(
    validation_scores: np.ndarray, quantile: float = 0.99,
    method: str = "linear",
) -> float:
    values = np.asarray(validation_scores, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return 0.0
    return float(np.quantile(values, quantile, method=method))


def mean_score(errors: np.ndarray) -> np.ndarray:
    """Mean squared error over features; input (..., T, F)."""
    return np.asarray(errors, dtype=np.float64).mean(axis=-1)


def top5_score(errors: np.ndarray, n_original: int) -> np.ndarray:
    """Top-5 original features after averaging the 7 transforms.

    The cached layout is original-feature-major: F = n_original * 7.
    """
    array = np.asarray(errors, dtype=np.float64)
    if array.shape[-1] != n_original * 7:
        raise ValueError(f"expected {n_original * 7} columns, got {array.shape[-1]}")
    grouped = array.reshape(array.shape[:-1] + (n_original, 7)).mean(axis=-1)
    k = min(5, n_original)
    top = np.partition(grouped, -k, axis=-1)[..., -k:]
    return top.mean(axis=-1)


def overlap_mean(
    window_scores: np.ndarray, starts: np.ndarray, n_points: int
) -> np.ndarray:
    """Average scores of all windows covering each point."""
    scores = np.asarray(window_scores, dtype=np.float64)
    starts = np.asarray(starts, dtype=np.int64)
    total = np.zeros(n_points, dtype=np.float64)
    count = np.zeros(n_points, dtype=np.float64)
    for score, start in zip(scores, starts):
        end = start + 64
        total[start:end] += score
        count[start:end] += 1.0
    result = np.zeros(n_points, dtype=np.float64)
    np.divide(total, count, out=result, where=count > 0)
    return result


def _metric_pair(event_counts, point_counts) -> dict:
    mp, n_pred, mt, n_true = (float(value) for value in event_counts)
    tp, fp, fn = (float(value) for value in point_counts)
    return {
        "event_f0_5": fbeta_from_counts(mp, n_pred - mp, n_true - mt),
        "point_f1": point_f1_from_counts(tp, fp, fn),
        "event_counts": [mp, n_pred, mt, n_true],
        "point_counts": [tp, fp, fn],
    }


def _sum_rows(rows: dict, channel_ids, keys) -> tuple[list[float], list[float]]:
    event = np.zeros(4, dtype=np.float64)
    point = np.zeros(3, dtype=np.float64)
    for channel in channel_ids:
        row = rows[channel]
        event += np.asarray(row["event_counts"], dtype=np.float64)
        point += np.asarray(row["point_counts"], dtype=np.float64)
    return event.tolist(), point.tolist()


def paired_stratified_bootstrap(
    candidate_rows: dict,
    reference_rows: dict,
    smap_channels: list[str],
    msl_channels: list[str],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict:
    """Pair channel IDs and their joint candidate/reference counters.

    Within each stratum the same sampled channel IDs are used for both arms.
    Counters are summed, never independently resampled.
    """
    rng = np.random.default_rng(seed)
    result = {
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "stratified": True,
        "paired": True,
        "paired_resampling_rule": "channel_ids_with_joint_candidate_reference_counters",
        "ci_type": "percentile",
        "aggregation_unit": "counters_tp_fp_fn",
        "unit": "channels",
    }

    def build_scope(name: str, channels: list[str], strata: list[list[str]]) -> dict:
        event_c, point_c = _sum_rows(candidate_rows, channels, ("event", "point"))
        event_r, point_r = _sum_rows(reference_rows, channels, ("event", "point"))
        observed = _metric_pair(event_c, point_c)
        reference = _metric_pair(event_r, point_r)
        deltas_event = []
        deltas_point = []
        per_rep = []
        for _ in range(n_resamples):
            sampled: list[str] = []
            for stratum in strata:
                sampled.extend(
                    rng.choice(stratum, size=len(stratum), replace=True).tolist()
                )
            sampled_event_c, sampled_point_c = _sum_rows(
                candidate_rows, sampled, ("event", "point"))
            sampled_event_r, sampled_point_r = _sum_rows(
                reference_rows, sampled, ("event", "point"))
            candidate = _metric_pair(sampled_event_c, sampled_point_c)
            reference_rep = _metric_pair(sampled_event_r, sampled_point_r)
            delta_event = candidate["event_f0_5"] - reference_rep["event_f0_5"]
            delta_point = candidate["point_f1"] - reference_rep["point_f1"]
            deltas_event.append(delta_event)
            deltas_point.append(delta_point)
            per_rep.append({
                "event_delta": float(delta_event),
                "point_delta": float(delta_point),
            })
        return {
            "observed_candidate": observed,
            "observed_reference": reference,
            "observed_delta_event_f0_5": float(
                observed["event_f0_5"] - reference["event_f0_5"]),
            "observed_delta_point_f1": float(
                observed["point_f1"] - reference["point_f1"]),
            "event_f0_5_ci": [
                float(np.quantile(deltas_event, 0.025, method="linear")),
                float(np.quantile(deltas_event, 0.975, method="linear")),
            ],
            "point_f1_ci": [
                float(np.quantile(deltas_point, 0.025, method="linear")),
                float(np.quantile(deltas_point, 0.975, method="linear")),
            ],
            "n_channels": len(channels),
            "n_replicates": n_resamples,
            "replicates": per_rep,
        }

    result["all"] = build_scope("all", smap_channels + msl_channels,
                                [smap_channels, msl_channels])
    result["smap"] = build_scope("smap", smap_channels, [smap_channels])
    result["msl"] = build_scope("msl", msl_channels, [msl_channels])
    return result


def evaluation_code_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
