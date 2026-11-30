# -*- coding: utf-8 -*-
"""Synthetic tests for Phase 1c evaluator and train-only helpers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.round_f_final_config import check_frozen_config
from src.round_f_final_data import fit_scaler_masked
from src.round_f_final_eval import (
    event_metrics_one_to_one, fbeta_from_counts, match_events_one_to_one,
    overlap_mean, paired_stratified_bootstrap, point_f1_from_counts,
    quantile_threshold,
)


def test_event_matching_is_one_to_one_max_cardinality():
    predicted = [(0, 1), (3, 4)]
    truth = [(1, 3)]
    match = match_events_one_to_one(predicted, truth)
    assert match["matched_pred"] == 1
    assert match["matched_true"] == 1
    assert len(match["pairs"]) == 1


def test_event_matching_keeps_two_pairs_when_possible():
    predicted = [(0, 2), (3, 5)]
    truth = [(0, 1), (2, 3)]
    match = match_events_one_to_one(predicted, truth)
    assert match["matched_pred"] == 2
    assert match["matched_true"] == 2


def test_fbeta_formula_is_exact():
    # TP=1, FP=1, FN=0 -> precision 0.5, recall 1, F0.5 = 0.5555...
    value = fbeta_from_counts(1, 1, 0, beta=0.5)
    assert value == pytest.approx(1.25 * 1 / (1.25 * 1 + 1 + 0.25 * 0), abs=1e-12)


def test_event_metrics_and_point_metrics():
    labels = np.array([0, 1, 1, 1, 0, 0], dtype=bool)
    prediction = np.array([0, 1, 1, 0, 0, 1], dtype=bool)
    event = event_metrics_one_to_one(labels, prediction)
    assert event["n_true"] == 1
    assert event["n_pred"] == 2
    assert event["matched_true"] == 1
    assert event["matched_pred"] == 1
    assert event["fbeta"] == pytest.approx(0.5555555555555556, abs=1e-12)
    assert point_f1_from_counts(2, 1, 1) == pytest.approx(2 * 2 / (4 + 1 + 1))


def test_quantile_threshold_linear():
    values = np.arange(100.0)
    assert quantile_threshold(values, 0.99, "linear") == pytest.approx(98.01)


def test_overlap_mean_covers_points():
    result = overlap_mean(np.array([1.0, 3.0]), np.array([0, 2]), 66)
    assert result[0] == pytest.approx(1.0)
    assert result[1] == pytest.approx(1.0)
    assert result[2] == pytest.approx(2.0)
    assert result[65] == pytest.approx(3.0)


def test_scaler_ignores_nan():
    values = np.array([[1.0, np.nan], [3.0, 5.0], [5.0, 7.0]])
    scaler = fit_scaler_masked(values)
    assert scaler["center"][0] == pytest.approx(3.0, abs=1e-6)
    assert scaler["center"][1] == pytest.approx(6.0, abs=1e-6)
    assert scaler["n_seen"][0] == 3
    assert scaler["n_seen"][1] == 2


def _row(event_counts, point_counts):
    return {"event_counts": list(event_counts), "point_counts": list(point_counts)}


def test_paired_stratified_bootstrap_is_deterministic():
    candidate = {
        "P-1": _row([8, 20, 8, 10], [80, 20, 10]),
        "P-2": _row([6, 20, 6, 10], [60, 20, 10]),
        "P-3": _row([5, 20, 5, 10], [50, 20, 10]),
        "P-4": _row([7, 20, 7, 10], [70, 20, 10]),
        "M-1": _row([4, 20, 4, 10], [40, 20, 10]),
        "M-2": _row([3, 20, 3, 10], [30, 20, 10]),
    }
    reference = {
        "P-1": _row([5, 20, 5, 10], [50, 20, 10]),
        "P-2": _row([5, 20, 5, 10], [50, 20, 10]),
        "P-3": _row([5, 20, 5, 10], [50, 20, 10]),
        "P-4": _row([5, 20, 5, 10], [50, 20, 10]),
        "M-1": _row([2, 20, 2, 10], [20, 20, 10]),
        "M-2": _row([2, 20, 2, 10], [20, 20, 10]),
    }
    first = paired_stratified_bootstrap(
        candidate, reference, ["P-1", "P-2", "P-3", "P-4"], ["M-1", "M-2"],
        n_resamples=50, seed=42,
    )
    second = paired_stratified_bootstrap(
        candidate, reference, ["P-1", "P-2", "P-3", "P-4"], ["M-1", "M-2"],
        n_resamples=50, seed=42,
    )
    assert first["all"]["event_f0_5_ci"] == second["all"]["event_f0_5_ci"]
    assert first["all"]["n_channels"] == 6
    assert first["smap"]["n_channels"] == 4
    assert first["msl"]["n_channels"] == 2
    assert first["paired_resampling_rule"] == (
        "channel_ids_with_joint_candidate_reference_counters")


def test_frozen_config():
    checks = check_frozen_config()
    assert len(checks) == 15
    assert all(ok for _, ok, _ in checks)


def test_protocol_lock_is_valid():
    root = Path(__file__).resolve().parents[1]
    payload = json.loads(
        (root / "json" / "round_f_final" / "protocol_lock.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["status"] == "locked"
    assert payload["candidate"] == "F-D"
    assert payload["scoring"] == "mean"
    assert payload["test_data_accessed_during_lock"] is False
    assert payload["test_scores_computed_during_lock"] is False
    assert payload["weights"]["F-A"]["count"] == 243
    assert payload["weights"]["F-D"]["count"] == 243
    assert all(check["ok"] for check in payload["checks"])
