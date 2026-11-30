# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np

from src import metrics


def test_event_intervals_merge_gap():
    mask = np.array([0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0], dtype=bool)
    assert metrics.event_intervals(mask) == [(1, 2), (5, 5), (9, 10)]
    assert metrics.event_intervals(mask, gap=2) == [(1, 5), (9, 10)]


def test_match_events_by_overlap():
    predicted = [(10, 20), (100, 110)]
    truth = [(15, 25), (200, 210)]
    assert metrics.match_events(predicted, truth) == (1, 1)


def test_fbeta_weights_precision():
    f1 = metrics.fbeta(0.5, 1.0, 1.0)
    f05 = metrics.fbeta(0.5, 1.0, 0.5)
    assert f05 < f1
    assert metrics.fbeta(0.0, 1.0, 0.5) == 0.0
    assert metrics.fbeta(1.0, 1.0, 0.5) == 1.0


def test_point_metrics_confusion():
    labels = np.array([0, 1, 1, 0, 0, 1], dtype=np.int8)
    scores = np.array([0.1, 0.9, 0.8, 0.7, 0.2, 0.3])
    result = metrics.point_metrics(labels, scores, 0.5)
    assert result["tp"] == 2
    assert result["fp"] == 1
    assert result["fn"] == 1
    assert result["roc_auc"] is not None


def test_evaluate_returns_event_block():
    labels = np.zeros(50, dtype=np.int8)
    labels[20:30] = 1
    scores = np.zeros(50)
    scores[22:28] = 1.0
    result = metrics.evaluate(labels, scores, 0.5, beta=0.5, gap=0)
    assert result["event"]["matched_true"] == 1
    assert result["event"]["n_pred"] == 1
    assert 0 < result["event"]["fbeta"] <= 1


def test_aggregate_micro_counts():
    labels = np.zeros(20, dtype=np.int8)
    labels[5:10] = 1
    first = metrics.evaluate(labels, np.where(labels, 1.0, 0.0), 0.5)
    second = metrics.evaluate(labels, np.zeros(20), 0.5)
    result = metrics.aggregate({"a": first, "b": second})
    assert result["n_channels"] == 2
    assert result["point"]["tp"] == 5
    assert result["point"]["fp"] == 0
    assert result["event"]["n_true"] == 2


def test_aggregate_has_micro_macro_median():
    labels = np.zeros(20, dtype=np.int8)
    labels[5:10] = 1
    perfect = metrics.evaluate(labels, np.where(labels, 1.0, 0.0), 0.5)
    empty = metrics.evaluate(labels, np.zeros(20), 0.5)
    half_scores = np.zeros(20)
    half_scores[5:8] = 1.0
    half = metrics.evaluate(labels, half_scores, 0.5)
    result = metrics.aggregate({"perfect": perfect, "empty": empty, "half": half})
    for block in ("point", "event", "macro", "median"):
        assert block in result
    for key in ("precision", "recall", "f1"):
        assert key in result["macro"]
        assert key in result["median"]
    for key in ("event_precision", "event_recall", "fbeta"):
        assert key in result["median"]
    # median берёт средний по значению канал, а не взвешивает по числу точек
    values = sorted([perfect["point"]["f1"], empty["point"]["f1"], half["point"]["f1"]])
    assert result["median"]["f1"] == values[1]
    assert 0.0 <= result["median"]["fbeta"] <= 1.0
    assert result["median"]["roc_auc"] is not None
