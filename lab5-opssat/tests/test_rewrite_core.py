# -*- coding: utf-8 -*-
"""Тесты новых модулей rewrite: причинные признаки, score и калибровка."""
from __future__ import annotations

import numpy as np

from src.calibration_rewrite import (
    calibrate,
    conformal_threshold,
    evt_threshold,
    hysteresis_mask,
)
from src.features_rewrite import build_temporal_features
from src.scoring import hybrid_score, topk_score


def test_temporal_features_are_causal_and_sevenfold():
    values = np.arange(24, dtype=np.float32).reshape(12, 2)
    features = build_temporal_features(values, width=5)
    assert features.shape == (12, 14)

    changed = values.copy()
    changed[8:] = 999.0
    changed_features = build_temporal_features(changed, width=5)
    np.testing.assert_allclose(features[:8], changed_features[:8], rtol=0, atol=0)


def test_topk_score_uses_largest_errors():
    errors = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]], dtype=np.float32)
    np.testing.assert_allclose(topk_score(errors, k=3), [4.0])
    np.testing.assert_allclose(topk_score(errors, k=99), [3.0])


def test_hysteresis_drops_short_and_keeps_long():
    scores = np.zeros(20, dtype=np.float64)
    scores[2:8] = 10.0
    scores[10:12] = 10.0
    mask = hysteresis_mask(scores, high=5.0, low=2.0, min_duration=5)
    assert mask[2:8].all()
    assert not mask[10:12].any()
    assert int(mask.sum()) == 6


def test_calibration_variants_are_finite_and_validation_driven():
    validation = np.linspace(0.0, 1.0, 200)
    test = np.array([0.0, 0.5, 0.99, 1.5], dtype=np.float64)

    conformal = conformal_threshold(validation, alpha=0.01)
    assert np.isfinite(conformal["value"])
    assert conformal["value"] >= 0.98

    for method in ("q99", "evt", "conformal", "hysteresis"):
        result = calibrate(validation, test, method=method)
        assert len(result["mask"]) == len(test)
        assert np.isfinite(result["high"])
        if method == "hysteresis":
            assert result["low"] is not None
            assert result["low"] <= result["high"]
    assert evt_threshold(validation)["value"] > 0


def test_hybrid_score_is_normalized_and_finite():
    recon = np.linspace(0.0, 1.0, 50)
    pred = np.linspace(1.0, 0.0, 50)
    score, payload = hybrid_score(recon, pred, alpha=0.5, beta=0.5, gamma=0.0)
    assert score.shape == recon.shape
    assert np.isfinite(score).all()
    assert payload["alpha"] == 0.5 and payload["beta"] == 0.5
