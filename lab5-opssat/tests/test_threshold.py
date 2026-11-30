# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np

from src import threshold


def test_quantile_threshold_ignores_nan():
    scores = np.array([np.nan, 1.0, 2.0, 3.0, 4.0])
    assert threshold.quantile_threshold(scores, 0.5) == 2.5


def test_fill_invalid_replaces_nan_with_fallback():
    scores = np.array([np.nan, 1.0, np.inf])
    filled = threshold.fill_invalid(scores, 0.5)
    assert np.allclose(filled, [0.5, 1.0, 0.5])


def test_dynamic_threshold_is_causal():
    scores = np.abs(np.random.default_rng(1).normal(size=600))
    first = threshold.dynamic_threshold(scores, 1.0, window=50, k=3.0)
    changed = scores.copy()
    changed[400:] += 100
    second = threshold.dynamic_threshold(changed, 1.0, window=50, k=3.0)
    assert np.allclose(first[:400], second[:400])
    assert not np.allclose(first[430:], second[430:])


def test_dynamic_threshold_non_negative():
    scores = np.zeros(100)
    result = threshold.dynamic_threshold(scores, 0.0, window=20, k=3.0)
    assert (result >= 0).all()
