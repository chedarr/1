# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np

from src.windows import (
    first_valid,
    make_windows,
    point_reconstruction_scores,
    reconstruction_scores,
)


def test_make_windows_shape_and_stride():
    array = np.arange(20, dtype=float).reshape(10, 2)
    windows = make_windows(array, window=4, stride=2)
    assert windows.shape == (4, 4, 2)
    assert np.array_equal(windows[0], array[0:4])
    assert np.array_equal(windows[1], array[2:6])


def test_make_windows_too_short():
    array = np.zeros((3, 5), dtype=float)
    assert make_windows(array, window=4, stride=1).shape == (0, 4, 5)


def test_reconstruction_scores_identity_is_zero():
    rng = np.random.default_rng(0)
    array = rng.normal(size=(60, 4)).astype(np.float32)
    scores = reconstruction_scores(lambda batch: batch, array, window=8, stride=2)
    assert np.isfinite(scores).all()
    assert np.nanmax(np.abs(scores)) < 1e-6
    assert first_valid(scores) == 0

    sparse = reconstruction_scores(lambda batch: batch, array, window=8, stride=9)
    assert np.isnan(sparse[8])


def test_reconstruction_scores_detects_spike():
    array = np.zeros((40, 2), dtype=np.float32)
    array[20, :] = 5.0

    def predict(batch: np.ndarray) -> np.ndarray:
        return np.zeros_like(batch)

    scores = reconstruction_scores(predict, array, window=8, stride=1)
    assert scores[20] > 0
    assert scores[0] == 0


def test_point_reconstruction_scores_only_last_point():
    array = np.zeros((40, 2), dtype=np.float32)
    array[20, :] = 5.0

    def predict(batch: np.ndarray) -> np.ndarray:
        return np.zeros_like(batch)

    scores = point_reconstruction_scores(predict, array, window=8)
    assert np.isnan(scores[:7]).all()
    assert scores[7] == 0
    assert scores[19] == 0
    assert scores[20] > 0
    assert scores[21] == 0


def test_point_reconstruction_scores_identity_is_zero():
    rng = np.random.default_rng(0)
    array = rng.normal(size=(20, 3)).astype(np.float32)
    scores = point_reconstruction_scores(lambda batch: batch, array, window=5)
    assert np.isfinite(scores[4:]).all()
    assert np.isnan(scores[:4]).all()
    assert np.nanmax(np.abs(scores)) < 1e-6

    scores, matrix = point_reconstruction_scores(
        lambda batch: batch, array, window=5, return_matrix=True
    )
    assert matrix.shape == array.shape
    assert np.isnan(matrix[:4]).all()
