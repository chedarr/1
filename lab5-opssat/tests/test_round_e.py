# -*- coding: utf-8 -*-
"""Protocol tests for Round E: per-timestep Top-5 scoring."""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_round_e  # noqa: E402
from src.threshold import quantile_threshold  # noqa: E402


def test_per_timestep_score_is_not_window_mean() -> None:
    err = np.array(
        [[[10.0, 1.0, 1.0, 1.0, 1.0, 0.0],
          [0.0, 2.0, 2.0, 2.0, 2.0, 100.0]]]
    )
    score = run_round_e.topk_per_timestep(err, k=5)
    assert score.shape == (1, 2)
    assert np.allclose(score[0], [2.8, 21.6])
    # A window-level mean would give the same value to both timesteps.
    assert not np.isclose(score[0, 0], score[0, 1])


def test_top5_is_per_timestep_not_per_window() -> None:
    err = np.ones((1, 3, 6), dtype=float)
    err[0, 0] = [9.0, 8.0, 7.0, 6.0, 5.0, 4.0]
    err[0, 1] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    err[0, 2] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    score = run_round_e.topk_per_timestep(err, k=5)
    assert np.allclose(score[0], [7.0, 0.0, 4.0])
    # Window-level Top-5 would mix timesteps and produce equal or reordered values.
    assert score[0, 0] > score[0, 2] > score[0, 1]


def test_threshold_selection_uses_validation_only() -> None:
    val = np.linspace(0.0, 1.0, 1000)
    test = np.linspace(100.0, 200.0, 1000)
    threshold = quantile_threshold(val, 0.99)
    assert np.isclose(threshold, np.quantile(val, 0.99))
    assert threshold < 100.0

    source = inspect.getsource(run_round_e.run_seed)
    assert run_round_e.__dict__["quantile_threshold"] is quantile_threshold
    assert "quantile_threshold(val_score, 0.99)" in source
    assert "quantile_threshold(test_score" not in source


def test_score_function_uses_topk_per_timestep() -> None:
    rng = np.random.default_rng(7)
    array = rng.random((run_round_e.WINDOW + 2, 6)).astype(np.float32)

    class ZeroModel:
        def predict(self, chunk, verbose=0):
            return np.zeros_like(chunk)

    score = run_round_e.timestep_topk_score(ZeroModel(), array, stride=1)
    starts = np.arange(len(array) - run_round_e.WINDOW + 1)
    expected = np.zeros(len(array))
    counts = np.zeros(len(array))
    for start in starts:
        per_t = np.sort(array[start : start + run_round_e.WINDOW] ** 2, axis=1)[:, -5:].mean(axis=1)
        expected[start : start + run_round_e.WINDOW] += per_t
        counts[start : start + run_round_e.WINDOW] += 1
    expected /= counts
    assert np.allclose(score, expected)
    # Same data, but a window-mean score would be constant per window.
    assert not np.isclose(score.mean(), (array ** 2).mean())


def test_baseline_same_protocol() -> None:
    rng = np.random.default_rng(42)
    train = rng.normal(size=(140, 8)).astype(np.float32)
    val = rng.normal(size=(70, 8)).astype(np.float32)
    test = rng.normal(size=(70, 8)).astype(np.float32)
    out = run_round_e.baseline_scores(train, val, test)
    for name in ("robust_z", "persistence", "pca"):
        for split, expected in (("val", 70), ("test", 70)):
            score = np.asarray(out[name][split])
            assert score.shape == (expected,)
            assert np.isfinite(score).all()
            assert (score >= 0).all()
    assert out["persistence"]["test"][0] == 0.0
