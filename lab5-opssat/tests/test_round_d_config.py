# -*- coding: utf-8 -*-
"""Round D pre-registration checks."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_round_d_config_fixed_before_training():
    payload = json.loads((ROOT / "json" / "primary_config_round_d.json").read_text(encoding="utf-8"))
    assert payload["round"] == "D"
    assert payload["architecture"] == "hybrid_tcn_lstm"
    assert payload["loss"] == "mad"
    assert payload["latent"] == 16
    assert payload["dropout"] == 0.3
    assert payload["score"] == "top_k_features"
    assert payload["k"] == 5
    assert payload["threshold"] == "q99_validation"
    assert payload["window"] == 64
    assert payload["train_stride"] == 4
    assert payload["test_stride"] == 8
    assert payload["seed"] == 42
    assert payload["seeds_for_ci"] == [42, 123, 456]
    assert payload["fixed_at"]


def test_score_bundle_topk_is_not_mean():
    """Top-5 по признакам не должен схлопываться в mean reconstruction score."""
    from scripts.run_rewrite import score_bundle

    errors = np.arange(1, 11, dtype=np.float32).reshape(1, 10)
    weights = np.ones(10, dtype=np.float32)
    median = np.zeros(10, dtype=np.float32)
    scale = np.ones(10, dtype=np.float32)
    bundle = score_bundle(errors, weights, median, scale)
    assert not np.allclose(bundle["mean"], bundle["top5"])
    assert not np.allclose(bundle["top3"], bundle["top5"])
    assert bundle["top5"][0] > bundle["mean"][0]
