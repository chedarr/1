# -*- coding: utf-8 -*-
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import json  # noqa: E402

from src.multiscale_tcn_bigru_ae import build_g1  # noqa: E402


def test_gated_fusion_softmax_g1():
    model = build_g1(64, 10, latent=4, hidden=8, fusion="gated", layer_norm=True)
    branch = model.get_layer("gated_softmax")
    assert len(branch.output) == 3
    x = np.random.default_rng(42).normal(size=(2, 64, 10)).astype("float32")
    y = model.predict(x, verbose=0)
    assert y.shape == (2, 64, 10)
    # Branch weights are concatenated for the exact sum check.
    stacked = keras.layers.Concatenate(axis=-1)(branch.output)
    sub = keras.Model(inputs=model.input, outputs=stacked)
    w = sub.predict(x, verbose=0)
    assert w.shape == (2, 64, 3)
    assert np.allclose(w.sum(axis=-1), 1.0, atol=1e-6)


def test_gated_fusion_residual_from_h0_g1():
    model = build_g1(64, 10, latent=4, hidden=8, fusion="gated", layer_norm=False)
    h0 = model.__class__(
        inputs=model.input,
        outputs=model.get_layer("gated_input_projection").output,
    ).predict(np.zeros((1, 64, 10), dtype="float32"), verbose=0)
    weighted = model.__class__(
        inputs=model.input,
        outputs=model.get_layer("gated_weighted_sum").output,
    ).predict(np.zeros((1, 64, 10), dtype="float32"), verbose=0)
    fused = model.__class__(
        inputs=model.input,
        outputs=model.get_layer("gated_residual_add").output,
    ).predict(np.zeros((1, 64, 10), dtype="float32"), verbose=0)
    assert h0.shape == weighted.shape == fused.shape == (1, 64, 8)
    assert np.allclose(fused, weighted + h0, atol=1e-6)
    kernel = model.get_layer("gated_input_projection").kernel
    assert kernel.shape == (1, 10, 8)


def test_n_params_two_fusions_g1():
    concat = build_g1(64, 175, latent=16, hidden=32, fusion="concat")
    gated = build_g1(64, 175, latent=16, hidden=32, fusion="gated", layer_norm=True)
    assert concat.count_params() == 210783
    assert gated.count_params() == 201314
    assert gated.count_params() / concat.count_params() == 0.9551 or abs(
        gated.count_params() / concat.count_params() - 0.9551
    ) < 5e-4


def _load(name):
    path = ROOT / "json" / "round_g1" / name
    return json.loads(path.read_text(encoding="utf-8"))


def test_gated_fusion_sensitivity_only_g1():
    pri = _load("primary_comparison_g1.json")
    assert pri["gated_fusion_sensitivity_only"] is True
    assert pri["gated_fusion_primary"] is False
    assert pri["primary"] == "multiscale_concatenation_vs_a4_mean"


def test_fusion_primary_concatenation_g1():
    arch = _load("architecture_params_g1.json")
    assert arch["fusion_primary"] == "concatenation_projection"
    assert arch["fusion_sensitivity"] == "gated_softmax"
    assert arch["n_params_concatenation"]["175"] == 210783


def test_denoising_skipped_g1():
    dec = _load("decisions_log.json")
    assert dec["auto_start_denoising"] is False
    assert dec["denoising_in_g1"] is False
    assert dec["denoising_skip_reason"] == "replaced_by_gated_fusion_sensitivity"
    assert dec["finalizer_expected_weights"] == 729
    skip = _load("denoising_skipped.json")
    assert skip["denoising_skipped"] is True
    assert skip["replaced_with"] == "multiscale_comparable_gated_fusion"
    plan = _load("final_test_evaluation_plan_g1.json")
    assert plan["denoising_excluded"] is True
    assert "denoising" not in plan["configs"]
