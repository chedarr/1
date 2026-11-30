# -*- coding: utf-8 -*-
"""Smoke-тесты архитектур rewrite на синтетическом окне."""
from __future__ import annotations

import numpy as np

from src.model_conv1d_ae import build_conv1d_ae
from src.model_hybrid import build_hybrid
from src.model_tcn_ae import build_tcn_ae


def _batch():
    rng = np.random.default_rng(42)
    return rng.normal(size=(2, 64, 5)).astype(np.float32)


def test_conv1d_ae_shape():
    model = build_conv1d_ae(64, 5, latent=16)
    out = model.predict(_batch(), verbose=0)
    assert out.shape == (2, 64, 5)
    assert model.count_params() > 0


def test_conv1d_ae_ablation_windows():
    rng = np.random.default_rng(7)
    for window in (32, 128):
        batch = rng.normal(size=(2, window, 5)).astype(np.float32)
        model = build_conv1d_ae(window, 5, latent=16)
        out = model.predict(batch, verbose=0)
        assert out.shape == (2, window, 5)


def test_tcn_ae_shape():
    model = build_tcn_ae(64, 5, latent=16)
    out = model.predict(_batch(), verbose=0)
    assert out.shape == (2, 64, 5)


def test_tcn_ae_ablation_windows():
    rng = np.random.default_rng(11)
    for window in (32, 128):
        batch = rng.normal(size=(2, window, 5)).astype(np.float32)
        model = build_tcn_ae(window, 5, latent=16)
        out = model.predict(batch, verbose=0)
        assert out.shape == (2, window, 5)


def test_hybrid_outputs_reconstruction_and_prediction():
    model = build_hybrid(64, 5, latent=16)
    recon, pred = model.predict(_batch(), verbose=0)
    assert recon.shape == (2, 64, 5)
    assert pred.shape == (2, 5)
    assert np.isfinite(recon).all() and np.isfinite(pred).all()


def test_hybrid_dropout_is_applied_after_latent():
    model = build_hybrid(64, 5, latent=16, dropout=0.3)
    dropout_layers = [layer for layer in model.layers if layer.__class__.__name__ == "Dropout"]
    assert len(dropout_layers) == 1
    assert dropout_layers[0].rate == 0.3
    recon, pred = model.predict(_batch(), verbose=0)
    assert recon.shape == (2, 64, 5)
    assert pred.shape == (2, 5)


def test_hybrid_ablation_windows():
    rng = np.random.default_rng(13)
    for window in (32, 128):
        batch = rng.normal(size=(2, window, 5)).astype(np.float32)
        model = build_hybrid(window, 5, latent=16)
        recon, pred = model.predict(batch, verbose=0)
        assert recon.shape == (2, window, 5)
        assert pred.shape == (2, 5)
