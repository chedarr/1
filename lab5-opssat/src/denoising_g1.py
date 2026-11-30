# -*- coding: utf-8 -*-
"""Denoising wrapper for the Round G(1) autoencoder."""
from __future__ import annotations

from src.multiscale_tcn_bigru_ae import build_g1


def build_denoising(window: int, n_features: int, latent: int = 16,
                    hidden: int = 32, sigma: float = 0.05):
    return build_g1(window, n_features, latent=latent, hidden=hidden,
                    denoising_sigma=sigma)
