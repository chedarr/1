# -*- coding: utf-8 -*-
"""Multi-Scale Residual TCN-BiGRU autoencoder for Round G(1).

Encoder: three parallel causal TCN branches (kernels 3/5/9, dilations 1/2/4),
each with a residual shortcut, concatenated and projected, then a BiGRU(16)
and a 1x1 projection to a T x 16 latent sequence. The decoder mirrors the
branch structure without skip connections and reconstructs T x F.
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers


@tf.keras.utils.register_keras_serializable(package="g1")
class BranchSoftmax(layers.Layer):
    """Softmax across a list of branch logits, one weight per branch."""

    def call(self, inputs):
        logits = tf.concat(inputs, axis=-1)
        weights = tf.nn.softmax(logits, axis=-1)
        return tf.split(weights, len(inputs), axis=-1)

    def get_config(self):
        return {}


def _branch(x, filters: int, kernel: int, dilation: int, name: str):
    shortcut = x
    if int(shortcut.shape[-1]) != filters:
        shortcut = layers.Conv1D(filters, 1, padding="same", name=f"{name}_shortcut")(shortcut)
    y = layers.Conv1D(
        filters, kernel, padding="causal", dilation_rate=dilation,
        activation="relu", name=f"{name}_conv",
    )(x)
    y = layers.Add(name=f"{name}_add")([shortcut, y])
    return layers.Activation("relu", name=f"{name}_relu")(y)


def build_msr(window: int, n_features: int, latent: int = 16,
              hidden: int = 32, denoising_sigma: float = 0.0,
              fusion: str = "concat", layer_norm: bool = False) -> tf.keras.Model:
    inputs = layers.Input(shape=(window, n_features), name="input")
    x = inputs
    if denoising_sigma and denoising_sigma > 0:
        x = layers.GaussianNoise(denoising_sigma, name="gaussian_noise")(x)

    branches = [
        _branch(x, hidden, 3, 1, "enc_k3_d1"),
        _branch(x, hidden, 5, 2, "enc_k5_d2"),
        _branch(x, hidden, 9, 4, "enc_k9_d4"),
    ]
    if fusion == "gated":
        cat = layers.Concatenate(name="gated_concat")(branches)
        logits = [
            layers.Conv1D(1, 1, padding="same", name=f"gated_logit_{i}")(cat)
            for i in range(len(branches))
        ]
        weights = BranchSoftmax(name="gated_softmax")(logits)
        fused = layers.Add(name="gated_weighted_sum")(
            [layers.Multiply(name=f"gated_mul_{i}")([branch, weight])
             for i, (branch, weight) in enumerate(zip(branches, weights))]
        )
        h0 = layers.Conv1D(hidden, 1, padding="same",
                           name="gated_input_projection")(x)
        x = layers.Add(name="gated_residual_add")([fused, h0])
        x = layers.Activation("relu", name="gated_relu")(x)
    elif fusion == "concat":
        x = layers.Concatenate(name="enc_concat")(branches)
        x = layers.Conv1D(3 * hidden, 1, padding="same", activation="relu",
                          name="enc_projection")(x)
    else:
        raise ValueError(f"unknown fusion: {fusion}")
    x = layers.Bidirectional(
        layers.GRU(16, return_sequences=True), name="enc_bigru"
    )(x)
    if layer_norm:
        x = layers.LayerNormalization(name="enc_bigru_norm")(x)
    latent_seq = layers.Conv1D(latent, 1, padding="same", name="latent")(x)

    y = layers.Conv1D(32, 1, padding="same", activation="relu",
                      name="dec_projection")(latent_seq)
    y = layers.Bidirectional(
        layers.GRU(16, return_sequences=True), name="dec_bigru"
    )(y)
    y = layers.Conv1D(3 * hidden, 1, padding="same", activation="relu",
                      name="dec_branch_projection")(y)
    dec = [
        layers.Conv1D(hidden, 3, padding="same", dilation_rate=1,
                      activation="relu", name="dec_k3_d1")(y),
        layers.Conv1D(hidden, 5, padding="same", dilation_rate=2,
                      activation="relu", name="dec_k5_d2")(y),
        layers.Conv1D(hidden, 9, padding="same", dilation_rate=4,
                      activation="relu", name="dec_k9_d4")(y),
    ]
    y = layers.Concatenate(name="dec_concat")(dec)
    outputs = layers.Conv1D(n_features, 1, padding="same", name="output")(y)
    return tf.keras.Model(inputs, outputs, name="msr_tcn_bigru_ae")


def build_g1(window: int, n_features: int, latent: int = 16,
             hidden: int = 32, denoising_sigma: float = 0.0,
             fusion: str = "concat", layer_norm: bool = False):
    return build_msr(window, n_features, latent=latent, hidden=hidden,
                     denoising_sigma=denoising_sigma, fusion=fusion,
                     layer_norm=layer_norm)
