"""Hybrid TCN-LSTM: reconstruction окна и prediction следующей точки."""
from __future__ import annotations

import tensorflow as tf


def _tcn_block(x, filters: int, dilation: int, name: str):
    shortcut = x
    y = tf.keras.layers.Conv1D(
        filters, 3, padding="causal", dilation_rate=dilation, name=f"{name}_conv1"
    )(x)
    y = tf.keras.layers.Activation("relu", name=f"{name}_relu1")(y)
    y = tf.keras.layers.Conv1D(
        filters, 3, padding="causal", dilation_rate=dilation, name=f"{name}_conv2"
    )(y)
    y = tf.keras.layers.Activation("relu", name=f"{name}_relu2")(y)
    if shortcut.shape[-1] != filters:
        shortcut = tf.keras.layers.Conv1D(filters, 1, padding="same", name=f"{name}_proj")(shortcut)
    return tf.keras.layers.Add(name=f"{name}_add")([shortcut, y])


def build_hybrid(
    window: int, n_features: int, latent: int = 16, dropout: float = 0.0
) -> tf.keras.Model:
    inputs = tf.keras.layers.Input(shape=(window, n_features), name="window")
    x = _tcn_block(inputs, 64, 1, "tcn1")
    x = _tcn_block(x, 64, 2, "tcn2")
    x = tf.keras.layers.LSTM(32, activation="tanh", name="lstm")(x)
    x = tf.keras.layers.Dense(latent, activation="relu", name="latent")(x)
    if dropout and dropout > 0:
        x = tf.keras.layers.Dropout(float(dropout), name="latent_dropout")(x)

    recon = tf.keras.layers.Dense(window * n_features, activation="relu", name="recon_dense")(x)
    recon = tf.keras.layers.Reshape((window, n_features), name="reconstruction")(recon)
    pred = tf.keras.layers.Dense(n_features, name="prediction")(x)
    return tf.keras.Model(inputs, [recon, pred], name="hybrid_tcn_lstm")
