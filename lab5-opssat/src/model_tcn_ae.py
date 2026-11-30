"""TCN-AE: три причинных residual-блока и latent-вектор."""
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


def build_tcn_ae(window: int, n_features: int, latent: int = 16) -> tf.keras.Model:
    inputs = tf.keras.layers.Input(shape=(window, n_features), name="window")
    x = _tcn_block(inputs, 64, 1, "tcn1")
    x = _tcn_block(x, 64, 2, "tcn2")
    x = _tcn_block(x, 128, 4, "tcn3")
    x = tf.keras.layers.GlobalAveragePooling1D(name="pool")(x)
    x = tf.keras.layers.Dense(latent, activation="relu", name="latent")(x)
    x = tf.keras.layers.Dense(window * n_features, activation="relu")(x)
    outputs = tf.keras.layers.Reshape((window, n_features), name="reconstruction")(x)
    return tf.keras.Model(inputs, outputs, name="tcn_ae")
