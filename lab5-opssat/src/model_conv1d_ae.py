"""Conv1D-AE: свёрточный автоэнкодер для окон (window, features)."""
from __future__ import annotations

import tensorflow as tf


def build_conv1d_ae(
    window: int, n_features: int, latent: int = 16, dropout: float = 0.0
) -> tf.keras.Model:
    inputs = tf.keras.layers.Input(shape=(window, n_features), name="window")
    x = tf.keras.layers.Conv1D(32, 3, padding="same", activation="relu", name="conv1")(inputs)
    x = tf.keras.layers.Conv1D(64, 5, padding="same", activation="relu", name="conv2")(x)
    x = tf.keras.layers.Conv1D(
        128, 3, padding="same", dilation_rate=2, activation="relu", name="conv3"
    )(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(latent, activation="relu", name="latent")(x)
    if dropout and dropout > 0:
        x = tf.keras.layers.Dropout(float(dropout), name="latent_dropout")(x)
    x = tf.keras.layers.Dense(window * n_features, activation="relu")(x)
    outputs = tf.keras.layers.Reshape((window, n_features), name="reconstruction")(x)
    return tf.keras.Model(inputs, outputs, name="conv1d_ae")
