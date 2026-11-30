"""Vanilla autoencoder для окон (window, n_features)."""
from __future__ import annotations

import tensorflow as tf


def build_vanilla_ae(window: int, n_features: int, latent: int = 16) -> tf.keras.Model:
    inputs = tf.keras.layers.Input(shape=(window, n_features), name="window")
    x = tf.keras.layers.Flatten()(inputs)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dense(latent, activation="relu", name="latent")(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    outputs = tf.keras.layers.Dense(window * n_features, activation="tanh")(x)
    outputs = tf.keras.layers.Reshape((window, n_features))(outputs)
    return tf.keras.Model(inputs, outputs, name="vanilla_ae")
