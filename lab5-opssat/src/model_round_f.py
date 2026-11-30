# -*- coding: utf-8 -*-
"""Round F reconstruction-only autoencoders.

Every model maps (T, F) -> (T, F). No prediction head, no future inputs.
Architectures follow the Round F TZ: A1 LSTM, A2 Conv1D, A3 TCN, A4 Hybrid
TCN-LSTM. Window length is part of the graph.
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers


def _tcn_block(x, filters: int, dilation: int, name: str):
    y = layers.Conv1D(
        filters, 3, padding="causal", dilation_rate=dilation, activation="relu",
        name=f"{name}_conv1",
    )(x)
    y = layers.Conv1D(
        filters, 3, padding="causal", dilation_rate=dilation, activation="relu",
        name=f"{name}_conv2",
    )(y)
    if x.shape[-1] != filters:
        x = layers.Conv1D(filters, 1, padding="same", name=f"{name}_skip")(x)
    return layers.Add(name=f"{name}_add")([x, y])


def build_a1_lstm(window: int, n_features: int, latent: int = 16) -> tf.keras.Model:
    inputs = layers.Input((window, n_features), name="input")
    x = layers.LSTM(64, name="encoder_lstm")(inputs)
    x = layers.Dense(latent, activation="relu", name="latent")(x)
    x = layers.RepeatVector(window, name="repeat")(x)
    x = layers.LSTM(64, return_sequences=True, name="decoder_lstm")(x)
    outputs = layers.TimeDistributed(
        layers.Dense(n_features), name="output"
    )(x)
    return tf.keras.Model(inputs, outputs, name=f"a1_lstm_l{latent}_t{window}")


def build_a2_conv1d(window: int, n_features: int, latent: int = 16) -> tf.keras.Model:
    if window % 4 != 0:
        raise ValueError(f"Conv1D-AE requires window divisible by 4, got {window}")
    inputs = layers.Input((window, n_features), name="input")
    x = layers.Conv1D(32, 3, padding="same", activation="relu", name="enc_conv1")(inputs)
    x = layers.MaxPool1D(2, name="enc_pool1")(x)
    x = layers.Conv1D(64, 3, padding="same", activation="relu", name="enc_conv2")(x)
    x = layers.MaxPool1D(2, name="enc_pool2")(x)
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(latent, activation="relu", name="latent")(x)
    x = layers.Dense((window // 4) * 64, activation="relu", name="dec_dense")(x)
    x = layers.Reshape((window // 4, 64), name="dec_reshape")(x)
    x = layers.Conv1DTranspose(64, 3, strides=2, padding="same", activation="relu",
                               name="dec_deconv1")(x)
    x = layers.Conv1DTranspose(32, 3, strides=2, padding="same", activation="relu",
                               name="dec_deconv2")(x)
    outputs = layers.Conv1D(n_features, 3, padding="same", name="output")(x)
    return tf.keras.Model(inputs, outputs, name=f"a2_conv1d_l{latent}_t{window}")


def build_a3_tcn(window: int, n_features: int, latent: int = 16) -> tf.keras.Model:
    inputs = layers.Input((window, n_features), name="input")
    x = layers.Conv1D(64, 3, padding="causal", activation="relu", name="stem")(inputs)
    x = _tcn_block(x, 64, 1, "enc1")
    x = _tcn_block(x, 64, 2, "enc2")
    x = _tcn_block(x, 128, 4, "enc3")
    x = layers.GlobalAveragePooling1D(name="gap")(x)
    x = layers.Dense(latent, activation="relu", name="latent")(x)
    x = layers.Dense(window * 32, activation="relu", name="dec_dense")(x)
    x = layers.Reshape((window, 32), name="dec_reshape")(x)
    x = layers.Conv1D(64, 3, padding="same", activation="relu", name="dec_conv1")(x)
    x = layers.Conv1D(64, 3, padding="same", activation="relu", name="dec_conv2")(x)
    outputs = layers.Conv1D(n_features, 3, padding="same", name="output")(x)
    return tf.keras.Model(inputs, outputs, name=f"a3_tcn_l{latent}_t{window}")


def build_a4_hybrid(window: int, n_features: int, latent: int = 16) -> tf.keras.Model:
    inputs = layers.Input((window, n_features), name="input")
    x = layers.Conv1D(64, 3, padding="causal", activation="relu", name="stem")(inputs)
    x = _tcn_block(x, 64, 1, "enc1")
    x = _tcn_block(x, 64, 2, "enc2")
    x = layers.LSTM(32, name="encoder_lstm")(x)
    x = layers.Dense(latent, activation="relu", name="latent")(x)
    x = layers.Dense(window * 32, activation="relu", name="dec_dense")(x)
    x = layers.Reshape((window, 32), name="dec_reshape")(x)
    x = layers.Conv1D(64, 3, padding="same", activation="relu", name="dec_conv1")(x)
    x = layers.Conv1D(64, 3, padding="same", activation="relu", name="dec_conv2")(x)
    outputs = layers.Conv1D(n_features, 3, padding="same", name="output")(x)
    return tf.keras.Model(inputs, outputs, name=f"a4_hybrid_l{latent}_t{window}")


BUILDERS = {
    "a1_lstm": build_a1_lstm,
    "a2_conv1d": build_a2_conv1d,
    "a3_tcn": build_a3_tcn,
    "a4_hybrid": build_a4_hybrid,
}


def build_architecture(name: str, window: int, n_features: int, latent: int = 16):
    if name not in BUILDERS:
        raise ValueError(f"unknown architecture {name}")
    return BUILDERS[name](window, n_features, latent)
