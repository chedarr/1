"""LSTM-автоэнкодер: сжатие окна в вектор и покадровое восстановление."""
from __future__ import annotations

import tensorflow as tf


def build_lstm_ae(window: int, n_features: int, latent: int = 16) -> tf.keras.Model:
    inputs = tf.keras.layers.Input(shape=(window, n_features), name="window")
    x = tf.keras.layers.LSTM(latent, activation="tanh", name="encoder")(inputs)
    x = tf.keras.layers.RepeatVector(window)(x)
    x = tf.keras.layers.LSTM(latent, activation="tanh", return_sequences=True, name="decoder")(x)
    outputs = tf.keras.layers.TimeDistributed(
        tf.keras.layers.Dense(n_features, activation="tanh"), name="reconstruction"
    )(x)
    return tf.keras.Model(inputs, outputs, name="lstm_ae")
