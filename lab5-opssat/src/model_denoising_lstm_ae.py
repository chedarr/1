"""Denoising LSTM-автоэнкодер: гауссов шум на входе, цель — чистый ряд."""
from __future__ import annotations

import tensorflow as tf

from src.model_lstm_ae import build_lstm_ae


def build_denoising_lstm_ae(
    window: int, n_features: int, latent: int = 16, sigma: float = 0.1
) -> tf.keras.Model:
    """Та же архитектура, что у LSTM-AE, но перед энкодером добавлен GaussianNoise."""
    inputs = tf.keras.layers.Input(shape=(window, n_features), name="window")
    noisy = tf.keras.layers.GaussianNoise(sigma, name="gaussian_noise")(inputs)
    encoder = tf.keras.layers.LSTM(latent, activation="tanh", name="encoder")(noisy)
    repeated = tf.keras.layers.RepeatVector(window)(encoder)
    decoder = tf.keras.layers.LSTM(
        latent, activation="tanh", return_sequences=True, name="decoder"
    )(repeated)
    outputs = tf.keras.layers.TimeDistributed(
        tf.keras.layers.Dense(n_features, activation="tanh"), name="reconstruction"
    )(decoder)
    model = tf.keras.Model(inputs, outputs, name="denoising_lstm_ae")
    # Явная проверка: архитектура совпадает с LSTM-AE, кроме входного шума.
    reference = build_lstm_ae(window, n_features, latent)
    if model.count_params() != reference.count_params():
        raise ValueError("denoising-модель должна совпадать по числу параметров с LSTM-AE")
    return model
