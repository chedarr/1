# -*- coding: utf-8 -*-
"""A4-v2 candidates C-1 and C-2.

Both are reconstruction-only models.  They never see test data.  C-1 adds one
residual TCN block and a global overlapping-window consistency objective.
C-2 adds a Gaussian latent bottleneck and a KL term.
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

from src.model_round_f import _tcn_block


def _decoder(z, window: int, n_features: int, prefix: str = "dec"):
    x = layers.Dense(
        window * 32, activation="relu", use_bias=True,
        kernel_initializer="glorot_uniform", name=f"{prefix}_dense",
    )(z)
    x = layers.Reshape((window, 32), name=f"{prefix}_reshape")(x)
    x = layers.Conv1D(
        64, 3, padding="same", activation="relu", use_bias=True,
        kernel_initializer="glorot_uniform", name=f"{prefix}_conv1",
    )(x)
    x = layers.Conv1D(
        64, 3, padding="same", activation="relu", use_bias=True,
        kernel_initializer="glorot_uniform", name=f"{prefix}_conv2",
    )(x)
    return layers.Conv1D(
        n_features, 3, padding="same", use_bias=True,
        kernel_initializer="glorot_uniform", name=f"{prefix}_output",
    )(x)


class C1Model(tf.keras.Model):
    """A4 + TCN(d=4), reconstruction + global consistency loss."""

    def __init__(self, window: int, n_features: int, latent: int = 16,
                 consistency_weight: float = 0.1, train_stride: int = 4):
        super().__init__(name=f"a4_v2_c1_l{latent}_t{window}")
        self.window = int(window)
        self.n_features = int(n_features)
        self.latent = int(latent)
        self.consistency_weight = float(consistency_weight)
        self.train_stride = int(train_stride)

        inputs = layers.Input((window, n_features), name="input")
        x = layers.Conv1D(64, 3, padding="causal", activation="relu",
                          name="stem")(inputs)
        x = _tcn_block(x, 64, 1, "enc1")
        x = _tcn_block(x, 64, 2, "enc2")
        x = _tcn_block(x, 64, 4, "enc3")
        x = layers.LSTM(32, name="encoder_lstm")(x)
        z = layers.Dense(latent, activation="relu", name="latent")(x)
        outputs = _decoder(z, window, n_features, "dec")
        self.encoder = tf.keras.Model(inputs, z, name="c1_encoder")
        self.full = tf.keras.Model(inputs, outputs, name="c1_full")

    def call(self, inputs, training=False):
        return self.full(inputs, training=training)

    def consistency_loss(self, x_hat):
        n = tf.shape(x_hat)[0]
        total = tf.constant(0.0, dtype=tf.float32)
        total_pairs = tf.constant(0.0, dtype=tf.float32)
        max_d = (self.window - 1) // self.train_stride
        for d in range(1, max_d + 1):
            overlap = self.window - self.train_stride * d
            if overlap <= 0:
                break
            a = x_hat[:-d, self.train_stride * d:, :]
            b = x_hat[d:, :overlap, :]
            diff = tf.square(a - b)
            pair_mean = tf.reduce_mean(diff, axis=[1, 2])
            total = total + tf.reduce_sum(pair_mean)
            total_pairs = total_pairs + tf.cast(n - d, tf.float32)
        return total / tf.maximum(total_pairs, 1.0)

    def train_step(self, data):
        x = data[0] if isinstance(data, (tuple, list)) else data
        with tf.GradientTape() as tape:
            x_hat = self(x, training=True)
            recon = tf.reduce_mean(tf.square(x - x_hat))
            cons = self.consistency_loss(x_hat)
            loss = recon + self.consistency_weight * cons
        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        return {"loss": loss, "recon": recon, "cons": cons}

    def test_step(self, data):
        x = data[0] if isinstance(data, (tuple, list)) else data
        x_hat = self(x, training=False)
        recon = tf.reduce_mean(tf.square(x - x_hat))
        return {"loss": recon, "recon": recon}


class C2Model(tf.keras.Model):
    """A4 encoder with Gaussian latent; reconstruction + KL."""

    def __init__(self, window: int, n_features: int, latent: int = 16,
                 beta: float = 0.001, sample_seed: int = 42):
        super().__init__(name=f"a4_v2_c2_l{latent}_t{window}")
        self.window = int(window)
        self.n_features = int(n_features)
        self.latent = int(latent)
        self.beta = float(beta)
        self.sample_seed = int(sample_seed)
        self._sample_step = tf.Variable(0, trainable=False, dtype=tf.int64)

        inputs = layers.Input((window, n_features), name="input")
        x = layers.Conv1D(64, 3, padding="causal", activation="relu",
                          name="stem")(inputs)
        x = _tcn_block(x, 64, 1, "enc1")
        x = _tcn_block(x, 64, 2, "enc2")
        x = layers.LSTM(32, name="encoder_lstm")(x)
        mu = layers.Dense(latent, activation=None, name="latent_mu")(x)
        logvar = layers.Dense(latent, activation=None, name="latent_logvar")(x)
        self.encoder = tf.keras.Model(inputs, [mu, logvar], name="c2_encoder")

        z_input = layers.Input((latent,), name="z")
        recon = _decoder(z_input, window, n_features, "dec")
        self.decoder = tf.keras.Model(z_input, recon, name="c2_decoder")

    def encode(self, inputs):
        return self.encoder(inputs, training=False)

    def sample(self, mu, logvar, training: bool):
        if not training:
            return mu
        eps = tf.random.stateless_normal(
            tf.shape(mu), seed=[self.sample_seed, self._sample_step],
            dtype=tf.float32,
        )
        self._sample_step.assign_add(1)
        return mu + tf.exp(0.5 * logvar) * eps

    def forward(self, inputs, training: bool = False):
        mu, logvar = self.encoder(inputs, training=training)
        z = self.sample(mu, logvar, training)
        recon = self.decoder(z, training=training)
        return recon, mu, logvar

    def call(self, inputs, training=False):
        recon, _, _ = self.forward(inputs, training=training)
        return recon

    def train_step(self, data):
        x = data[0] if isinstance(data, (tuple, list)) else data
        with tf.GradientTape() as tape:
            recon_x, mu, logvar = self.forward(x, training=True)
            recon = tf.reduce_mean(tf.square(x - recon_x))
            kl_per_sample = -0.5 * tf.reduce_sum(
                1.0 + logvar - tf.square(mu) - tf.exp(logvar), axis=1
            )
            kl = tf.reduce_mean(kl_per_sample)
            loss = recon + self.beta * kl
        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        return {"loss": loss, "recon": recon, "kl": kl}

    def test_step(self, data):
        x = data[0] if isinstance(data, (tuple, list)) else data
        recon_x, _, _ = self.forward(x, training=False)
        recon = tf.reduce_mean(tf.square(x - recon_x))
        return {"loss": recon, "recon": recon}


def build_c1(window: int, n_features: int, latent: int = 16,
             consistency_weight: float = 0.1, train_stride: int = 4):
    return C1Model(window, n_features, latent, consistency_weight, train_stride)


def build_c2(window: int, n_features: int, latent: int = 16,
             beta: float = 0.001, sample_seed: int = 42):
    return C2Model(window, n_features, latent, beta, sample_seed)
