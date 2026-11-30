# -*- coding: utf-8 -*-
"""Round F-final model definitions: F-A, F-C and F-D.

No training, no data loading, no checkpoint writing. F-A and F-C share the
fixed A4 architecture. F-D adds the three causal branches and softmax gated
fusion from TZ rev.4.2 §3.2. F-B/F-E are scoring variants and have no separate
weights.
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, ops as keras_ops

from src.model_round_f import build_a4_hybrid

BRANCHES = (
    {"name": "branch1", "kernel": 3, "dilation": 1},
    {"name": "branch2", "kernel": 5, "dilation": 2},
    {"name": "branch3", "kernel": 9, "dilation": 4},
)


def mad_l1_loss(raw_mad, epsilon: float = 1e-6):
    """Mean over time and features of |x - x_hat| / max(raw_MAD, epsilon).

    `raw_mad` is a length-F vector in standardized feature space, computed on
    unique train time points and frozen before validation/test.
    """
    denominator = tf.maximum(
        tf.cast(tf.convert_to_tensor(raw_mad), tf.float32), float(epsilon)
    )

    def loss(y_true, y_pred):
        return tf.reduce_mean(
            tf.abs(tf.cast(y_true, tf.float32) - tf.cast(y_pred, tf.float32))
            / denominator
        )

    return loss


def mad_l1_metric(raw_mad, epsilon: float = 1e-6):
    """Keras metric with the same reduction as the F-C loss."""
    denominator = tf.maximum(
        tf.cast(tf.convert_to_tensor(raw_mad), tf.float32), float(epsilon)
    )

    def metric(y_true, y_pred):
        return tf.reduce_mean(
            tf.abs(tf.cast(y_true, tf.float32) - tf.cast(y_pred, tf.float32))
            / denominator
        )

    metric.__name__ = "mad_l1"
    return metric


def _branch(x, filters: int, kernel: int, dilation: int, name: str):
    y = layers.Conv1D(
        filters, kernel, padding="causal", dilation_rate=dilation,
        activation="relu", use_bias=True, kernel_initializer="glorot_uniform",
        name=f"{name}_conv1",
    )(x)
    y = layers.Conv1D(
        filters, kernel, padding="causal", dilation_rate=dilation,
        activation="relu", use_bias=True, kernel_initializer="glorot_uniform",
        name=f"{name}_conv2",
    )(y)
    return y


def build_fa(window: int, n_features: int, latent: int = 16) -> tf.keras.Model:
    """F-A control: exactly the fixed A4 reconstruction autoencoder."""
    return build_a4_hybrid(window, n_features, latent=latent)


def build_fc(window: int, n_features: int, latent: int = 16) -> tf.keras.Model:
    """F-C: same graph as F-A; only the training loss changes to MAD-L1."""
    return build_a4_hybrid(window, n_features, latent=latent)


def build_fd(window: int, n_features: int, latent: int = 16) -> tf.keras.Model:
    """F-D: multi-scale causal branches with softmax gated fusion."""
    inputs = layers.Input((window, n_features), name="input")
    branch_outputs = [
        _branch(inputs, 32, spec["kernel"], spec["dilation"], spec["name"])
        for spec in BRANCHES
    ]
    concat = layers.Concatenate(axis=-1, name="fusion_concat")(branch_outputs)
    logits = layers.Dense(
        3, use_bias=False, activation=None,
        kernel_initializer="glorot_uniform", name="fusion_gate_logits",
    )(concat)
    gates = layers.Softmax(axis=-1, name="fusion_gate_softmax")(logits)
    g1, g2, g3 = keras_ops.split(gates, 3, axis=-1)
    weighted = [
        layers.Multiply(name=f"fusion_{spec['name']}")([branch, gate])
        for spec, branch, gate in zip(BRANCHES, branch_outputs, (g1, g2, g3))
    ]
    fused = layers.Add(name="fusion_weighted_sum")(weighted)
    x = layers.Dense(
        64, activation=None, use_bias=True,
        kernel_initializer="glorot_uniform", name="projection",
    )(fused)
    x = layers.LSTM(
        32, return_sequences=False, activation="tanh",
        recurrent_activation="sigmoid", use_bias=True,
        unit_forget_bias=True, name="encoder_lstm",
    )(x)
    x = layers.Dense(latent, activation="relu", use_bias=True, name="latent")(x)
    x = layers.Dense(
        window * 32, activation="relu", use_bias=True,
        kernel_initializer="glorot_uniform", name="dec_dense",
    )(x)
    x = layers.Reshape((window, 32), name="dec_reshape")(x)
    x = layers.Conv1D(
        64, 3, padding="causal", activation="relu", use_bias=True,
        kernel_initializer="glorot_uniform", name="dec_conv1",
    )(x)
    x = layers.Conv1D(
        64, 3, padding="causal", activation="relu", use_bias=True,
        kernel_initializer="glorot_uniform", name="dec_conv2",
    )(x)
    outputs = layers.Conv1D(
        n_features, 3, padding="causal", use_bias=True,
        kernel_initializer="glorot_uniform", name="output",
    )(x)
    return tf.keras.Model(inputs, outputs, name=f"fd_multiscale_gated_l{latent}_t{window}")


def build_model(name: str, window: int, n_features: int, latent: int = 16):
    if name == "F-A":
        return build_fa(window, n_features, latent)
    if name == "F-C":
        return build_fc(window, n_features, latent)
    if name == "F-D":
        return build_fd(window, n_features, latent)
    raise ValueError(f"{name} has no separately trained model")


def architecture_manifest() -> dict:
    """Explicit architectural description for F-A/F-C/F-D."""
    branch_rows = []
    for spec in BRANCHES:
        branch_rows.append({
            "branch": spec["name"],
            "kernel_size": spec["kernel"],
            "dilation_rate": spec["dilation"],
            "n_conv1d": 2,
            "filters": 32,
            "padding": "causal",
            "activation": "relu",
            "use_bias": True,
            "kernel_initializer": "glorot_uniform",
            "output_shape": "[B, 64, 32]",
        })
    return {
        "F-A": {
            "role": "control, same graph as fixed A4",
            "input_shape": "[B, 64, 175] or [B, 64, 385]",
            "output_shape": "same as input",
            "prediction_head": False,
            "layers": [
                "Conv1D(64, 3, causal, relu)",
                "TCN block 64, dilation 1: Conv1D x2 + 1x1 shortcut + Add",
                "TCN block 64, dilation 2: Conv1D x2 + 1x1 shortcut + Add",
                "LSTM(32)",
                "Dense(16, relu)",
                "Dense(window*32, relu)",
                "Reshape(window, 32)",
                "Conv1D(64, 3, same, relu)",
                "Conv1D(64, 3, same, relu)",
                "Conv1D(F, 3, same, linear)",
            ],
        },
        "F-C": {
            "role": "candidate, F-A graph with MAD-L1 loss",
            "loss": "mean |x-x_hat| / max(raw_MAD, 1e-6)",
            "architecture": "identical to F-A",
        },
        "F-D": {
            "role": "candidate, multi-scale gated TCN",
            "input_shape": "[B, 64, 175] or [B, 64, 385]",
            "output_shape": "same as input",
            "prediction_head": False,
            "branches": branch_rows,
            "fusion": {
                "concat_axis": -1,
                "logits_shape": "[B, 64, 3]",
                "gate_layer": "Dense(3, use_bias=false, activation=None)",
                "softmax_axis": -1,
                "weighted_sum": "sum_i alpha_i * X_i",
            },
            "post_fusion": [
                "Dense(64, linear)",
                "LSTM(32, return_sequences=false, tanh)",
                "Dense(16, relu)",
            ],
            "decoder": [
                "Dense(window*32, relu)",
                "Reshape(window, 32)",
                "Conv1D(64, 3, causal, relu)",
                "Conv1D(64, 3, causal, relu)",
                "Conv1D(F, 3, causal, linear)",
            ],
            "decoder_is_own_not_a4": True,
            "decoder_padding": "causal",
            "lstm": {
                "units": 32,
                "return_sequences": False,
                "activation": "tanh",
                "recurrent_activation": "sigmoid",
                "use_bias": True,
                "unit_forget_bias": True,
                "output_shape": "[B, 32]",
            },
            "dropout": False,
        },
        "F-B": {"role": "secondary descriptive scoring on F-A weights",
                "separately_trained": False},
        "F-E": {"role": "secondary descriptive scoring on F-D weights",
                "separately_trained": False},
    }
