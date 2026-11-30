# -*- coding: utf-8 -*-
"""Дополнительные функции потерь для Lab5 rewrite."""
from __future__ import annotations

import tensorflow as tf


def mad_loss(mad_train, eps: float = 1e-6):
    """MAD-нормированная L1-ошибка.

    ``mad_train`` — MAD каждого признака, посчитанный только на train.
    Формула: mean(|y_true - y_pred| / (mad_train + eps)).
    """
    mad = tf.convert_to_tensor(mad_train, dtype=tf.float32)
    mad = tf.maximum(mad, eps)

    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        return tf.reduce_mean(tf.abs(y_true - y_pred) / mad)

    loss.__name__ = "mad_loss"
    return loss
