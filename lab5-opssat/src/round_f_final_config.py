# -*- coding: utf-8 -*-
"""Frozen Round F-final protocol constants.

This module contains only configuration and validation helpers. It does not
train models and it never reads test data.
"""
from __future__ import annotations

from dataclasses import dataclass

WINDOW = 64
TRAIN_STRIDE = 4
EVAL_STRIDE = 1
SEEDS = (42, 123, 456)
BATCH_SIZE = 32
MAX_EPOCHS = 50
LEARNING_RATE = 1e-3
PATIENCE = 8
MIN_DELTA = 1e-6
LATENT = 16
QUANTILE = 0.99
QUANTILE_METHOD = "linear"
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 42
MAD_EPSILON = 1e-6
ADMISSION_RELATIVE_TO_FA = 1.10
TIE_BREAK_RELATIVE = 0.01
TIE_BREAK_ABSOLUTE = 1e-12

MONITOR = {
    "F-A": "val_mse",
    "F-B": "val_mse",
    "F-C": "val_mad_l1",
    "F-D": "val_mse",
    "F-E": "val_mse",
}
LOSS = {
    "F-A": "mse",
    "F-B": "mse",
    "F-C": "mad_l1",
    "F-D": "mse",
    "F-E": "mse",
}
CANDIDATES = ("F-C", "F-D")


@dataclass(frozen=True)
class ConfigCheck:
    ok: bool
    detail: str


def check_frozen_config() -> list[tuple[str, bool, str]]:
    checks = [
        ("window_64", WINDOW == 64, f"WINDOW={WINDOW}"),
        ("train_stride_4", TRAIN_STRIDE == 4, f"TRAIN_STRIDE={TRAIN_STRIDE}"),
        ("eval_stride_1", EVAL_STRIDE == 1, f"EVAL_STRIDE={EVAL_STRIDE}"),
        ("seeds", SEEDS == (42, 123, 456), f"SEEDS={SEEDS}"),
        ("batch_32", BATCH_SIZE == 32, f"BATCH_SIZE={BATCH_SIZE}"),
        ("epochs_50", MAX_EPOCHS == 50, f"MAX_EPOCHS={MAX_EPOCHS}"),
        ("learning_rate", LEARNING_RATE == 1e-3, f"LEARNING_RATE={LEARNING_RATE}"),
        ("patience_8", PATIENCE == 8, f"PATIENCE={PATIENCE}"),
        ("min_delta_1e-6", MIN_DELTA == 1e-6, f"MIN_DELTA={MIN_DELTA}"),
        ("laten_16", LATENT == 16, f"LATENT={LATENT}"),
        ("quantile_099", QUANTILE == 0.99, f"QUANTILE={QUANTILE}"),
        ("quantile_linear", QUANTILE_METHOD == "linear",
         f"QUANTILE_METHOD={QUANTILE_METHOD}"),
        ("bootstrap_1000", BOOTSTRAP_REPLICATES == 1000,
         f"BOOTSTRAP_REPLICATES={BOOTSTRAP_REPLICATES}"),
        ("bootstrap_seed_42", BOOTSTRAP_SEED == 42,
         f"BOOTSTRAP_SEED={BOOTSTRAP_SEED}"),
        ("mad_epsilon_1e-6", MAD_EPSILON == 1e-6,
         f"MAD_EPSILON={MAD_EPSILON}"),
    ]
    return checks


def checkpoint_policy() -> dict:
    return {
        "checkpoint_metric_per_model": dict(MONITOR),
        "monitor": dict(MONITOR),
        "mode": "min",
        "min_delta": MIN_DELTA,
        "patience": PATIENCE,
        "restore_best_weights": True,
        "best_weights_saved_separately": True,
        "last_epoch_not_used": True,
        "model_selection_metric": "common_diagnostic_mse",
        "model_selection_does_not_change_checkpoint": True,
        "note": (
            "F-C monitors val_mad_l1, all other models monitor val_mse. "
            "The checkpoint is the best epoch by its own monitor; model "
            "selection happens later on the common diagnostic MSE."
        ),
    }
