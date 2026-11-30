"""Обучение автоэнкодеров по каналам и оценка ошибок реконструкции."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from src import config, metrics, threshold
from src.loader import label_row, load_channel, point_labels
from src.model_ae import build_vanilla_ae
from src.model_denoising_lstm_ae import build_denoising_lstm_ae
from src.model_lstm_ae import build_lstm_ae
from src.split import channel_split
from src.windows import make_windows, point_reconstruction_scores, reconstruction_scores


def build_model(
    arch: str, window: int, n_features: int, latent: int, sigma: float = 0.1
) -> tf.keras.Model:
    if arch == "vanilla":
        return build_vanilla_ae(window, n_features, latent)
    if arch == "lstm":
        return build_lstm_ae(window, n_features, latent)
    if arch == "denoising":
        return build_denoising_lstm_ae(window, n_features, latent, sigma)
    raise ValueError(f"неизвестная архитектура: {arch}")


def train_channel(
    cid: str,
    arch: str = "lstm",
    window: int = config.WINDOW_SIZE,
    latent: int = config.LATENT_DIM,
    epochs: int = config.EPOCHS,
    patience: int = config.PATIENCE,
    tag: str | None = None,
    save_sample: bool = False,
    sigma: float = 0.1,
    error_mode: str = config.ERROR_VARIANT,
    save_error_matrix: bool = False,
    compute_train_matrix: bool = False,
    point_error: bool = False,
) -> dict:
    """Обучает AE на train, считает ошибки val/test и event-wise метрики."""
    config.ERRORS.mkdir(parents=True, exist_ok=True)
    train, test = load_channel(cid)
    split = channel_split(train, test, window, config.VAL_FRACTION)
    n_features = train.shape[1]

    x_train = make_windows(split["fit"], window, config.TRAIN_STRIDE)
    x_val = make_windows(split["val"], window, 2)
    if len(x_train) == 0 or len(x_val) == 0:
        raise ValueError(f"{cid}: недостаточно данных для окон")

    model = build_model(arch, window, n_features, latent, sigma)
    model.compile(optimizer=tf.keras.optimizers.Adam(config.LEARNING_RATE), loss="mse")

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, min_delta=1e-4,
            restore_best_weights=True, verbose=0,
        )
    ]
    started = time.time()
    history = model.fit(
        x_train, x_train,
        validation_data=(x_val, x_val),
        epochs=epochs,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        verbose=0,
        callbacks=callbacks,
    )
    seconds = time.time() - started

    def predict(batch: np.ndarray) -> np.ndarray:
        return model.predict(batch, verbose=0)

    if point_error:
        val_out = point_reconstruction_scores(
            predict, split["val"], window, mode=error_mode,
            return_matrix=save_error_matrix,
        )
        test_out = point_reconstruction_scores(
            predict, split["test"], window, mode=error_mode,
            return_matrix=save_error_matrix,
        )
    else:
        val_out = reconstruction_scores(
            predict, split["val"], window, 2, mode=error_mode,
            return_matrix=save_error_matrix,
        )
        test_out = reconstruction_scores(
            predict, split["test"], window, config.EVAL_STRIDE, mode=error_mode,
            return_matrix=save_error_matrix,
        )
    if save_error_matrix:
        val_scores, val_matrix = val_out
        test_scores, test_matrix = test_out
    else:
        val_scores, val_matrix = val_out, None
        test_scores, test_matrix = test_out, None

    # Ошибки по признакам на train-окнах нужны только для feature z-score.
    # Матрица не сохраняется на диск (только median/MAD по каждому признаку).
    train_matrix = None
    if compute_train_matrix and save_error_matrix:
        if point_error:
            _, train_matrix = point_reconstruction_scores(
                predict, split["fit"], window, mode="mean", return_matrix=True,
            )
        else:
            _, train_matrix = reconstruction_scores(
                predict, split["fit"], window, config.TRAIN_STRIDE,
                mode="mean", return_matrix=True,
            )

    thr = threshold.quantile_threshold(val_scores, config.THRESHOLD_QUANTILE)
    test_clean = threshold.fill_invalid(test_scores, thr)
    labels = point_labels(len(test), label_row(cid)["sequences"])
    result = metrics.evaluate(labels, test_clean, thr, config.BETA, config.EVENT_GAP)
    dyn_thr = threshold.dynamic_threshold(
        test_scores, thr, config.DYNAMIC_WINDOW, config.DYNAMIC_K
    )
    dynamic = metrics.evaluate(labels, test_clean, dyn_thr, config.BETA, config.EVENT_GAP)
    result["dynamic"] = dynamic
    result["threshold_dynamic_median"] = float(np.median(dyn_thr))

    if val_matrix is not None and test_matrix is not None:
        target_val = val_matrix[:, 0]
        target_test = threshold.fill_invalid(
            test_matrix[:, 0], threshold.quantile_threshold(target_val, config.THRESHOLD_QUANTILE)
        )
        target_thr = threshold.quantile_threshold(target_val, config.THRESHOLD_QUANTILE)
        result["target"] = metrics.evaluate(
            labels, target_test, target_thr, config.BETA, config.EVENT_GAP
        )

    if train_matrix is not None and val_matrix is not None and test_matrix is not None:
        center = np.nanmedian(train_matrix, axis=0)
        scale = 1.4826 * np.nanmedian(np.abs(train_matrix - center), axis=0)
        scale = np.where(np.isfinite(scale) & (scale >= 1e-6), scale, 1.0)
        center = np.where(np.isfinite(center), center, 0.0)
        val_z = ((val_matrix - center) / scale).mean(axis=1)
        test_z = ((test_matrix - center) / scale).mean(axis=1)
        z_thr = threshold.quantile_threshold(val_z, config.THRESHOLD_QUANTILE)
        test_z_clean = threshold.fill_invalid(test_z, z_thr)
        result["feature_zscore"] = metrics.evaluate(
            labels, test_z_clean, z_thr, config.BETA, config.EVENT_GAP
        )
        result["feature_scale_floor"] = 1e-6

    result.update({
        "chan_id": cid,
        "arch": arch,
        "window": window,
        "latent": latent,
        "sigma": float(sigma) if arch == "denoising" else None,
        "error_mode": error_mode,
        "error_protocol": "point" if point_error else "window",
        "n_params": int(model.count_params()),
        "epochs_run": int(len(history.history["loss"])),
        "best_val_loss": float(np.min(history.history["val_loss"])),
        "train_seconds": round(seconds, 2),
        "val_mae": float(np.nanmean(val_scores)),
        "test_mae": float(np.nanmean(test_scores)),
        "n_test": int(len(test)),
    })

    sample = None
    if save_sample:
        start = int(np.argmax(np.where(np.isfinite(test_scores), test_scores, -1)))
        start = min(start, max(0, len(test) - window))
        window_data = test[start:start + window]
        if len(window_data) == window:
            recon = model.predict(window_data[None], verbose=0)[0]
            sample = {"start": start, "truth": window_data, "recon": recon}

    if tag is None:
        prefix = "point_" if point_error else ""
        tag = f"{prefix}{arch}_w{window}_l{latent}"
        if arch == "denoising":
            tag = f"{tag}_s{sigma:g}"
    out = config.ERRORS / f"{tag}_{cid}.npz"
    payload = {"val_scores": val_scores, "test_scores": test_scores}
    if save_error_matrix:
        payload.update({"val_errors": val_matrix, "test_errors": test_matrix})
    if sample is not None:
        payload.update({
            "sample_start": sample["start"],
            "sample_truth": sample["truth"],
            "sample_recon": sample["recon"],
        })
    np.savez_compressed(out, **payload)

    output = {"result": result, "val_scores": val_scores, "test_scores": test_scores}
    if save_error_matrix:
        output["val_matrix"] = val_matrix
        output["test_matrix"] = test_matrix
    return output
