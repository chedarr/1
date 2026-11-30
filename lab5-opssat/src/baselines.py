"""Baseline на тех же test-точках: persistence, constant, robust z, Ridge, PCA."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from src import config, metrics, threshold
from src.loader import label_row, load_channel, point_labels
from src.split import channel_split
from src.windows import make_windows, reconstruction_scores


def _point_scores(split: dict) -> dict:
    fit, val, test = split["fit"], split["val"], split["test"]
    mean = fit.mean(axis=0)

    def persistence(part: np.ndarray) -> np.ndarray:
        diff = np.abs(np.diff(part, axis=0)).mean(axis=1)
        return np.r_[0.0, diff]

    def constant(part: np.ndarray) -> np.ndarray:
        return np.abs(part - mean).mean(axis=1)

    median = np.median(fit, axis=0)
    mad = np.median(np.abs(fit - median), axis=0)
    scale = 1.4826 * mad
    scale[scale < 1e-6] = 1.0

    def statistical(part: np.ndarray) -> np.ndarray:
        z = np.abs((part - median) / scale)
        return z.max(axis=1)

    return {
        "persistence": (persistence(val), persistence(test)),
        "constant": (constant(val), constant(test)),
        "statistical": (statistical(val), statistical(test)),
    }


def _window_model_scores(split: dict, window: int, kind: str) -> tuple[np.ndarray, np.ndarray]:
    x_fit = make_windows(split["fit"], window, config.TRAIN_STRIDE)
    flattened = x_fit.reshape(len(x_fit), -1)

    if kind == "linear":
        model = Ridge(alpha=1.0)
        model.fit(flattened, flattened)

        def predict(batch: np.ndarray) -> np.ndarray:
            shape = batch.shape
            flat = batch.reshape(len(batch), -1)
            return model.predict(flat).reshape(shape)
    elif kind == "pca":
        n_components = min(config.LATENT_DIM, len(x_fit), flattened.shape[1])
        model = PCA(n_components=n_components, random_state=config.SEED)
        model.fit(flattened)

        def predict(batch: np.ndarray) -> np.ndarray:
            shape = batch.shape
            flat = batch.reshape(len(batch), -1)
            return model.inverse_transform(model.transform(flat)).reshape(shape)
    else:
        raise ValueError(kind)

    val_scores = reconstruction_scores(predict, split["val"], window, 2)
    test_scores = reconstruction_scores(predict, split["test"], window, config.EVAL_STRIDE)
    return val_scores, test_scores


def run_baselines(
    window: int = config.WINDOW_SIZE,
    channels: tuple[str, ...] | list[str] | None = None,
) -> dict:
    from src.loader import evaluated_channels, load_labels

    labels_frame = load_labels()
    ship_map = {
        str(row["chan_id"]): str(row["spacecraft"]).upper()
        for _, row in labels_frame.iterrows()
    }
    per_method: dict[str, dict] = {
        name: {"channels": {}, "aggregate": None, "by_spacecraft": {}}
        for name in ("persistence", "constant", "statistical", "linear", "pca")
    }

    channel_ids = list(channels) if channels is not None else evaluated_channels()
    for cid in channel_ids:
        train, test = load_channel(cid)
        split = channel_split(train, test, window, config.VAL_FRACTION)
        labels = point_labels(len(test), label_row(cid)["sequences"])
        scores = _point_scores(split)

        for name, (val_scores, test_scores) in scores.items():
            thr = threshold.quantile_threshold(val_scores, config.THRESHOLD_QUANTILE)
            test_clean = threshold.fill_invalid(test_scores, thr)
            result = metrics.evaluate(labels, test_clean, thr, config.BETA, config.EVENT_GAP)
            dynamic_thr = threshold.dynamic_threshold(
                test_scores, thr, config.DYNAMIC_WINDOW, config.DYNAMIC_K
            )
            dynamic = metrics.evaluate(
                labels, test_clean, dynamic_thr, config.BETA, config.EVENT_GAP
            )
            result["dynamic"] = dynamic
            result.update({
                "chan_id": cid,
                "spacecraft": ship_map.get(cid, "MSL"),
                "test_mae": float(np.nanmean(test_scores)),
                "val_mae": float(np.nanmean(val_scores)),
            })
            per_method[name]["channels"][cid] = result

        for name, kind in (("linear", "linear"), ("pca", "pca")):
            val_scores, test_scores = _window_model_scores(split, window, kind)
            thr = threshold.quantile_threshold(val_scores, config.THRESHOLD_QUANTILE)
            test_clean = threshold.fill_invalid(test_scores, thr)
            result = metrics.evaluate(labels, test_clean, thr, config.BETA, config.EVENT_GAP)
            dynamic_thr = threshold.dynamic_threshold(
                test_scores, thr, config.DYNAMIC_WINDOW, config.DYNAMIC_K
            )
            dynamic = metrics.evaluate(
                labels, test_clean, dynamic_thr, config.BETA, config.EVENT_GAP
            )
            result["dynamic"] = dynamic
            result.update({
                "chan_id": cid,
                "spacecraft": ship_map.get(cid, "MSL"),
                "test_mae": float(np.nanmean(test_scores)),
                "val_mae": float(np.nanmean(val_scores)),
            })
            per_method[name]["channels"][cid] = result

    for name, payload in per_method.items():
        payload["aggregate"] = metrics.aggregate(payload["channels"], config.BETA)
        payload["aggregate_dynamic"] = metrics.aggregate(
            {cid: item["dynamic"] for cid, item in payload["channels"].items()},
            config.BETA,
        )
        for ship in ("SMAP", "MSL"):
            subset = {
                cid: item for cid, item in payload["channels"].items()
                if item.get("spacecraft") == ship
            }
            payload["by_spacecraft"][ship] = metrics.aggregate(subset, config.BETA)
            payload["by_spacecraft"].setdefault("dynamic", {})[ship] = metrics.aggregate(
                {cid: item["dynamic"] for cid, item in subset.items()}, config.BETA
            )

    return per_method
