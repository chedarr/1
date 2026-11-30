"""Оркестрация полного прогона: обучение, baseline, абляции, фигуры, отчёты."""
from __future__ import annotations

import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from src import config, metrics, threshold
from src.loader import evaluated_channels, label_row, load_channel, point_labels
from src.split import channel_split


def clean(value):
    """JSON-безопасное значение без NaN."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if not math.isfinite(number) else number
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    return value


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(clean(payload), ensure_ascii=False, indent=1), encoding="utf-8"
    )


def _channel_meta(cid: str) -> dict:
    row = label_row(cid)
    _, test = load_channel(cid)
    return {
        "spacecraft": str(row["spacecraft"]).upper(),
        "n_test": int(len(test)),
        "n_anom_points": int(row["n_points"]),
        "coverage_pct": float(row["n_points"] / len(test) * 100),
        "n_segments": int(row["n_segments"]),
    }


def train_all(
    resume: bool = True,
    epochs: int = config.EPOCHS,
    archs: tuple[str, ...] = ("vanilla", "lstm"),
    channels: tuple[str, ...] | list[str] | None = None,
) -> dict:
    from src.train import train_channel

    out_path = config.JSON_DIR / "metrics_ae.json"
    channel_ids = list(channels) if channels is not None else evaluated_channels()
    payload = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "window": config.WINDOW_SIZE,
            "latent": config.LATENT_DIM,
            "train_stride": config.TRAIN_STRIDE,
            "eval_stride": config.EVAL_STRIDE,
            "val_fraction": config.VAL_FRACTION,
            "epochs": epochs,
            "batch_size": config.BATCH_SIZE,
            "patience": config.PATIENCE,
            "learning_rate": config.LEARNING_RATE,
            "threshold_quantile": config.THRESHOLD_QUANTILE,
            "beta": config.BETA,
            "error_variant": config.ERROR_VARIANT,
            "channels": len(channel_ids),
        },
        "channels": {},
        "aggregate": {},
        "by_spacecraft": {},
    }

    if resume and out_path.exists():
        previous = json.loads(out_path.read_text(encoding="utf-8"))
        if previous.get("config", {}).get("window") == config.WINDOW_SIZE:
            payload["channels"] = previous.get("channels", {})

    started = time.time()
    for index, cid in enumerate(channel_ids, 1):
        entry = payload["channels"].get(cid, _channel_meta(cid))
        payload["channels"][cid] = entry
        for arch in archs:
            if resume and isinstance(entry.get(arch), dict) and entry[arch].get("point"):
                continue
            result = train_channel(
                cid, arch=arch, epochs=epochs,
                save_sample=(arch == "lstm" and cid in config.PLOT_CHANNELS),
                save_error_matrix=(cid in config.ABLATION_CHANNELS),
            )["result"]
            entry[arch] = result
            write_json(out_path, payload)
        print(
            f"[{index:3d}/{len(channel_ids)}] {cid:5s} "
            f"lstm_f05={entry.get('lstm', {}).get('event', {}).get('fbeta', float('nan')):.3f} "
            f"van_f05={entry.get('vanilla', {}).get('event', {}).get('fbeta', float('nan')):.3f} "
            f"({time.time() - started:.0f} c)",
            flush=True,
        )

    for arch in archs:
        per_channel = {cid: entry[arch] for cid, entry in payload["channels"].items() if arch in entry}
        payload["aggregate"][arch] = metrics.aggregate(per_channel, config.BETA)
        payload.setdefault("aggregate_dynamic", {})[arch] = metrics.aggregate(
            {cid: item["dynamic"] for cid, item in per_channel.items()}, config.BETA
        )
        for ship in ("SMAP", "MSL"):
            subset = {
                cid: entry[arch] for cid, entry in payload["channels"].items()
                if arch in entry and entry["spacecraft"] == ship
            }
            payload["by_spacecraft"].setdefault(arch, {})[ship] = metrics.aggregate(subset, config.BETA)
            payload["by_spacecraft"].setdefault("dynamic", {}).setdefault(arch, {})[ship] = metrics.aggregate(
                {cid: item["dynamic"] for cid, item in subset.items()}, config.BETA
            )

    write_json(out_path, payload)
    return payload


def _evaluate_scores(cid: str, val_scores: np.ndarray, test_scores: np.ndarray) -> dict:
    thr = threshold.quantile_threshold(val_scores, config.THRESHOLD_QUANTILE)
    _, test = load_channel(cid)
    labels = point_labels(len(test), label_row(cid)["sequences"])
    test_clean = threshold.fill_invalid(test_scores, thr)
    result = metrics.evaluate(labels, test_clean, thr, config.BETA, config.EVENT_GAP)
    result.update({
        "chan_id": cid,
        "val_mae": float(np.nanmean(val_scores)),
        "test_mae": float(np.nanmean(test_scores)),
        "n_test": int(len(test)),
    })
    return result


def run_ablations() -> dict:
    from src.train import train_channel

    full = json.loads((config.JSON_DIR / "metrics_ae.json").read_text(encoding="utf-8"))
    channels = list(config.ABLATION_CHANNELS)
    configs = [
        {"name": "window_32", "arch": "lstm", "window": 32, "latent": 16},
        {"name": "window_128", "arch": "lstm", "window": 128, "latent": 16},
        {"name": "latent_8", "arch": "lstm", "window": 64, "latent": 8},
        {"name": "latent_32", "arch": "lstm", "window": 64, "latent": 32},
        {"name": "vanilla_64", "arch": "vanilla", "window": 64, "latent": 16},
    ]

    payload = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "channels": channels,
        "excluded_tiny": list(config.TINY_TRAIN),
        "config": {
            "epochs": config.ABLATION_EPOCHS,
            "beta": config.BETA,
            "threshold_quantile": config.THRESHOLD_QUANTILE,
            "dynamic_window": config.DYNAMIC_WINDOW,
            "dynamic_k": config.DYNAMIC_K,
        },
        "results": [],
        "threshold_comparison": {},
    }

    # Базовая строка — LSTM 64/16 из полного прогона (30 эпох, без переобучения).
    base_per_channel = {cid: full["channels"][cid]["lstm"] for cid in channels}
    payload["results"].append({
        "name": "base_lstm_64_16",
        "arch": "lstm", "window": 64, "latent": 16,
        "epochs": full["config"]["epochs"],
        "aggregate": metrics.aggregate(base_per_channel, config.BETA),
        "per_channel": base_per_channel,
    })

    static_per_channel = {}
    dynamic_per_channel = {}
    for cid in channels:
        stored = np.load(config.ERRORS / f"lstm_w64_l16_{cid}.npz")
        val_scores, test_scores = stored["val_scores"], stored["test_scores"]
        static = _evaluate_scores(cid, val_scores, test_scores)
        static_per_channel[cid] = static
        fallback = static["threshold"]
        dynamic = threshold.dynamic_threshold(
            test_scores, fallback, config.DYNAMIC_WINDOW, config.DYNAMIC_K
        )
        _, test = load_channel(cid)
        labels = point_labels(len(test), label_row(cid)["sequences"])
        dynamic_result = metrics.evaluate(
            labels, threshold.fill_invalid(test_scores, fallback), dynamic,
            config.BETA, config.EVENT_GAP
        )
        dynamic_result.update({"chan_id": cid, "threshold": float(np.median(dynamic))})
        dynamic_per_channel[cid] = dynamic_result

    payload["threshold_comparison"] = {
        "static_quantile": {
            "aggregate": metrics.aggregate(static_per_channel, config.BETA),
            "per_channel": static_per_channel,
        },
        "dynamic": {
            "aggregate": metrics.aggregate(dynamic_per_channel, config.BETA),
            "per_channel": dynamic_per_channel,
        },
    }

    started = time.time()
    for config_item in configs:
        per_channel = {}
        for index, cid in enumerate(channels, 1):
            result = train_channel(
                cid,
                arch=config_item["arch"],
                window=config_item["window"],
                latent=config_item["latent"],
                epochs=config.ABLATION_EPOCHS,
                tag=f"abl_{config_item['name']}",
            )["result"]
            per_channel[cid] = result
            print(
                f"[{config_item['name']}] [{index}/{len(channels)}] {cid} "
                f"f05={result['event']['fbeta']:.3f} ({time.time() - started:.0f} c)",
                flush=True,
            )
        payload["results"].append({
            **config_item,
            "epochs": config.ABLATION_EPOCHS,
            "aggregate": metrics.aggregate(per_channel, config.BETA),
            "per_channel": per_channel,
        })
        write_json(config.JSON_DIR / "ablation_results.json", payload)

    write_json(config.JSON_DIR / "ablation_results.json", payload)
    return payload
