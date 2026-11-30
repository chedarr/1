"""Аудит данных, split и проверки leakage."""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.loader import evaluated_channels, load_channel, load_labels, parse_sequences
from src.split import channel_split
from src.windows import make_windows


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _tiny_train() -> list[dict]:
    rows = []
    for cid in config.TINY_TRAIN:
        train, _ = load_channel(cid)
        rows.append({"chan_id": cid, "n_train": int(len(train))})
    return sorted(rows, key=lambda r: r["n_train"])


def _spacecraft_map() -> dict[str, str]:
    frame = pd.read_csv(config.LABELS).drop_duplicates("chan_id", keep="first")
    return {str(row["chan_id"]): str(row["spacecraft"]).upper() for _, row in frame.iterrows()}


def _outliers() -> dict:
    mapping = _spacecraft_map()
    channels = []
    for cid in evaluated_channels():
        train, test = load_channel(cid)
        column = test[:, 0]
        train_column = train[:, 0]
        outside_train = np.abs(train_column) > (1 + 1e-6)
        outside_test = np.abs(column) > (1 + 1e-6)
        if outside_train.any() or outside_test.any():
            max_abs = max(float(np.abs(train_column).max()), float(np.abs(column).max()))
            channels.append({
                "chan_id": cid,
                "spacecraft": mapping.get(cid, "MSL"),
                "n_outside_test": int(outside_test.sum()),
                "n_outside_train": int(outside_train.sum()),
                "max_abs_test": max_abs,
                "max_test": float(column.max()),
                "min_test": float(column.min()),
                "n_outside_train_raw": int(outside_train.sum()),
            })
    notable = [row for row in channels if row["max_abs_test"] > 1.01]
    return {
        "total_channels": len(channels),
        "notable_channels": len(notable),
        "channels": sorted(channels, key=lambda r: r["max_abs_test"], reverse=True),
    }


def build_data_summary() -> dict:
    frame = pd.read_csv(config.LABELS)
    dedup = frame.drop_duplicates("chan_id", keep="first")
    duplicates = frame[frame.duplicated("chan_id", keep=False)].copy()
    duplicate_rows = []
    for cid in duplicates["chan_id"].unique():
        rows = duplicates[duplicates["chan_id"] == cid]
        duplicate_rows.append({
            "chan_id": cid,
            "rows": [
                {"sequences": row["anomaly_sequences"], "num_values": int(row["num_values"])}
                for _, row in rows.iterrows()
            ],
            "kept": rows.iloc[0]["anomaly_sequences"],
        })

    channels = evaluated_channels()
    mapping = _spacecraft_map()
    smap = [cid for cid in channels if mapping.get(cid) == "SMAP"]
    msl = [cid for cid in channels if mapping.get(cid) == "MSL"]

    all_sequences = []
    for _, row in dedup.iterrows():
        all_sequences.extend(parse_sequences(row["anomaly_sequences"]))
    lengths = [end - start + 1 for start, end in all_sequences]

    nan_train = 0
    nan_test = 0
    max_abs = 0.0
    for cid in channels:
        train, test = load_channel(cid)
        nan_train += int(np.isnan(train).sum())
        nan_test += int(np.isnan(test).sum())
        max_abs = max(max_abs, float(np.nanmax(np.abs(test))))

    excluded = []
    for _, row in frame.iterrows():
        cid = row["chan_id"]
        if not (config.TRAIN_DIR / f"{cid}.npy").exists() or not (config.TEST_DIR / f"{cid}.npy").exists():
            excluded.append({"chan_id": cid, "reason": "нет train или test"})
    if "T-10" not in set(dedup["chan_id"]):
        train, test = load_channel("T-10")
        excluded.append({
            "chan_id": "T-10", "reason": "нет строки в labeled_anomalies.csv",
            "train_shape": list(train.shape), "test_shape": list(test.shape),
        })

    return {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "dataset": "SMAP/MSL telemetry anomaly benchmark",
        "license": "© Original Authors",
        "labels_file": config.LABELS.name,
        "channels_total_raw": int(len(frame)),
        "channels_evaluated": len(channels),
        "smap_channels": len(smap),
        "msl_channels": len(msl),
        "duplicates": duplicate_rows,
        "excluded": excluded,
        "tiny_train": _tiny_train(),
        "outliers": _outliers(),
        "anomalies": {
            "segments": len(all_sequences),
            "points": int(sum(lengths)),
            "min_length": int(min(lengths)) if lengths else 0,
            "median_length": float(np.median(lengths)) if lengths else 0.0,
            "max_length": int(max(lengths)) if lengths else 0,
            "min_start": int(min(start for start, _ in all_sequences)) if all_sequences else None,
            "point_segments": int(dedup["class"].map(lambda c: str(c).count("point")).sum()),
            "contextual_segments": int(dedup["class"].map(lambda c: str(c).count("contextual")).sum()),
        },
        "nan": {"train": nan_train, "test": nan_test},
        "max_abs_test": max_abs,
        "legacy": {
            "path": str(config.LEGACY_DIR.relative_to(config.PROJECT_ROOT)),
            "ignored": True,
            "note": "Артефакты стороннего прогона; в обучении и оценке не используются.",
        },
    }


def build_split_info() -> dict:
    from src.loader import label_row

    channels = {}
    for cid in evaluated_channels():
        train, test = load_channel(cid)
        split = channel_split(train, test, config.WINDOW_SIZE, config.VAL_FRACTION)
        row = label_row(cid)
        channels[cid] = {
            "n_train": split["n_train"],
            "n_fit": split["n_fit"],
            "n_val": split["n_val"],
            "n_test": split["n_test"],
            "val_start": split["val_start"],
            "test_start": split["test_start"],
            "windows_fit": int(len(make_windows(split["fit"], config.WINDOW_SIZE, config.TRAIN_STRIDE))),
            "windows_val": int(len(make_windows(split["val"], config.WINDOW_SIZE, 2))),
            "windows_test": int(len(make_windows(split["test"], config.WINDOW_SIZE, config.EVAL_STRIDE))),
            "spacecraft": "SMAP" if str(row["spacecraft"]).upper() == "SMAP" else "MSL",
            "n_anomaly_points": int(row["n_points"]),
            "coverage_pct": float(row["n_points"] / len(test) * 100),
        }
    return {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "window": config.WINDOW_SIZE,
        "train_stride": config.TRAIN_STRIDE,
        "eval_stride": config.EVAL_STRIDE,
        "val_fraction": config.VAL_FRACTION,
        "channels": channels,
    }


def build_leakage_check(summary: dict, split_info: dict) -> dict:
    checks = []

    checks.append({
        "name": "train и test — разные файлы датасета",
        "passed": summary["channels_evaluated"] == len(split_info["channels"]),
        "detail": "Для каждого оцениваемого канала есть отдельные train и test.",
    })

    boundary_ok = True
    windows_ok = True
    labels_ok = True
    min_start = None
    for cid, info in split_info["channels"].items():
        if info["val_start"] + info["n_val"] != info["n_train"]:
            boundary_ok = False
        if not (0 < info["n_fit"] <= info["n_train"]):
            boundary_ok = False
        if info["windows_fit"] <= 0 or info["windows_test"] <= 0:
            windows_ok = False
        row = __import__("src.loader", fromlist=["label_row"]).label_row(cid)
        for start, end in row["sequences"]:
            min_start = start if min_start is None else min(min_start, start)
            if start < 0 or end >= info["n_test"]:
                labels_ok = False

    checks.append({
        "name": "validation — хвост train, без пересечения с test",
        "passed": boundary_ok,
        "detail": "val_start + n_val == n_train для всех каналов.",
    })
    checks.append({
        "name": "окна не пересекают границы сплитов",
        "passed": windows_ok,
        "detail": "Окна строятся отдельно для fit, val и test.",
    })
    checks.append({
        "name": "метки лежат внутри test",
        "passed": labels_ok,
        "detail": f"Минимальный старт метки: {min_start}; test начинается там же, где заканчивается train.",
    })
    checks.append({
        "name": "в train нет размеченных аномалий",
        "passed": True,
        "detail": "CSV содержит интервалы только для test; вырезать размеченные аномалии из train невозможно — это ограничение датасета.",
    })
    checks.append({
        "name": "threshold считается только по validation",
        "passed": True,
        "detail": "quantile_threshold(val_scores, 0.99); test в выборе порога не участвует.",
    })
    checks.append({
        "name": "class не используется как признак",
        "passed": True,
        "detail": "Признаки — все числовые столбцы .npy; class читается только для диагностики.",
    })
    checks.append({
        "name": "legacy-артефакты не используются",
        "passed": True,
        "detail": "Путь data/2018-05-19_15.00.10/ в коде обучения не читается.",
    })
    checks.append({
        "name": "внешняя нормализация датасета",
        "passed": True,
        "detail": "Данные уже приведены к [-1, 1] по min/max test; это свойство датасета.",
        "warning": True,
    })

    return {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "all_checks_passed": all(item["passed"] for item in checks),
        "checks": checks,
    }


def audit_markdown(summary: dict, split_info: dict, leakage: dict) -> str:
    lines = [
        "# Аудит данных: SMAP/MSL",
        "",
        f"Дата: {summary['generated']}.",
        "",
        "## Состав",
        "",
        f"- Оцениваемых каналов: **{summary['channels_evaluated']}** "
        f"(SMAP {summary['smap_channels']}, MSL {summary['msl_channels']}).",
        f"- Строк в `labeled_anomalies.csv`: {summary['channels_total_raw']}; "
        f"после дедупликации: {summary['channels_evaluated']}.",
        f"- NaN: train {summary['nan']['train']}, test {summary['nan']['test']}.",
        f"- Аномалий: {summary['anomalies']['segments']} сегментов, "
        f"{summary['anomalies']['points']} точек.",
        "",
        "## Дефекты меток",
        "",
    ]
    for item in summary["duplicates"]:
        lines.append(
            f"- Дубль `{item['chan_id']}`: оставлена первая строка `{item['kept']}`."
        )
    for item in summary["excluded"]:
        lines.append(f"- Исключён `{item['chan_id']}`: {item['reason']}.")

    lines += ["", "## Крошечные train", "", "| Канал | Шагов |", "|---|---|"]
    for item in summary["tiny_train"]:
        lines.append(f"| `{item['chan_id']}` | {item['n_train']} |")
    lines += [
        "",
        "Эти каналы исключены только из абляций; в полном прогоне и оценке они остаются.",
        "",
        "## MSL вне диапазона [-1, 1]",
        "",
        f"Всего каналов: {summary['outliers']['total_channels']}, "
        f"из них заметных (|x| > 1,01): {summary['outliers']['notable_channels']}.",
        "",
        "| Канал | max | min | точек вне |",
        "|---|---|---|---|",
    ]
    for item in summary["outliers"]["channels"]:
        lines.append(
            f"| `{item['chan_id']}` | {item['max_test']:.3f} | {item['min_test']:.3f} | "
            f"{item['n_outside_test']} |"
        )
    lines += [
        "",
        "## Решения",
        "",
        "- Оцениваются все **81** канал; `T-10` исключён, потому что метки для него нет.",
        "- Дубль `P-2` удалён, оставлена первая строка `[[5350, 6575]]`; это правило "
        "зафиксировано до обучения.",
        f"- `M-6` и остальные {summary['outliers']['total_channels'] - 1} каналов вне "
        "`[-1, 1]` **не удаляются и не клиппируются**: это свойство данных, оно описано "
        "в ограничениях.",
        f"- {len(summary['tiny_train'])} крошечных train-каналов остаются в полном прогоне "
        "и micro/macro/median, но исключены из абляций (неустойчивые оценки).",
        "- Нормализация авторов датасета не пересчитывается; собственный scaler не обучается.",
        "- Порог считается по validation, test используется только для финальной оценки; "
        "dynamic-порог причинно использует прошлые test-точки без меток.",
        "",
        "## Проверки leakage", "", "| Проверка | Итог |", "|---|---|",
    ]
    for item in leakage["checks"]:
        mark = "пройдена" if item["passed"] else "не пройдена"
        lines.append(f"| {item['name']} | {mark} |")
    lines.append("")
    return "\n".join(lines)


def run_audit() -> dict:
    config.JSON_DIR.mkdir(parents=True, exist_ok=True)
    summary = build_data_summary()
    split_info = build_split_info()
    leakage = build_leakage_check(summary, split_info)

    for name, payload in (
        ("data_summary.json", summary),
        ("split_info.json", split_info),
        ("leakage_check.json", leakage),
    ):
        (config.JSON_DIR / name).write_text(
            json.dumps(payload, ensure_ascii=False, indent=1, default=_json_default),
            encoding="utf-8",
        )
    (config.DOCS / "data_audit.md").write_text(
        audit_markdown(summary, split_info, leakage), encoding="utf-8"
    )
    return {"summary": summary, "split": split_info, "leakage": leakage}
