"""Графики лабораторной работы №5 (офлайн, PNG)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config, metrics, threshold
from src.loader import label_row, point_labels

DPI = 150
SMAP_COLOR = "#1f77b4"
MSL_COLOR = "#d62728"
ANOMALY_COLOR = "#c62828"
NORMAL_COLOR = "#7f8c8d"


def _load(name: str) -> dict:
    return json.loads((config.JSON_DIR / name).read_text(encoding="utf-8"))


def _save(fig, name: str) -> Path:
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _style(ax, grid_axis: str = "y") -> None:
    ax.grid(True, axis=grid_axis, alpha=0.25, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_data_overview() -> Path:
    split = _load("split_info.json")["channels"]
    summary = _load("data_summary.json")
    tiny = {item["chan_id"] for item in summary["tiny_train"]}
    lengths = np.array([item["n_train"] for item in split.values()])
    coverage = np.array([item["coverage_pct"] for item in split.values()])

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    bins = np.logspace(np.log10(max(lengths.min(), 100)), np.log10(lengths.max()), 24)
    axes[0].hist(lengths, bins=bins, color="#4c72b0", edgecolor="white")
    axes[0].set_xscale("log")
    axes[0].set_xticks([300, 1000, 3000])
    axes[0].set_xticklabels(["300", "1000", "3000"])
    axes[0].minorticks_off()
    axes[0].axvline(1000, color=ANOMALY_COLOR, linestyle="--", linewidth=1.5,
                    label="порог «крошечный train»: 1000")
    axes[0].set_xlabel("длина train, шагов (лог. шкала)")
    axes[0].set_ylabel("число каналов")
    axes[0].set_title(f"Длины train: {len(tiny)} каналов < 1000 шагов")
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)

    axes[1].hist(coverage, bins=24, color="#55a868", edgecolor="white")
    axes[1].axvline(float(np.median(coverage)), color="#333333", linestyle=":",
                    linewidth=1.5, label=f"медиана {np.median(coverage):.1f} %")
    axes[1].set_xlabel("покрытие аномалиями test, %")
    axes[1].set_ylabel("число каналов")
    axes[1].set_title("Дисбаланс: от долей процента до половины test")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    for ax in axes:
        _style(ax)
    return _save(fig, "01_data_overview.png")


def plot_coverage() -> Path:
    split = _load("split_info.json")["channels"]
    fig, ax = plt.subplots(figsize=(12, 7), constrained_layout=True)
    for ship, color in (("SMAP", SMAP_COLOR), ("MSL", MSL_COLOR)):
        items = [(cid, row) for cid, row in split.items() if row["spacecraft"] == ship]
        ax.scatter(
            [row["n_train"] for _, row in items],
            [row["coverage_pct"] for _, row in items],
            s=46, alpha=0.8, color=color, label=f"{ship} ({len(items)})", edgecolor="white",
        )
    interesting = {"M-6": (20, 18), "M-1": (20, 10), "D-2": (14, 10), "F-3": (-60, 42)}
    for cid, (dx, dy) in interesting.items():
        row = split[cid]
        ax.annotate(cid, (row["n_train"], row["coverage_pct"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=9,
                    arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.8})
    ax.set_xscale("log")
    ax.set_xlabel("длина train, шагов (лог. шкала)")
    ax.set_ylabel("покрытие аномалиями test, %")
    ax.set_title("Покрытие аномалиями и длина истории по каналам")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    _style(ax, "both")
    return _save(fig, "02_coverage_length.png")


def plot_reconstruction() -> Path:
    pairs = [("P-1", "SMAP"), ("M-1", "MSL")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    for ax, (cid, ship) in zip(axes, pairs):
        path = config.ERRORS / f"lstm_w64_l16_{cid}.npz"
        if not path.exists():
            ax.text(0.5, 0.5, f"нет файла {path.name}", ha="center", va="center")
            continue
        data = np.load(path)
        truth = data["sample_truth"][:, 0]
        recon = data["sample_recon"][:, 0]
        start = int(data["sample_start"])
        labels = point_labels(len(np.load(config.TEST_DIR / f"{cid}.npy")),
                              label_row(cid)["sequences"])[start:start + len(truth)]
        steps = np.arange(len(truth))
        ax.plot(steps, truth, color="#1f1f1f", linewidth=2.0, label="факт")
        ax.plot(steps, recon, color=MSL_COLOR if ship == "MSL" else SMAP_COLOR,
                linewidth=1.8, linestyle="--", label="реконструкция AE")
        for i in np.flatnonzero(labels):
            ax.axvspan(i - 0.5, i + 0.5, color=ANOMALY_COLOR, alpha=0.12, linewidth=0)
        ax.set_title(f"{cid} ({ship}): пример реконструкции")
        ax.set_xlabel("шаг внутри окна (10 минут)")
        ax.set_ylabel("значение канала (нормировано авторами датасета)")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9, frameon=False)
        _style(ax)
    return _save(fig, "03_reconstruction.png")


def plot_error_distribution() -> Path:
    metrics_data = _load("metrics_ae.json")["channels"]
    normal, anomalous = [], []
    for cid, row in metrics_data.items():
        path = config.ERRORS / f"lstm_w64_l16_{cid}.npz"
        if not path.exists():
            continue
        scores = np.load(path)["test_scores"]
        labels = point_labels(len(scores), label_row(cid)["sequences"]).astype(bool)
        valid = np.isfinite(scores) & (scores > 0)
        normal.append(scores[valid & ~labels])
        anomalous.append(scores[valid & labels])
    normal = np.concatenate(normal)
    anomalous = np.concatenate(anomalous)
    upper = np.quantile(np.concatenate([normal, anomalous]), 0.999)
    bins = np.logspace(np.log10(max(1e-5, min(normal.min(), anomalous.min()))),
                       np.log10(upper), 60)

    fig, ax = plt.subplots(figsize=(11, 6), constrained_layout=True)
    ax.hist(normal, bins=bins, density=True, alpha=0.55, color=NORMAL_COLOR, label="норма")
    ax.hist(anomalous, bins=bins, density=True, alpha=0.55, color=ANOMALY_COLOR, label="аномалия")
    ax.set_xscale("log")
    ax.set_xlabel("покадровая ошибка реконструкции, нормированные единицы (лог. шкала)")
    ax.set_ylabel("плотность (лог. шкала)")
    ax.set_yscale("log")
    ax.set_title("Распределение ошибок LSTM-AE: аномалии смещены вправо, но распределения пересекаются")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    _style(ax, "both")
    return _save(fig, "04_error_distribution.png")


def plot_threshold() -> Path:
    cid = "M-6"
    data = np.load(config.ERRORS / f"lstm_w64_l16_{cid}.npz")
    scores = data["test_scores"]
    val = data["val_scores"]
    static = threshold.quantile_threshold(val, config.THRESHOLD_QUANTILE)
    dynamic = threshold.dynamic_threshold(scores, static, config.DYNAMIC_WINDOW, config.DYNAMIC_K)
    labels = point_labels(len(scores), label_row(cid)["sequences"]).astype(bool)
    steps = np.arange(len(scores))
    upper = np.quantile(scores[np.isfinite(scores)], 0.995)

    fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
    ax.plot(steps, scores, color="#34495e", linewidth=1.0, label="ошибка LSTM-AE")
    ax.axhline(static, color="#e67e22", linestyle="--", linewidth=1.6,
               label=f"static q99 = {static:.4f}")
    ax.plot(steps, dynamic, color="#8e44ad", linewidth=1.6, label="dynamic median + 4·MAD")
    for i in np.flatnonzero(labels):
        ax.axvspan(i - 0.5, i + 0.5, color=ANOMALY_COLOR, alpha=0.10, linewidth=0)
    ax.set_ylim(0, upper)
    ax.set_xlabel("шаг test (10 минут)")
    ax.set_ylabel("ошибка реконструкции, нормированные единицы")
    ax.set_title(f"{cid} (MSL): ошибка, два порога и размеченная аномалия")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)

    inset = ax.inset_axes([0.52, 0.50, 0.40, 0.36])
    inset.plot(steps, scores, color="#34495e", linewidth=1.0)
    inset.axhline(static, color="#e67e22", linestyle="--", linewidth=1.4)
    inset.plot(steps, dynamic, color="#8e44ad", linewidth=1.4)
    inset.axvspan(1800, 2000, color="#f0f0f0", zorder=0)
    inset.set_xlim(1800, 2000)
    inset.set_ylim(0, 0.25)
    inset.set_title("зум: шаги 1800–2000", fontsize=9)
    inset.tick_params(labelsize=8)
    inset.grid(alpha=0.25)
    ax.indicate_inset_zoom(inset, edgecolor="#7f8c8d", alpha=0.6)
    _style(ax)
    return _save(fig, "05_threshold_M-6.png")


def plot_channel_metrics() -> Path:
    channels = _load("metrics_ae.json")["channels"]
    rows = [(cid, row["coverage_pct"], row["lstm"]["event"]["fbeta"], row["spacecraft"])
            for cid, row in channels.items() if "lstm" in row]
    aggregate = metrics.aggregate({cid: row["lstm"] for cid, row in channels.items()
                                  if "lstm" in row})
    level = aggregate["event"]["fbeta"]

    fig, ax = plt.subplots(figsize=(12, 7), constrained_layout=True)
    for ship, color in (("SMAP", SMAP_COLOR), ("MSL", MSL_COLOR)):
        subset = [r for r in rows if r[3] == ship]
        ax.scatter([r[1] for r in subset], [r[2] for r in subset], s=48, color=color,
                   alpha=0.8, edgecolor="white", label=f"{ship} ({len(subset)})")
    ax.axhline(level, color="#333333", linestyle=":", linewidth=1.5,
               label=f"micro F0.5 = {level:.3f}")
    top = sorted(rows, key=lambda r: r[2], reverse=True)[:4]
    for cid, coverage, f05, _ in top:
        ax.annotate(cid, (coverage, f05), xytext=(8, 4), textcoords="offset points", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("покрытие аномалиями test, % (лог. шкала)")
    ax.set_ylabel("event-wise F0.5 (static threshold)")
    ax.set_title("Качество по каналам: высокое покрытие не гарантирует высокий F0.5")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    _style(ax, "both")
    return _save(fig, "06_channel_metrics.png")


def plot_baselines() -> Path:
    baseline = _load("summary_baselines.json")["methods"]
    ae = _load("metrics_ae.json")["channels"]

    def ae_values(arch: str, dynamic: bool) -> tuple[float, float]:
        selected = {}
        for cid, row in ae.items():
            if arch not in row:
                continue
            selected[cid] = row[arch]["dynamic"] if dynamic else row[arch]
        aggregate = metrics.aggregate(selected)
        return aggregate["event"]["fbeta"], aggregate["point"]["f1"]

    has_denoise = any("denoising" in row for row in ae.values())
    labels = ["LSTM-AE", "vanilla AE"] + (["denoising LSTM-AE"] if has_denoise else [])
    labels += ["persistence", "constant", "statistical", "linear", "PCA"]
    static_f05 = [ae_values("lstm", False)[0], ae_values("vanilla", False)[0]]
    static_f1 = [ae_values("lstm", False)[1], ae_values("vanilla", False)[1]]
    dynamic_f05 = [ae_values("lstm", True)[0], ae_values("vanilla", True)[0]]
    dynamic_f1 = [ae_values("lstm", True)[1], ae_values("vanilla", True)[1]]
    if has_denoise:
        static_f05.append(ae_values("denoising", False)[0])
        static_f1.append(ae_values("denoising", False)[1])
        dynamic_f05.append(ae_values("denoising", True)[0])
        dynamic_f1.append(ae_values("denoising", True)[1])
    for key in ("persistence", "constant", "statistical", "linear", "pca"):
        static_f05.append(baseline[key]["aggregate"]["event"]["fbeta"])
        static_f1.append(baseline[key]["aggregate"]["point"]["f1"])
        dynamic_f05.append(baseline[key]["aggregate_dynamic"]["event"]["fbeta"])
        dynamic_f1.append(baseline[key]["aggregate_dynamic"]["point"]["f1"])

    x = np.arange(len(labels))
    width = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    for ax, static_values, dynamic_values, title in (
        (axes[0], static_f05, dynamic_f05, "Event-wise F0.5"),
        (axes[1], static_f1, dynamic_f1, "Point-wise F1"),
    ):
        ax.bar(x - width / 2, static_values, width, label="static q99", color="#4c72b0")
        ax.bar(x + width / 2, dynamic_values, width, label="dynamic median + 4·MAD",
               color="#dd8452")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_title(title)
        ax.set_ylim(0, max(max(static_values), max(dynamic_values)) * 1.35)
        ax.set_ylabel("метрика")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
        _style(ax)
    n_channels = len(ae)
    fig.suptitle(f"Автоэнкодеры (включая denoising) против простых baseline: {n_channels} канал(ов), два протокола порога")
    return _save(fig, "07_baselines.png")


def make_all() -> list[Path]:
    paths = [
        plot_data_overview(),
        plot_coverage(),
        plot_reconstruction(),
        plot_error_distribution(),
        plot_threshold(),
        plot_channel_metrics(),
        plot_baselines(),
    ]
    for path in paths:
        print(f"рисунок: {path.name} ({path.stat().st_size} Б)")
    return paths
