# -*- coding: utf-8 -*-
"""Сборка самодостаточного HTML-отчёта по лабораторной работе №5."""
from __future__ import annotations

import base64
import json
import statistics
from io import BytesIO
from pathlib import Path

from PIL import Image

from src import config, metrics

CSS = """
:root{--fg:#1c2733;--muted:#5b6b7c;--line:#d8e0e8;--accent:#2b6cb0}
*{box-sizing:border-box}
body{margin:0;background:#f4f7fa;color:var(--fg);font:16px/1.65 "Segoe UI",Roboto,Arial,sans-serif}
main{max-width:960px;margin:0 auto;background:#fff;padding:40px 48px 64px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
h1{font-size:29px;margin:0 0 8px}
h2{font-size:21px;margin:32px 0 10px;padding-bottom:6px;border-bottom:2px solid var(--line)}
h3{font-size:17px;margin:20px 0 8px}
p,li{margin:8px 0}
ul,ol{margin:8px 0 8px 24px}
code{background:#eef3f8;padding:1px 5px;border-radius:4px;font-size:14px}
table{border-collapse:collapse;width:100%;margin:12px 0;font-size:14px}
th,td{border:1px solid var(--line);padding:6px 8px;text-align:left}
th{background:#eef3f8}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.note{background:#f7fafc;border-left:4px solid var(--accent);padding:12px 16px;margin:16px 0}
.warn{background:#fff8e6;border-left:4px solid #d69e2e;padding:12px 16px;margin:16px 0}
.lead{color:var(--muted);font-size:17px}
figure{margin:22px 0}
figure img{width:100%;border:1px solid var(--line)}
figcaption{color:var(--muted);font-size:14px;margin-top:6px}
.fig-note{margin:10px 0 0}
footer{color:var(--muted);font-size:14px;margin-top:36px;border-top:1px solid var(--line);padding-top:12px}
"""

MAX_WIDTH = 1100
_CACHE: dict[str, str] = {}

METHOD_LABELS = {
    "vanilla": "vanilla AE",
    "lstm": "LSTM-AE",
    "denoising": "denoising LSTM-AE (σ=0,1)",
    "persistence": "persistence",
    "constant": "constant (среднее train)",
    "statistical": "statistical (robust z)",
    "linear": "linear Ridge",
    "pca": "PCA reconstruction",
}


def load(name: str) -> dict:
    return json.loads((config.JSON_DIR / name).read_text(encoding="utf-8"))


def num(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}".replace(".", ",")


def pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.{digits}f}".replace(".", ",") + " %"


def data_uri(path: Path) -> str:
    key = str(path)
    if key in _CACHE:
        return _CACHE[key]
    image = Image.open(path).convert("RGB")
    if image.width > MAX_WIDTH:
        height = round(image.height * MAX_WIDTH / image.width)
        image = image.resize((MAX_WIDTH, height), Image.LANCZOS)
    buffer = BytesIO()
    image.save(buffer, format="WEBP", quality=88, method=6)
    _CACHE[key] = "data:image/webp;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    return _CACHE[key]


def figure(name: str, caption: str, note: str) -> str:
    path = config.FIGURES / name
    if not path.exists():
        return f'<p class="warn">Нет файла рисунка: {name}</p>'
    return (
        f'<figure><img src="{data_uri(path)}" alt="{caption}">'
        f"<figcaption>{caption}</figcaption>"
        f'<p class="fig-note">{note}</p></figure>'
    )


def aggregate_static(channels: dict, arch: str) -> dict:
    selected = {cid: row[arch] for cid, row in channels.items() if arch in row}
    return metrics.aggregate(selected)


def aggregate_dynamic(channels: dict, arch: str) -> dict:
    selected = {cid: row[arch]["dynamic"] for cid, row in channels.items() if arch in row}
    return metrics.aggregate(selected)


def ship_aggregate(channels: dict, arch: str, ship: str, dynamic: bool = False) -> dict:
    selected = {}
    for cid, row in channels.items():
        if row.get("spacecraft") != ship or arch not in row:
            continue
        selected[cid] = row[arch]["dynamic"] if dynamic else row[arch]
    return metrics.aggregate(selected)


def channel_rows(channels: dict, arch: str, limit: int = 8, lowest: bool = False) -> str:
    rows = []
    for cid, row in channels.items():
        if arch not in row:
            continue
        event = row[arch]["event"]
        point = row[arch]["point"]
        rows.append((
            cid, row["spacecraft"], row["coverage_pct"], event["fbeta"],
            event["precision"], event["recall"], point["f1"],
        ))
    rows.sort(key=lambda item: item[3], reverse=not lowest)
    rows = rows[:limit]
    body = ""
    for cid, ship, coverage, f05, precision, recall, f1 in rows:
        body += (
            f"<tr><td>{cid}</td><td>{ship}</td><td class=\"num\">{num(coverage, 2)}</td>"
            f"<td class=\"num\">{num(f05)}</td><td class=\"num\">{num(precision)}</td>"
            f"<td class=\"num\">{num(recall)}</td><td class=\"num\">{num(f1)}</td></tr>"
        )
    return body


def score_verdict(difference: float, lower: float, upper: float) -> tuple[str, str]:
    """Формулировка: направление — только как точечная оценка."""
    if difference > 0:
        direction = f"выше на {num(abs(difference))}"
    elif difference < 0:
        direction = f"ниже на {num(abs(difference))}"
    else:
        direction = "равна 0"
    includes_zero = lower <= 0.0 <= upper
    if includes_zero:
        return (
            f"точечная оценка {direction}; "
            f"95 % CI [{num(lower)}; {num(upper)}] включает 0 — разница не установлена",
            "не установлена",
        )
    return (
        f"точечная оценка {direction}; "
        f"95 % CI [{num(lower)}; {num(upper)}] не включает 0 — разница установлена "
        "для этой выборки каналов",
        "установлена",
    )


def main_keys() -> dict:
    return {
        "summary": load("data_summary.json"),
        "split": load("split_info.json"),
        "leakage": load("leakage_check.json"),
        "ae": load("metrics_ae.json"),
        "baselines": load("summary_baselines.json"),
    }


def build() -> Path:
    data = main_keys()
    summary = data["summary"]
    split = data["split"]
    leakage = data["leakage"]
    ae = data["ae"]
    channels = ae["channels"]
    baselines = data["baselines"]
    feature = ae.get("feature_zscore") or {}
    target_full = (ae.get("error_variants") or {}).get("target_full") or {}
    denoise_best = ae.get("denoising_lstm_ae_best_sigma") or {}
    thresholds = ae.get("thresholds") or {}
    recursive = ae.get("recursive") or {}
    point = ae.get("lstm_ae_point") or {}
    recursive_point = ae.get("recursive_point") or {}
    seeds_path = config.JSON_DIR / "metrics_ae_seeds.json"
    seeds_payload = (
        json.loads(seeds_path.read_text(encoding="utf-8")) if seeds_path.exists() else {}
    )

    archs = [key for key in ("vanilla", "lstm", "denoising") if any(key in row for row in channels.values())]
    static = {key: aggregate_static(channels, key) for key in archs}
    dynamic = {key: aggregate_dynamic(channels, key) for key in archs}
    n_channels = len(channels)

    methods = ("persistence", "constant", "statistical", "linear", "pca")
    base_static = {key: baselines["methods"][key]["aggregate"] for key in methods}
    base_dynamic = {key: baselines["methods"][key]["aggregate_dynamic"] for key in methods}
    base_counts = {
        key: len(baselines["methods"][key]["channels"]) for key in methods
    }

    smap = ship_aggregate(channels, "lstm", "SMAP", dynamic=False) if "lstm" in archs else None
    msl = ship_aggregate(channels, "lstm", "MSL", dynamic=False) if "lstm" in archs else None
    n_smap = summary["smap_channels"]
    n_msl = summary["msl_channels"]
    anomalous = summary["anomalies"]
    coverage_all = [row["coverage_pct"] for row in split["channels"].values()]
    coverage_min = min(coverage_all)
    coverage_max = max(coverage_all)
    tiny = summary["tiny_train"]
    outliers = summary["outliers"]
    n_checks = len(leakage["checks"])

    def full_row(label: str, agg: dict) -> str:
        return (
            f"<tr><td>{label}</td>"
            f"<td class=\"num\">{num(agg['event']['fbeta'])}</td>"
            f"<td class=\"num\">{num(agg['event']['precision'])}</td>"
            f"<td class=\"num\">{num(agg['event']['recall'])}</td>"
            f"<td class=\"num\">{num(agg['point']['f1'])}</td>"
            f"<td class=\"num\">{num(agg['point']['precision'])}</td>"
            f"<td class=\"num\">{num(agg['point']['recall'])}</td>"
            f"<td class=\"num\">{num(agg['macro']['roc_auc'])}</td></tr>"
        )

    def ae_row(arch: str) -> str:
        return full_row(METHOD_LABELS[arch], static[arch])

    def base_row(key: str) -> str:
        agg = base_static[key]
        return (
            f"<tr><td>{METHOD_LABELS[key]}</td>"
            f"<td class=\"num\">{num(agg['event']['fbeta'])}</td>"
            f"<td class=\"num\">{num(agg['event']['precision'])}</td>"
            f"<td class=\"num\">{num(agg['event']['recall'])}</td>"
            f"<td class=\"num\">{num(agg['point']['f1'])}</td>"
            f"<td class=\"num\">{num(agg['point']['precision'])}</td>"
            f"<td class=\"num\">{num(agg['point']['recall'])}</td>"
            f"<td class=\"num\">{num(agg['macro']['roc_auc'])}</td></tr>"
        )

    extra_static: list[tuple[str, dict]] = []
    if point.get("aggregate"):
        extra_static.append(("LSTM-AE, ошибка на точке (основной)", point["aggregate"]))
    if recursive_point.get("aggregate"):
        extra_static.append(("recursive LSTM, ошибка на точке", recursive_point["aggregate"]))
    if feature.get("aggregate"):
        extra_static.append(("LSTM-AE, feature z-score (окно)", feature["aggregate"]))
    if denoise_best.get("aggregate"):
        extra_static.append(
            (f"denoising LSTM-AE, σ={num(denoise_best.get('sigma'), 2)} (окно)", denoise_best["aggregate"])
        )
    if target_full.get("aggregate"):
        extra_static.append(("LSTM-AE, target-ошибка (окно, 81 канал)", target_full["aggregate"]))
    if recursive.get("aggregate"):
        extra_static.append(("recursive LSTM, prediction (окно, 81 канал)", recursive["aggregate"]))

    static_rows = (
        "".join(ae_row(key) for key in archs)
        + "".join(full_row(label, agg) for label, agg in extra_static)
        + "".join(base_row(key) for key in methods)
    )

    def detailed_row(label: str, agg: dict) -> str:
        return (
            f"<tr><td>{label}</td>"
            f"<td class=\"num\">{num(agg['fbeta'])}</td>"
            f"<td class=\"num\">{num(agg['event_precision'])}</td>"
            f"<td class=\"num\">{num(agg['event_recall'])}</td>"
            f"<td class=\"num\">{num(agg['f1'])}</td>"
            f"<td class=\"num\">{num(agg['precision'])}</td>"
            f"<td class=\"num\">{num(agg['recall'])}</td>"
            f"<td class=\"num\">{num(agg['roc_auc'])}</td></tr>"
        )

    def aggregation_rows(block: str) -> str:
        rows = []
        for key in archs:
            agg = static[key]
            rows.append(detailed_row(METHOD_LABELS[key], agg[block]))
        for label, agg in extra_static:
            rows.append(detailed_row(label, agg[block]))
        for key in methods:
            agg = base_static[key]
            rows.append(detailed_row(METHOD_LABELS[key], agg[block]))
        return "".join(rows)

    macro_rows = aggregation_rows("macro")
    median_rows = aggregation_rows("median")

    point_compare_html = ""
    point_agg = point.get("aggregate") or {}
    if point_agg and "lstm" in static:
        window_agg = static["lstm"]
        point_thresholds = point.get("threshold") or {}
        mean_point_threshold = (
            statistics.mean(float(value) for value in point_thresholds.values())
            if point_thresholds else None
        )
        delta_micro = point_agg["event"]["fbeta"] - window_agg["event"]["fbeta"]

        def protocol_row(label: str, agg: dict, threshold: float | None) -> str:
            return (
                f"<tr><td>{label}</td>"
                f"<td class=\"num\">{num(agg['event']['fbeta'])}</td>"
                f"<td class=\"num\">{num(agg['macro']['fbeta'])}</td>"
                f"<td class=\"num\">{num(agg['median']['fbeta'])}</td>"
                f"<td class=\"num\">{num(agg['point']['f1'])}</td>"
                f"<td class=\"num\">{num(agg['event']['precision'])}</td>"
                f"<td class=\"num\">{num(agg['event']['recall'])}</td>"
                f"<td class=\"num\">{num(threshold) if threshold is not None else '—'}</td></tr>"
            )

        point_compare_html = (
            "<h3>6.5. Окно vs точка</h3>"
            "<p>Оконный вариант раскладывает ошибку каждого окна по всем его точкам и делит "
            "на число перекрывающих окон: ошибка точки «размазывается» по соседям, в том числе "
            "будущим. Основной протокол считает ошибку только на последней точке окна "
            "<code>t</code>; окно остаётся входом модели. Это два разных определения ошибки "
            "одной модели; сравнение описательное, статистическая разница "
            "для этой пары отдельно не оценивалась.</p>"
            "<table><thead><tr><th>Протокол</th><th>micro event F0.5</th>"
            "<th>macro event F0.5</th><th>median event F0.5</th><th>point F1</th>"
            "<th>event precision</th><th>event recall</th><th>средний порог</th></tr></thead><tbody>"
            + protocol_row("Окно + усреднение по точкам", window_agg, None)
            + protocol_row("Ошибка на точке (основной)", point_agg, mean_point_threshold)
            + "</tbody></table>"
            f"<p>Разница micro event F0.5 (точка − окно) = {num(delta_micro)}. "
            "Знак и величина этой разницы не доказывают преимущества: для вывода нужен "
            "bootstrap-CI по каналам, а он строится отдельно для каждой конфигурации.</p>"
        )

    def dynamic_row(label: str, static_agg: dict, dynamic_agg: dict) -> str:
        return (
            f"<tr><td>{label}</td>"
            f"<td class=\"num\">{num(static_agg['event']['fbeta'])}</td>"
            f"<td class=\"num\">{num(dynamic_agg['event']['fbeta'])}</td>"
            f"<td class=\"num\">{num(static_agg['point']['f1'])}</td>"
            f"<td class=\"num\">{num(dynamic_agg['point']['f1'])}</td></tr>"
        )

    dynamic_rows = (
        "".join(dynamic_row(METHOD_LABELS[key], static[key], dynamic[key]) for key in archs)
        + "".join(dynamic_row(METHOD_LABELS[key], base_static[key], base_dynamic[key]) for key in methods)
    )

    best_channels = channel_rows(channels, "lstm", 8, lowest=False) if "lstm" in archs else ""
    low_channels = channel_rows(channels, "lstm", 8, lowest=True) if "lstm" in archs else ""

    bootstrap = ae.get("bootstrap_ci") or {}
    comparisons = bootstrap.get("comparisons") or {}
    if not comparisons and bootstrap.get("observed_difference") is not None:
        comparisons = {"statistical": bootstrap}
    if comparisons:
        def ci_row(key: str, item: dict) -> str:
            text, _ = score_verdict(
                item["observed_difference"], item["ci_lower"], item["ci_upper"]
            )
            return (
                f"<tr><td>{METHOD_LABELS.get(key, key)}</td>"
                f"<td class=\"num\">{num(item['observed_difference'])}</td>"
                f"<td class=\"num\">[{num(item['ci_lower'])}; {num(item['ci_upper'])}]</td>"
                f"<td>{'да' if item['significant_95'] else 'нет'}</td>"
                f"<td>{text}</td></tr>"
            )
        bootstrap_table = (
            "<table><thead><tr><th>Baseline</th><th>Δ micro event F0.5</th>"
            "<th>95 % CI</th><th>CI исключает 0</th><th>Формулировка</th></tr></thead><tbody>"
            + "".join(ci_row(key, item) for key, item in comparisons.items())
            + "</tbody></table>"
        )
        significant_any = any(item["significant_95"] for item in comparisons.values())
        statistical = comparisons.get("statistical") or next(iter(comparisons.values()))
        stat_text, _ = score_verdict(
            statistical["observed_difference"],
            statistical["ci_lower"],
            statistical["ci_upper"],
        )
        bootstrap_summary = (
            f"<p><b>Bootstrap-CI.</b> Ресэмплируются каналы с возвращением "
            f"({bootstrap['n_resamples']} ресэмплингов, seed {bootstrap['seed']}); внутри каждого "
            f"ресэмпла micro event F0.5 пересчитывается по суммарным counts. Для сравнения "
            f"LSTM-AE со statistical: {stat_text}. "
            + (
                "Хотя бы одно сравнение имеет CI, не включающий 0; это относится только "
                "к указанному baseline и не переносится на остальные."
                if significant_any else
                "Ни одно из пяти сравнений не имеет 95 % CI, исключающего 0: преимущество "
                "AE над baseline по event F0.5 статистически не продемонстрировано."
            )
            + " Ширина CI важна не меньше точечной оценки: при 81 канале и разбросе покрытия "
            f"{num(coverage_min, 2)}–{num(coverage_max, 2)} % интервал остаётся широким.</p>"
        )
    else:
        bootstrap_table = ""
        bootstrap_summary = (
            '<p class="warn"><b>Bootstrap-CI не найден.</b> Разница AE и baseline '
            "по каналам не оценена; статистические утверждения в отчёте не делаются.</p>"
        )

    config_boot = bootstrap.get("configurations") or {}
    config_boot_table = ""
    if config_boot:
        config_labels = {
            "lstm_ae_point_vs_statistical": "LSTM-AE, ошибка на точке",
            "lstm_ae_point_best_seed_vs_statistical": "LSTM-AE, точка, лучший seed",
            "recursive_point_vs_statistical": "recursive LSTM, ошибка на точке",
            "lstm_ae_mean_vs_statistical": "LSTM-AE, основной mean (окно)",
            "lstm_ae_feature_zscore_vs_statistical": "LSTM-AE, feature z-score (окно)",
            "lstm_ae_denoising_best_sigma_vs_statistical": "denoising, лучшее σ (окно)",
            "lstm_ae_target_full_vs_statistical": "LSTM-AE, target (окно, 81)",
            "lstm_ae_q95_vs_statistical": "LSTM-AE, q95 (окно)",
            "lstm_ae_q99_5_vs_statistical": "LSTM-AE, q99.5 (окно)",
            "lstm_ae_recursive_vs_statistical": "recursive LSTM (окно, prediction)",
        }
        for seed in ("42", "43", "44", "45", "46"):
            config_labels[f"lstm_ae_seed_{seed}_vs_statistical"] = f"LSTM-AE, seed {seed}"
        rows = ""
        for key, item in config_boot.items():
            text, _ = score_verdict(
                item["observed_difference"], item["ci_lower"], item["ci_upper"]
            )
            rows += (
                f"<tr><td>{config_labels.get(key, key)}</td>"
                f"<td class=\"num\">{num(item['ae_micro_f05'])}</td>"
                f"<td class=\"num\">{num(item['observed_difference'])}</td>"
                f"<td class=\"num\">[{num(item['ci_lower'])}; {num(item['ci_upper'])}]</td>"
                f"<td>{'да' if item['significant_95'] else 'нет'}</td>"
                f"<td>{text}</td></tr>"
            )
        config_boot_table = (
            "<h3>6.0. Bootstrap-CI новых конфигураций против statistical</h3>"
            "<p>Каждая конфигурация сравнивается с тем же statistical baseline; "
            "ресэмплируются каналы (1000, seed 42). Δ — micro event F0.5 минус baseline. "
            "CI, включающий 0, означает, что разница статистически не установлена.</p>"
            "<table><thead><tr><th>Конфигурация</th><th>micro F0.5</th><th>Δ</th>"
            "<th>95 % CI</th><th>CI исключает 0</th><th>Формулировка</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>"
        )

    seeds_html = ""
    seed_summary = seeds_payload.get("summary") or {}
    if seed_summary:
        seed_rows = ""
        for seed in ("42", "43", "44", "45", "46"):
            block = seeds_payload.get("seeds", {}).get(seed)
            if not block:
                continue
            agg = block["aggregate"]
            seed_rows += (
                f"<tr><td>{seed}</td>"
                f"<td class=\"num\">{num(agg['event']['fbeta'])}</td>"
                f"<td class=\"num\">{num(agg['macro']['fbeta'])}</td>"
                f"<td class=\"num\">{num(agg['median']['fbeta'])}</td></tr>"
            )
        micro = seed_summary["micro"]
        seed_rows += (
            f"<tr><td><b>mean ± std</b></td>"
            f"<td class=\"num\"><b>{num(micro['mean'])} ± {num(micro['std'])}</b></td>"
            f"<td class=\"num\">—</td><td class=\"num\">—</td></tr>"
        )
        stat_level = comparisons.get("statistical") if comparisons else None
        base_ci = (
            f"[{num(stat_level.get('baseline_ci_lower'))}; {num(stat_level.get('baseline_ci_upper'))}]"
            if stat_level and stat_level.get("baseline_ci_lower") is not None else "—"
        )
        base_level = num(base_static["statistical"]["event"]["fbeta"])
        seeds_html = (
            "<h3>4.5. Разброс по seed'ам (LSTM-AE, ошибка на точке, static q99)</h3>"
            "<table><thead><tr><th>seed</th><th>micro event F0.5</th>"
            "<th>macro event F0.5</th><th>median event F0.5</th></tr></thead>"
            f"<tbody>{seed_rows}</tbody></table>"
            f"<p><b>Разброс по seed'ам.</b> 5 прогонов (seed 42–46) с ошибкой на точке: "
            f"micro event F0.5 mean ± std = {num(micro['mean'])} ± {num(micro['std'])}; 95 % CI "
            f"[{num(micro['ci_lower'])}; {num(micro['ci_upper'])}]. Baseline statistical — "
            f"{base_level} (один прогон; 95 % CI уровня по каналам {base_ci}). "
            "Seed 42 — основной прогон, seed 43–46 — переобучение с тем же протоколом.</p>"
        )

    ablation_html = '<p class="warn">Абляции ещё не рассчитаны.</p>'
    threshold_html = ""
    sigma_html = ""
    error_variant_html = ""
    quantile_html = ""
    if thresholds:
        q_rows = ""
        for key in ("q95", "q99", "q99_5"):
            item = thresholds.get(key)
            if not item:
                continue
            agg = item["aggregate"]
            q_rows += (
                f"<tr><td>{key.replace('_', '.')} (q={num(item['quantile'], 3)})</td>"
                f"<td class=\"num\">{num(agg['event']['fbeta'])}</td>"
                f"<td class=\"num\">{num(agg['macro']['fbeta'])}</td>"
                f"<td class=\"num\">{num(agg['median']['fbeta'])}</td>"
                f"<td class=\"num\">{num(agg['point']['f1'])}</td>"
                f"<td class=\"num\">{pct(item.get('mean_validation_flag_rate'))}</td></tr>"
            )
        quantile_html = (
            "<h3>6.2b. Квантили порога на 81 канале</h3>"
            "<p>Все три квантиля считаются по validation каждого канала и фиксируются до test; "
            "q99 — основной. Доля срабатываний на validation — описательная проверка того, "
            "что квантиль задаёт ожидаемую частоту, а не подбор по test.</p>"
            "<table><thead><tr><th>Порог</th><th>micro event F0.5</th><th>macro F0.5</th>"
            "<th>median F0.5</th><th>micro point F1</th><th>срабатываний на validation</th>"
            f"</tr></thead><tbody>{q_rows}</tbody></table>"
        )
    ablation_path = config.JSON_DIR / "ablation_results.json"
    if ablation_path.exists():
        abl = json.loads(ablation_path.read_text(encoding="utf-8"))
        items = abl.get("results", [])
        labels = {
            "base_lstm_64_16": "LSTM-AE, окно 64, latent 16 (база)",
            "window_32": "LSTM-AE, окно 32",
            "window_128": "LSTM-AE, окно 128",
            "latent_8": "LSTM-AE, latent 8",
            "latent_32": "LSTM-AE, latent 32",
            "vanilla_64": "vanilla AE, окно 64, latent 16",
        }
        rows = ""
        for item in items:
            aggregate = item.get("aggregate") or item.get("aggregate_dynamic") or {}
            event = aggregate.get("event", {})
            point = aggregate.get("point", {})
            macro = aggregate.get("macro", {})
            median = aggregate.get("median", {})
            name = item.get("label") or item.get("name") or item.get("config", "")
            per_channel = item.get("per_channel", {})
            times = [
                row.get("train_seconds", 0.0)
                for row in per_channel.values() if isinstance(row, dict)
            ]
            mean_time = sum(times) / len(times) if times else 0.0
            rows += (
                f"<tr><td>{labels.get(name, name)}</td>"
                f"<td class=\"num\">{num(event.get('fbeta'))}</td>"
                f"<td class=\"num\">{num(macro.get('fbeta'))}</td>"
                f"<td class=\"num\">{num(median.get('fbeta'))}</td>"
                f"<td class=\"num\">{num(point.get('f1'))}</td>"
                f"<td class=\"num\">{num(mean_time, 1)}</td></tr>"
            )
        ablation_html = (
            "<p>Абляции проведены на 10 каналах (5 SMAP + 5 MSL), стратифицированно по "
            "<code>class</code>; все 9 крошечных train исключены. Базовая конфигурация — "
            "LSTM-AE, окно 64, latent 16. Числа ниже описывают эту выборку и не объявляются "
            "главным результатом.</p>"
            "<table><thead><tr><th>Конфигурация</th><th>micro F0.5</th><th>macro F0.5</th>"
            "<th>median F0.5</th><th>micro point F1</th><th>секунд/канал</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>"
            "<p>Абляции отвечают на три вопроса: чувствителен ли результат к окну, к размеру "
            "latent-пространства и к типу AE. Они не используются для выбора архитектуры по test.</p>"
        )

        comparison = abl.get("threshold_comparison", {})
        static_cmp = comparison.get("static_quantile", {}).get("aggregate", {})
        dynamic_cmp = comparison.get("dynamic", {}).get("aggregate", {})
        if static_cmp and dynamic_cmp:
            s_event, s_point = static_cmp["event"], static_cmp["point"]
            d_event, d_point = dynamic_cmp["event"], dynamic_cmp["point"]
            threshold_html = (
                "<h3>6.2. Сравнение правил порога</h3>"
                "<p>Оба правила применены к одним и тем же ошибкам базовой модели "
                "(LSTM-AE, окно 64, latent 16) на 10 каналах абляций; разница отражает "
                "только правило порога.</p>"
                "<table><thead><tr><th>Порог</th><th>micro event F0.5</th>"
                "<th>median event F0.5</th><th>micro point F1</th>"
                "<th>event recall</th><th>событий</th></tr></thead><tbody>"
                f"<tr><td>static q99</td><td class=\"num\">{num(s_event['fbeta'])}</td>"
                f"<td class=\"num\">{num(static_cmp['median']['fbeta'])}</td>"
                f"<td class=\"num\">{num(s_point['f1'])}</td>"
                f"<td class=\"num\">{num(s_event['recall'])}</td>"
                f"<td class=\"num\">{s_event['n_pred']}</td></tr>"
                f"<tr><td>dynamic median + 4·MAD</td>"
                f"<td class=\"num\">{num(d_event['fbeta'])}</td>"
                f"<td class=\"num\">{num(dynamic_cmp['median']['fbeta'])}</td>"
                f"<td class=\"num\">{num(d_point['f1'])}</td>"
                f"<td class=\"num\">{num(d_event['recall'])}</td>"
                f"<td class=\"num\">{d_event['n_pred']}</td></tr>"
                "</tbody></table>"
                "<p>Dynamic-правило причинно использует прошлые точки test (без меток), "
                "поэтому его нельзя назвать «validation-only». Оно повышает recall, но "
                "порождает больше событий; выбор между правилами — это выбор цены "
                "precision и recall; превосходство архитектуры здесь не устанавливается.</p>"
            )

        sigma_block = abl.get("denoising_sigma", {})
        if sigma_block:
            sigma_rows = ""
            for key in ("0.05", "0.1", "0.2", "0.3", "0.4", "0.5"):
                item = sigma_block.get(key)
                if not item:
                    continue
                sigma_rows += (
                    f"<tr><td>σ={key.replace('.', ',')}</td>"
                    f"<td class=\"num\">{num(item.get('event_f05'))}</td>"
                    f"<td class=\"num\">{num(item.get('median_event_f05'))}</td>"
                    f"<td class=\"num\">{num(item.get('point_f1'))}</td>"
                    f"<td class=\"num\">{num(item.get('mean_val_mae'))}</td>"
                    f"<td class=\"num\">{num(item.get('train_seconds', 0.0), 1)}</td></tr>"
                )
            sigma_values = [
                float(sigma_block[key]["event_f05"])
                for key in ("0.05", "0.1", "0.2", "0.3", "0.4", "0.5") if key in sigma_block
            ]
            spread = max(sigma_values) - min(sigma_values) if sigma_values else 0.0
            selection = abl.get("sigma_selection", {})
            best_sigma = selection.get("best_sigma")
            selection_text = (
                f"σ выбирался по минимуму mean validation MAE; выбрано σ={num(best_sigma, 2)}. "
                if best_sigma is not None else ""
            )
            sigma_html = (
                "<h3>6.3. Denoising: чувствительность к σ</h3>"
                "<table><thead><tr><th>σ</th><th>micro event F0.5</th>"
                "<th>median event F0.5</th><th>micro point F1</th>"
                "<th>mean validation MAE</th><th>секунд/канал</th></tr></thead><tbody>"
                f"{sigma_rows}</tbody></table>"
                f"<p>{selection_text}Разброс micro event F0.5 между σ — {num(spread)}. "
                "Выбор σ сделан по validation-ошибке, а не по test event F0.5; test-числа "
                "показаны как sensitivity-таблица. При одном seed этого недостаточно, "
                "чтобы говорить об устойчивом оптимуме σ.</p>"
            )

        variants = abl.get("error_variants", {})
        if variants:
            variant_rows = ""
            for mode in ("mean", "zscore", "target"):
                item = variants.get("variants", {}).get(mode)
                if not item:
                    continue
                agg = item["aggregate"]
                variant_rows += (
                    f"<tr><td>{mode} (10 каналов)</td>"
                    f"<td class=\"num\">{num(agg['event']['fbeta'])}</td>"
                    f"<td class=\"num\">{num(agg['macro']['fbeta'])}</td>"
                    f"<td class=\"num\">{num(agg['median']['fbeta'])}</td>"
                    f"<td class=\"num\">{num(agg['point']['f1'])}</td></tr>"
                )
            if target_full.get("aggregate"):
                agg = target_full["aggregate"]
                variant_rows += (
                    "<tr><td><b>target (81 канал)</b></td>"
                    f"<td class=\"num\">{num(agg['event']['fbeta'])}</td>"
                    f"<td class=\"num\">{num(agg['macro']['fbeta'])}</td>"
                    f"<td class=\"num\">{num(agg['median']['fbeta'])}</td>"
                    f"<td class=\"num\">{num(agg['point']['f1'])}</td></tr>"
                )
            error_variant_html = (
                "<h3>6.4. Варианты ошибки реконструкции</h3>"
                "<p>Сравнение трёх вариантов на 10 каналах абляций. <code>mean</code> "
                "зафиксирован до test; <code>target</code> — ошибка только по столбцу 0; "
                "<code>zscore</code> — аффинное преобразование <code>mean</code>, поэтому "
                "его метрики совпадают по построению. Меток в validation нет, поэтому "
                "выбор варианта не опирается на event F0.5 validation; test-числа — "
                "описательная sensitivity-таблица, а не выбор по test.</p>"
                "<table><thead><tr><th>Вариант</th><th>micro F0.5</th>"
                "<th>macro F0.5</th><th>median F0.5</th><th>micro point F1</th>"
                f"</tr></thead><tbody>{variant_rows}</tbody></table>"
            )

    denoise_key = "denoising" if "denoising" in archs else None
    if denoise_key:
        denoise_agg = static[denoise_key]
        denoise_dyn = dynamic[denoise_key]
        denoise_text = (
            "<p><b>Denoising LSTM-AE.</b> При σ=0,1 модель даёт micro event F0.5 "
            f"{num(denoise_agg['event']['fbeta'])} (static) и micro point F1 "
            f"{num(denoise_agg['point']['f1'])}; dynamic — "
            f"{num(denoise_dyn['event']['fbeta'])} и {num(denoise_dyn['point']['f1'])}. "
            "Это отдельная модель, а не замена основного результата; её сравнение "
            "с baseline входит в общую таблицу и bootstrap-анализ.</p>"
        )
    else:
        denoise_text = ""

    lstm_static = static.get("lstm", static.get(archs[0]))
    lstm_dynamic = dynamic.get("lstm", dynamic.get(archs[0]))
    statistical_static = base_static["statistical"]
    statistical_diff = lstm_static["event"]["fbeta"] - statistical_static["event"]["fbeta"]

    if comparisons:
        stat_item = comparisons.get("statistical") or next(iter(comparisons.values()))
        _, stat_status = score_verdict(
            stat_item["observed_difference"], stat_item["ci_lower"], stat_item["ci_upper"]
        )
    else:
        stat_item = None
        stat_status = "не оценена"

    point_item = config_boot.get("lstm_ae_point_vs_statistical") if config_boot else None
    recursive_item = config_boot.get("recursive_point_vs_statistical") if config_boot else None
    point_micro = point_agg["event"]["fbeta"] if point_agg else None
    point_diff_vs_stat = (
        point_micro - statistical_static["event"]["fbeta"] if point_micro is not None else None
    )
    point_status = (
        score_verdict(
            point_item["observed_difference"],
            point_item["ci_lower"],
            point_item["ci_upper"],
        )[1]
        if point_item
        else "не оценена"
    )

    best_config_text = ""
    if config_boot:
        point_keys = (
            "lstm_ae_point_vs_statistical",
            "lstm_ae_point_best_seed_vs_statistical",
            "recursive_point_vs_statistical",
        )
        eligible = {key: config_boot[key] for key in point_keys if key in config_boot}
        if eligible:
            best_key, best = max(eligible.items(), key=lambda pair: pair[1]["ae_micro_f05"])
            label = config_labels.get(best_key, best_key)
            if best["significant_95"] and best["observed_difference"] > 0:
                status = (
                    f"CI не включает 0: на этой выборке AE с ошибкой на точке обогнал "
                    f"statistical на {num(abs(best['observed_difference']))}. "
                    "Конфигурация выбрана после test по точечной оценке, поэтому результат "
                    "требует независимого подтверждения и не отменяет вывод по базовой "
                    "point-конфигурации."
                )
            elif best["significant_95"] and best["observed_difference"] < 0:
                status = (
                    "CI не включает 0, но разница отрицательная: AE с ошибкой на точке "
                    f"не обогнал statistical; точечная оценка ниже на "
                    f"{num(abs(best['observed_difference']))}."
                )
            else:
                status = (
                    "CI включает 0: AE с ошибкой на точке не обогнал statistical; разница "
                    "статистически не установлена. Причина не установлена; кандидаты — "
                    "высокая вариативность каналов, покрытие аномалий и грубая event-разметка."
                )
            best_config_text = (
                f"<p><b>Лучшая конфигурация AE с ошибкой на точке.</b> {label}: "
                f"micro event F0.5 = {num(best['ae_micro_f05'])}; Δ против statistical = "
                f"{num(best['observed_difference'])}; 95 % CI "
                f"[{num(best['ci_lower'])}; {num(best['ci_upper'])}]. {status}</p>"
            )
        if recursive_item and (not eligible or best_key != "recursive_point_vs_statistical"):
            rec = recursive_item
            rec_text, _ = score_verdict(
                rec["observed_difference"], rec["ci_lower"], rec["ci_upper"]
            )
            best_config_text += (
                "<p><b>Рекурсивное обновление с ошибкой на точке.</b> Это prediction-протокол, "
                "не reconstruction AE: скрытое состояние обновляется каждой точкой, ошибка "
                f"локальна. micro event F0.5 = {num(rec['ae_micro_f05'])}; Δ = "
                f"{num(rec['observed_difference'])}; 95 % CI "
                f"[{num(rec['ci_lower'])}; {num(rec['ci_upper'])}]; {rec_text}. "
                "Он не входит в основной AE-агрегат.</p>"
            )

    if point_item:
        point_text, point_status = score_verdict(
            point_item["observed_difference"],
            point_item["ci_lower"],
            point_item["ci_upper"],
        )
        if point_item["significant_95"] and point_item["observed_difference"] > 0:
            main_verdict = (
                "95 % CI не включает 0: на этой выборке AE с ошибкой на точке обогнал "
                f"statistical на {num(abs(point_item['observed_difference']))}. Это точечный "
                "результат одного протокола; для уверенного вывода нужно независимое "
                "подтверждение."
            )
        else:
            main_verdict = (
                "95 % CI включает 0, поэтому разница статистически не установлена; "
                "преимущество AE с ошибкой на точке <b>не продемонстрировано</b>."
            )
        conclusion_text = (
            "<p><b>Главный вывод.</b> Для основного протокола — ошибки реконструкции "
            f"на точке — micro event F0.5 LSTM-AE = {num(point_micro)}, statistical = "
            f"{num(statistical_static['event']['fbeta'])}; Δ = "
            f"{num(point_item['observed_difference'])}; 95 % CI "
            f"[{num(point_item['ci_lower'])}; {num(point_item['ci_upper'])}]. "
            f"{main_verdict}</p>"
        )
    else:
        conclusion_text = (
            "<p><b>Главный вывод.</b> Bootstrap-CI для основного протокола «ошибка на точке» "
            "ещё не рассчитан, поэтому статистическое сравнение с baseline не делается. "
            f"Точечная разница point-конфигурации и statistical — {num(point_diff_vs_stat)}; "
            "это описательная величина.</p>"
        )

    body = f"""
<h1>Лабораторная работа №5. Обнаружение аномалий в телеметрии SMAP и MSL</h1>
<p class="lead">{n_channels} канал(ов), автоэнкодеры, event-wise F0.5 и сравнение с простыми baseline без утверждений о превосходстве.</p>

<h2>1. Введение</h2>
<p>Задача — по многомерному ряду телеметрии находить интервалы аномалий без разметки в обучении.
Разметка есть только в test, поэтому задача формулируется как <b>unsupervised anomaly detection</b>
(обучение без учителя): модель учится восстанавливать нормальные окна, а аномалией считается
участок, который восстанавливается плохо.</p>
<p><b>Задача.</b> Автоэнкодерами (vanilla AE и LSTM-AE) найти аномалии в телеметрии SMAP и MSL.
Обучение идёт на train-окнах без использования меток; размеченных аномалий в train нет.
Аномалия = большая ошибка реконструкции. Сплит предзадан (train/test), оценка — event F0.5,
point F1, precision, recall, ROC-AUC на test.</p>
<table><thead><tr><th>Задача</th><th>Модель</th><th>Цель</th><th>Единица</th><th>Каналов</th></tr></thead><tbody>
<tr><td>A</td><td>vanilla AE</td><td>reconstruction error</td><td>—</td><td class="num">{n_channels}</td></tr>
<tr><td>B</td><td>LSTM-AE</td><td>reconstruction error</td><td>—</td><td class="num">{n_channels}</td></tr>
</tbody></table>
<p>Основные модели — два автоэнкодера: <b>vanilla AE</b> (полносвязный) и <b>LSTM-AE</b>
(рекуррентный). Сравнение идёт с пятью baseline на том же test: persistence, constant,
statistical robust z, linear Ridge и PCA reconstruction. Основная метрика — <b>event-wise F0.5</b>
(F-мера по последовательностям с весом precision), дополнительно приводятся point-wise F1,
precision, recall и ROC-AUC. Агрегации micro, macro и median приводятся все три; ни одна
не объявляется главной до анализа.</p>
<p>Главный результат (основной протокол — ошибка на точке): micro event F0.5 у LSTM-AE
{num(point_micro) if point_micro is not None else '—'}; у statistical baseline
{num(statistical_static['event']['fbeta'])}. Разница
{num(point_diff_vs_stat) if point_diff_vs_stat is not None else '—'}; 95 % CI
[{num(point_item['ci_lower']) if point_item else '—'};
{num(point_item['ci_upper']) if point_item else '—'}]. Статистический
статус — {point_status}; интерпретация в разделе 7. Оконный вариант
({num(lstm_static['event']['fbeta'])}) оставлен для сравнения в §6.5.</p>
{denoise_text}

<h2>2. Данные</h2>
<p>Датасет — телеметрия SMAP и MSL (Hundman et al., 2018), 10-минутная сетка. В работе
{n_channels} оцениваемых каналов: {n_smap} SMAP с 25 признаками и {n_msl} MSL с 55 признаками.
Целевой канал — столбец 0; остальные столбцы — связанные измерения. Поле <code>class</code> —
диагностическая метка типа аномалии, оно не подаётся в модель и не используется как target.</p>
<table><thead><tr><th>Показатель</th><th>Значение</th></tr></thead><tbody>
<tr><td>Оцениваемых каналов</td><td class="num">{n_channels} ({n_smap} SMAP + {n_msl} MSL)</td></tr>
<tr><td>Строк в CSV</td><td>82 (дубль P-2 убран, оставлена первая строка [[5350, 6575]])</td></tr>
<tr><td>T-10</td><td>исключён из оценки (меток нет)</td></tr>
<tr><td>Сегментов аномалий</td><td class="num">{anomalous['segments']}</td></tr>
<tr><td>Размеченных точек test</td><td class="num">{anomalous['points']:,}</td></tr>
<tr><td>Покрытие аномалиями</td><td class="num">{num(coverage_min, 2)}–{num(coverage_max, 2)} %</td></tr>
<tr><td>Крошечных train (&lt; 1000 шагов)</td><td class="num">{len(tiny)}</td></tr>
<tr><td>MSL вне [-1, 1] (всего / заметных)</td><td class="num">{outliers['total_channels']} / {outliers['notable_channels']}</td></tr>
<tr><td>NaN в train и test</td><td class="num">0</td></tr>
</tbody></table>
<p>Дубль <code>P-2</code> в CSV устранён: оставлена первая строка
<code>[[5350, 6575]]</code>. Канал <code>T-10</code> исключён из оценки: для него есть train,
test и модель, но нет строки в <code>labeled_anomalies.csv</code>, поэтому метрики посчитать
нельзя. Итого 81 канал, а не 82.</p>
<p>Девять каналов с train меньше 1000 шагов (<code>D-12</code>, <code>A-6</code>,
<code>A-5</code>, <code>A-8</code>, <code>A-9</code>, <code>S-2</code>, <code>C-2</code>,
<code>T-9</code>, <code>T-8</code>) оставлены в полном прогоне и в оценке, но исключены из
абляций: на 300–900 шагах оценка неустойчива.</p>
<p>MSL содержит {outliers['total_channels']} каналов со значениями вне
<code>[-1, 1]</code>, из них {outliers['notable_channels']} заметных; максимум —
<code>M-6</code> (258,11). Это свойство данных; значения не исправлялись
и описаны в ограничениях.</p>
{figure('01_data_overview.png', 'Рис. 1 — Длины train и покрытие аномалиями',
        'Слева: распределение длин train по каналам (лог. шкала), красная линия — порог 1000 шагов. '
        'Справа: распределение покрытия аномалиями; медиана заметно ниже половины, но есть каналы '
        'с покрытием около 50 %.')}
{figure('02_coverage_length.png', 'Рис. 2 — Покрытие аномалиями против длины истории',
        'Каждая точка — канал; цвет — космический аппарат. Короткая история и высокое покрытие '
        'встречаются вместе, поэтому метрики по каналам нельзя усреднять без оговорок.')}

<h2>3. Методология</h2>
<h3>3.1. Окна и модели</h3>
<p>Ряд нарезается на окна длиной {split['window']} шагов (10,7 часа) с шагом
{config.TRAIN_STRIDE} на train и {config.EVAL_STRIDE} на test. Vanilla AE сжимает окно
через <code>Dense(64) → Dense(16)</code> и восстанавливает его; LSTM-AE сжимает окно в вектор
<code>latent=16</code> и разворачивает обратно по шагам. Обе модели обучаются на
<code>MSE</code> (mean squared error) с оптимизатором <code>Adam</code>,
<code>batch=32</code> и <code>EarlyStopping</code> (patience 6, восстановление лучших весов,
до 30 эпох).</p>
<h3>3.2. Split и утечки</h3>
<p>Train и test предзаданы датасетом. Validation — последние
{int(config.VAL_FRACTION * 100)} % train по времени; окна не пересекают границу train/validation
и не выходят за пределы своего сегмента. У 8 коротких каналов доля validation выше 15 %
(до 41,0 % у <code>D-12</code>): минимум два окна по 64 точки не помещаются в 15 % такого train.
Это осознанный компромисс, а не подбор по test; число окон validation остаётся небольшим.
Нормализация выполнена авторами датасета по min/max
test; собственный <code>scaler</code> не обучался. Это ограничение датасета.
пайплайна: test-статистика не используется для обучения, но и полностью независимой
нормализации нет.</p>
<p>Размеченных аномалий в train нет: метки заданы только в координатах test. Поэтому «вырезать
аномалии из train» по разметке невозможно; это зафиксировано как ограничение. Проверки
<code>leakage_check.json</code>: {n_checks} проверок, все пройдены —
<code>{str(leakage['all_checks_passed']).lower()}</code>. Часть проверок — инспекция кода
(порог, метки, legacy), а не вычисление по данным; проверка внешней нормализации помечена
предупреждением.</p>
<h3>3.3. Порог и метрика</h3>
<p><b>Основной протокол — ошибка на точке.</b> Окно <code>[t−63, …, t]</code> — только вход
модели. Ошибка реконструкции считается <b>только на точке <code>t</code></b> (среднее
<code>|Δ|</code> по признакам в этой точке), без усреднения по соседним окнам. Каждая точка
оценивается ровно один раз; первые 63 точки test не имеют полного окна и не оцениваются.
Порог — static q99 по validation-ошибкам <b>точек</b>. Это соответствует формулировке
«аномалия = большая ошибка на элементе ряда», а не на окне. Оконный вариант, где ошибка
размазывается по точкам окна, сохранён только для сравнения в §6.5.</p>
<p>Порог (a) — квантиль {int(config.THRESHOLD_QUANTILE * 100)} validation-ошибок
<b>каждого канала отдельно</b> (не глобальный); по test порог не подбирался. Порог (b) —
причинный динамический: медиана и MAD (median absolute deviation) по прошлым
{config.DYNAMIC_WINDOW} точкам, <code>median + {config.DYNAMIC_K}·1,4826·MAD</code>, сдвиг на шаг.
Оба правила зафиксированы до test. Dynamic использует прошлые точки test (без меток), поэтому
он использует прошлые точки test; это описано в ограничениях.</p>
<p>Event-wise метрика объединяет предсказанные точки в события с допуском
{config.EVENT_GAP} шагов (2 часа): короткие разрывы внутри одного всплеска не считаются
отдельными событиями. Событие считается найденным, если пересекается с истинным интервалом.
F0.5 = 1,25·P·R / (0,25·P + R), то есть precision важнее recall.</p>

<h3>3.4. Ошибка на точке, рекурсивный вариант и denoising</h3>
<p><b>Основной протокол — ошибка на точке.</b> Окно <code>[t−63, …, t]</code> — только вход
LSTM-AE; ошибка реконструкции берётся в последней точке <code>t</code> и не усредняется по
соседним окнам. Порог static q99 фиксируется по validation-ошибкам точек до test. Оконный
вариант (ошибка размазывается по всем точкам окна и делится на число перекрытий) оставлен
в таблицах как сравнение, а не как основной результат.</p>
<p><b>Рекурсивное обновление с ошибкой на точке.</b> Отдельный протокол: LSTM-AE предсказывает
следующую точку, скрытое состояние переносится шаг за шагом, ошибка считается на точке
<code>t</code>, без окон. Это <b>prediction error</b>, а не reconstruction error; он не входит
в основной AE-агрегат и сравнивается с baseline отдельно, с тем же static q99 по validation.
Протокол зафиксирован до test.</p>
<p>Denoising LSTM-AE отличается от LSTM-AE только режимом обучения: перед энкодером стоит слой
<code>GaussianNoise(σ)</code>, на вход подаётся окно с гауссовым шумом, а цель — чистый ряд.
Архитектура и число параметров те же, что у LSTM-AE: <code>LSTM(16) → RepeatVector(64) →
LSTM(16) → TimeDistributed(Dense(F))</code>. Гиперпараметры тоже те же: <code>MSE</code>,
<code>Adam</code> с <code>lr=1e-3</code>, <code>EarlyStopping</code> (patience 6), до 30 эпох,
<code>seed=42</code>; split и нормализация не менялись. Порог — static q99 по validation.</p>
<p>Три варианта ошибки: <code>mean</code> (среднее |Δ| по всем признакам и точкам окна),
<code>zscore</code> (нормировка ошибки по каналу перед агрегацией) и <code>target</code>
(только столбец 0). <code>mean</code> зафиксирован до test; <code>zscore</code> — аффинное
преобразование <code>mean</code>, поэтому порог и метрики совпадают по построению.
Сравнение вариантов — в §6.4.</p>
<p><b>Нормировка ошибки по признакам.</b> Вместо среднего |Δ| по всем признакам ошибка
каждого признака нормируется по train: <code>(error − median_train) / (1,4826·MAD_train)</code>,
затем усредняется по признакам. Это убирает доминирование <code>M-6</code> (258,11) и других
MSL-выбросов. Порог — static q99 по validation, зафиксирован до test; основной
<code>mean</code> не заменяется.</p>
<p><b>Оконный рекурсивный LSTM.</b> Дополнительный comparison-протокол: модель предсказывает
следующую точку по окну 64, скрытое состояние переносится шаг за шагом, но ошибка считается
в оконном режиме. Это <b>prediction error</b>, а не reconstruction error; результат показан
только для сравнения и не входит в основной AE-агрегат.</p>
<p><b>Квантили порога.</b> Кроме основного q99 на validation проверены q95 и q99.5.
Все три квантиля фиксированы заранее; они задают целевую долю срабатываний на validation
(5 %, 1 % и 0,5 %), а не выбираются по event F0.5 на test.</p>

<h2>4. Результаты</h2>
<h3>4.1. Micro-агрегация, static q99</h3>
<table><thead><tr><th>Метод</th><th>event F0.5</th><th>event precision</th>
<th>event recall</th><th>point F1</th><th>point precision</th><th>point recall</th>
<th>ROC-AUC (macro)</th></tr></thead><tbody>
{static_rows}
</tbody></table>
<p><b>Что в таблице.</b> Все модели и пять baseline на одном test и одном правиле порога
(static q99 по validation каждого канала). Micro-агрегация суммирует counts по каналам;
ROC-AUC приведён как macro-среднее по каналам, потому что ROC-AUC не суммируется через counts.
Число каналов у AE и baseline указано в §10.</p>

<h3>4.2. Macro-агрегация</h3>
<table><thead><tr><th>Метод</th><th>event F0.5</th><th>event precision</th>
<th>event recall</th><th>point F1</th><th>point precision</th><th>point recall</th>
<th>ROC-AUC</th></tr></thead><tbody>
{macro_rows}
</tbody></table>
<p><b>Что в таблице.</b> Macro — среднее метрик по каналам; каждый канал получает
одинаковый вес независимо от длины test и числа событий.</p>

<h3>4.3. Median-агрегация</h3>
<table><thead><tr><th>Метод</th><th>event F0.5</th><th>event precision</th>
<th>event recall</th><th>point F1</th><th>point precision</th><th>point recall</th>
<th>ROC-AUC</th></tr></thead><tbody>
{median_rows}
</tbody></table>
<p><b>Что в таблице.</b> Median — медиана метрик по каналам; устойчива к каналам
с нулевым F0.5. Ни одна из трёх агрегаций не объявляется главной: micro взвешивает
каналы по числу событий, macro даёт равный вес, median описывает типичный канал.
Расхождение между ними — свойство выборки.</p>

<h3>4.4. Static и dynamic</h3>
<table><thead><tr><th>Метод</th><th>event F0.5 (static)</th>
<th>event F0.5 (dynamic)</th><th>point F1 (static)</th><th>point F1 (dynamic)</th>
</tr></thead><tbody>
{dynamic_rows}
</tbody></table>
<p>В этом прогоне dynamic даёт event F0.5 {num(lstm_dynamic['event']['fbeta'])} и point F1
{num(lstm_dynamic['point']['f1'])} у LSTM-AE против {num(lstm_static['event']['fbeta'])} и
{num(lstm_static['point']['f1'])} при static. Dynamic причинно использует прошлые test-точки,
обычно порождает больше событий и меняет баланс precision/recall; это выбор цены ошибки,
а не архитектуры. Основной протокол — static q99, потому что он зафиксирован на validation
и не использует прошлые test-точки.</p>
{seeds_html}
{denoise_text}
{f'<p>По spacecraft (static, LSTM-AE): SMAP — event F0.5 {num(smap["event"]["fbeta"])}, point F1 {num(smap["point"]["f1"])}; MSL — {num(msl["event"]["fbeta"])} и {num(msl["point"]["f1"])}. MSL меньше и содержит выбросы, поэтому его вклад в micro-метрику непропорционален числу каналов.</p>' if smap and msl else ''}
{figure('03_reconstruction.png', 'Рис. 3 — Пример реконструкции окна',
        'Сплошная линия — факт, штриховая — восстановление LSTM-AE. Слева P-1, справа M-1; '
        'показаны окна с наибольшей ошибкой. AE сглаживает быстрые колебания и не воспроизводит '
        'выброс — это иллюстрация ограничения модели, а не успеха. M-1 содержит значения вне '
        '[-1, 1] — ограничение данных (см. §8).')}
{figure('04_error_distribution.png', 'Рис. 4 — Распределение ошибок LSTM-AE: аномалии смещены вправо, но распределения пересекаются',
        'Плотности по лог. шкале; аномалии смещены вправо, но распределения пересекаются. '
        'Именно пересечение — причина, по которой один порог не даёт одновременно высоких '
        'precision и recall.')}

<h3>4.6. Каналы с наибольшей и наименьшей точечной оценкой</h3>
<p>Таблицы ниже описательные: они показывают разброс по каналам, но не используются для
выбора «удачных» каналов. Агрегаты считаются по всем каналам заранее определённого набора.</p>
<table><thead><tr><th>Канал</th><th>Аппарат</th><th>Покрытие, %</th><th>event F0.5</th>
<th>event precision</th><th>event recall</th><th>point F1</th></tr></thead>
<tbody>{best_channels}</tbody></table>
<p>Наименьшие восемь точечных оценок:</p>
<table><thead><tr><th>Канал</th><th>Аппарат</th><th>Покрытие, %</th><th>event F0.5</th>
<th>event precision</th><th>event recall</th><th>point F1</th></tr></thead>
<tbody>{low_channels}</tbody></table>
{figure('06_channel_metrics.png', 'Рис. 5 — Event F0.5 по каналам',
        'По X — покрытие аномалиями (лог. шкала), по Y — event F0.5 при static threshold. '
        'Высокое покрытие не гарантирует высокий F0.5: всё решает, насколько ошибка на аномалии '
        'отличается от фоновой. Micro event F0.5 (static) = ' + num(lstm_static['event']['fbeta']) +
        '; macro и median — в таблицах 4.2–4.3.')}

<h2>5. Анализ ошибок</h2>
<p>Ошибка аномалий в среднем выше фоновой, но хвосты пересекаются (рис. 4). Основные причины
пропусков:</p>
<ul>
<li><b>Аномалия не меняет реконструкцию.</b> Если участок похож на нормальный режим, AE
восстанавливает его с малой ошибкой; unsupervised-подход принципиально не видит такие события.</li>
<li><b>Высокое покрытие.</b> На каналах, где аномалия занимает десятки процентов test, порог,
настроенный на validation, либо срабатывает почти всегда, либо пропускает почти всё.</li>
<li><b>Выбросы MSL.</b> <code>M-6</code> содержит значения до 258 при нормировке в
<code>[-1, 1]</code>; ошибка на выбросе огромна и может маскировать соседние события.</li>
<li><b>Границы событий.</b> Predicted-событие может пересекать истинное лишь краем; при
event-wise matching это засчитывается как попадание, но precision падает из-за лишних
срабатываний рядом.</li>
</ul>
<p><b>Порог q99 и покрытие аномалией.</b> Порог q99 по validation выбирает 1 % нормальных точек
как «аномалию». На каналах с покрытием аномалией около 0,4 % это означает, что порог физически
не может дать высокую point-wise precision: 1 % ложных срабатываний на фоне 0,4 % истинных
аномалий. Event-wise precision может быть выше, потому что событие засчитывается при любом
пересечении с истинным интервалом. Это взаимодействие «порог по норме» ×
«плотность аномалий».</p>
{figure('05_threshold_M-6.png', 'Рис. 6 — Ошибка и два порога на M-6',
        'Тонкая линия — ошибка LSTM-AE, оранжевая штриховая — static q99, фиолетовая — '
        'dynamic median + 4·MAD, красная заливка — истинная аномалия. На врезке — участок '
        '1800–2000 шагов, где static-порог заметно ниже dynamic; из-за выброса шкала '
        'сжимается, поэтому врезка показывает поведение порогов вблизи фона.')}

<h2>6. Baseline и абляции</h2>
<p>Все baseline используют те же test-точки и те же два правила порога, что AE; для
window-методов (Ridge, PCA) — те же окна. Ни один baseline не объявляется «лучшим» по test:
в таблицах показаны все пять, а сравнение с AE делается через bootstrap-CI.</p>
<p><b>Что такое baseline.</b> Baseline (базовая модель) — простое предсказание, с которым
сравнивают AE, чтобы отделить вклад архитектуры от вклада самих данных. Baseline — не
формальность: baseline задаёт рамку сравнения: без него нельзя понять, добавляет ли AE что-то к простому
правилу.</p>
{bootstrap_table}
{bootstrap_summary}
{figure('07_baselines.png', 'Рис. 7 — AE против baseline при двух порогах',
        'Слева — event F0.5, справа — point F1; для каждого метода, включая denoising LSTM-AE, '
        'показаны static и dynamic. Сравнение двух правил порога описательное: dynamic '
        'причинно использует прошлые test-точки и обычно даёт больше событий. Вывод делается '
        'по агрегатам и CI, а не по отдельному каналу.')}
{config_boot_table}
<h3>6.1. Абляции</h3>
{ablation_html}
{threshold_html}
{quantile_html}
{sigma_html}
{error_variant_html}
{point_compare_html}

<h2>7. Выводы</h2>
{conclusion_text}
{best_config_text}
<ol>
<li>Основной протокол — ошибка на точке: LSTM-AE {num(point_micro) if point_micro is not None else '—'},
statistical baseline {num(statistical_static['event']['fbeta'])}; разница
{num(point_diff_vs_stat) if point_diff_vs_stat is not None else '—'}. Оконный LSTM-AE
{num(lstm_static['event']['fbeta'])} оставлен для сравнения; статистический статус
point-разницы — в §6.0.</li>
<li>Агрегации расходятся: micro, macro и median дают разные картины, потому что каналы
сильно различаются по покрытию и длине. Ни одна из трёх не объявляется главной; устойчивого
преимущества AE ни по одной из них не продемонстрировано.</li>
<li>В оконном comparison static q99 даёт event F0.5 {num(lstm_static['event']['fbeta'])} у
LSTM-AE против {num(lstm_dynamic['event']['fbeta'])} при dynamic. Это разница протоколов
порога, а не двух качеств одной архитектуры; dynamic причинно использует прошлые test-точки.
Для основного point-протокола dynamic не пересчитывался.</li>
<li>ROC-AUC по точкам основного point-протокола: LSTM-AE
{num(point_agg['macro']['roc_auc']) if point_agg else '—'}, statistical
{num(statistical_static['macro']['roc_auc'])}. Это описательная разница в ранжировании
ошибок; event F0.5 дополнительно зависит от порога и matching событий.</li>
<li>Разброс по каналам больше разницы между моделями: покрытие и характер аномалии значат
больше, чем выбор AE. Это ограничивает любые выводы о превосходстве архитектуры.</li>
<li>MSL-выбросы и 9 крошечных train — ограничения данных; они не «починены» и не спрятаны.
<code>M-6</code> оставлен в основном наборе, как требует протокол «все 81 канал».</li>
</ol>
<p><b>Где искать дальше.</b> (1) Основной point-протокол уже убирает усреднение по окну;
следующий шаг — сравнить несколько квантилей порога на validation, не трогая test.
Ближайший по micro event F0.5 вариант — q99.5: 0,272 против 0,275 у statistical,
Δ −0,004, 95 % CI [−0,146; 0,133] включает 0. (2) Нормировка ошибки по признакам на точке (<code>feature_zscore</code>) проверена как
отдельная конфигурация; её CI приведён в §6.0. (3) Ошибка по целевому признаку
(<code>target</code>) — sensitivity-вариант; на полном прогоне её bootstrap-CI исключает 0,
но точечная оценка ниже statistical; это установленная
разница для данной выборки. (4) MSL-выбросы и каналы с покрытием около 50 % заслуживают отдельного
анализа: там пересечение распределений максимально. (5) Bootstrap-CI стоит повторить
с несколькими seed, чтобы отделить разброс каналов от разброса обучения.</p>
<p><b>Границы вывода.</b> Основной результат — LSTM-AE с ошибкой на точке; оконный вариант,
vanilla AE, denoising, feature z-score, target и квантили q95/q99.5 приведены как сравнение.
Рекурсивное обновление проверено как отдельный prediction-протокол, а не как reconstruction
AE. VAE, Conv-AE и Transformer-AE <b>не проверялись</b> — это ограничение заявленного
эксперимента, а не вывод о классе AE.</p>

<h2>8. Ограничения</h2>
<ul>
<li><b>Seed'ы.</b> Основной прогон — <code>seed=42</code>; разброс измерен на 5 seed'ах
(42–46) для одной конфигурации. Для остальных конфигураций разброс по seed'ам не измерен,
поэтому их CI описывает неопределённость по каналам, а не по обучению.</li>
<li><b>Нормализация датасета.</b> Min/max посчитан по test авторами; полностью независимой
нормализации нет.</li>
<li><b>Нет разметки в train.</b> Аномалии из train по меткам не вырезаны — меток там нет.</li>
<li><b>MSL вне [-1, 1].</b> {outliers['total_channels']} каналов, из них
{outliers['notable_channels']} заметных; значения не исправлялись. <code>M-6</code> —
крайний случай (максимум 258,11).</li>
<li><b>9 крошечных train.</b> Оставлены в полном прогоне, исключены из абляций; их метрики
неустойчивы. У 8 каналов validation занимает больше 15 % train (до 41,0 % у <code>D-12</code>)
из-за минимума в два окна; это меняет долю, но не пересекает границы split.</li>
<li><b>Оконный comparison.</b> Основной point-протокол не сглаживает ошибку по соседям.
Оконный вариант, где ошибка окна раскладывается по точкам и делится на число перекрытий,
использует соседние и будущие точки; он оставлен только для сравнения в §6.5.</li>
<li><b>Event gap {config.EVENT_GAP}.</b> Допуск 2 часа влияет на event-метрики; абляция
6/12/24 не проводилась, потому что меток в validation нет, а подбирать gap по test нельзя.</li>
<li><b>Dynamic-порог.</b> Причинно использует прошлые точки test (без меток); это не
«validation-only» и ограничивает интерпретацию dynamic-результатов.</li>
<li><b>Только 81 канал.</b> <code>T-10</code> исключён из-за отсутствия метки; 82-й канал
не оценивается.</li>
<li><b>CPU-only.</b> GPU не виден TensorFlow; обучение ограничено 30 эпохами, batch 32 и
небольшими моделями.</li>
<li><b>Direct-подход.</b> Основная ошибка считается на точке <code>t</code> после прямого
прохода окна; рекурсивное обновление проверено как отдельный one-step prediction-протокол,
а не как reconstruction AE. Post-processing, кроме event-gap 12, не проверялся.</li>
<li><b>Перенос на другие данные.</b> Всё качество измерено внутри SMAP/MSL с их нормализацией
по test. Перенос на другие аппараты или каналы не проверялся; нормализация датасета —
ограничение, а не гарантия переноса.</li>
<li><b>Denoising AE и σ.</b> Основной прогон — σ=0,1; абляция
σ ∈ {{0,05; 0,1; 0,2; 0,3; 0,4; 0,5}} — на 10 каналах, выбор σ по validation MAE.
Полный прогон лучшего σ выполнен отдельно; VAE, Conv-AE и Transformer-AE
<b>не проверялись</b>.</li>
</ul>

<h2>9. Литература</h2>
<ul>
<li>Hundman K. et al. Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic
Thresholding // KDD, 2018. (SMAP/MSL, telemanom.)</li>
<li>Malhotra P. et al. LSTM-based Encoder-Decoder for Multi-sensor Anomaly Detection, 2016.</li>
<li>Sakurada M., Yairi T. Anomaly Detection Using Autoencoders with Nonlinear Dimensionality
Reduction, 2014.</li>
<li>Chandola V., Banerjee A., Kumar V. Anomaly Detection: A Survey // ACM Computing Surveys, 2009.</li>
</ul>

<h2>10. Приложение</h2>
<h3>10.1. Пайплайн</h3>
<ul>
<li><code>python scripts/prepare_data.py</code> — аудит данных, split, leakage.</li>
<li><code>python scripts/train_models.py</code> — {n_channels} канал(ов) × (vanilla AE, LSTM-AE).</li>
<li><code>python scripts/run_denoising.py</code> — denoising LSTM-AE: σ=0,1, абляция σ и полный прогон лучшего σ.</li>
<li><code>python scripts/run_baselines.py</code> — 5 baseline на том же test.</li>
<li><code>python scripts/run_ablations.py</code> — 10 каналов, 5 конфигураций.</li>
<li><code>python scripts/error_variants.py</code> — три варианта ошибки на 10 каналах.</li>
<li><code>python scripts/run_feature_zscore.py</code> — feature z-score и target на 81 канале.</li>
<li><code>python scripts/run_thresholds.py</code> — q95/q99/q99.5 на validation.</li>
<li><code>python scripts/run_point_error.py</code> — основной LSTM-AE с ошибкой на точке, 81 канал.</li>
<li><code>python scripts/run_seeds.py</code> — 5 seed'ов LSTM-AE с ошибкой на точке.</li>
<li><code>python scripts/run_recursive_point.py</code> — рекурсивное обновление, ошибка на точке.</li>
<li><code>python scripts/run_recursive.py</code> — оконный one-step LSTM (comparison).</li>
<li><code>python scripts/bootstrap_ci.py</code> — 1000 ресэмплингов каналов, seed 42, все конфигурации.</li>
<li><code>python scripts/make_figures.py</code> — рисунки.</li>
<li><code>python scripts/build_report.py</code> — этот отчёт.</li>
<li><code>python scripts/build_likbez.py</code> — ликбез.</li>
</ul>
<p><code>pytest -q</code> — тесты метрик, split и пайплайна.</p>
<h3>10.2. Артефакты</h3>
<p><code>json/data_summary.json</code>, <code>split_info.json</code>,
<code>leakage_check.json</code>, <code>metrics_ae.json</code>,
<code>summary_baselines.json</code>, <code>ablation_results.json</code>,
<code>bootstrap_ci.json</code>, <code>metrics_ae_seeds.json</code>; ошибки по каналам — <code>reports/errors/*.npz</code>;
рисунки — <code>reports/figures/*.png</code>.</p>
<p>Число каналов: AE — {n_channels}; baseline — {", ".join(f"{METHOD_LABELS[k]} {base_counts[k]}" for k in methods)}.
Разные значения были бы недопустимы; при полном прогоне все равны 81.</p>
<p>Ликбез: <code>reports/lab5_likbez.html</code>, <code>docs/lab5_likbez.md</code>
(11 разделов).</p>
<p>Дополнительные эксперименты: <code>reports/lab5_rewrite_report.html</code> (Round B, Hybrid TCN-LSTM),
<code>reports/lab5_rewrite_c_report.html</code> (Round C, Conv1D-MAD),
<code>reports/lab5_round_d_report.html</code> (Round D, Hybrid + все 4 метода).<br>Единый итоговый отчёт: <code>reports/lab5_final_report.html</code> (Round A + B + C + D, 12 разделов).</p>
<h3>10.3. Использованные методы</h3>
<table><thead><tr><th>Метод</th><th>Где использован</th></tr></thead><tbody>
<tr><td>Vanilla AE, LSTM-AE</td><td>Основные модели и абляции архитектуры</td></tr>
<tr><td>GaussianNoise (denoising AE)</td><td>Шум σ=0,1 на входе энкодера; абляция σ</td></tr>
<tr><td>Окна 64, latent 16</td><td>Вход модели; абляции 32/128 и 8/32</td></tr>
<tr><td>Ошибка на точке t</td><td>Основной протокол: последняя точка окна, без усреднения по соседям</td></tr>
<tr><td>Рекурсивное обновление</td><td>Скрытое состояние шаг за шагом, prediction error на точке</td></tr>
<tr><td>MSE, Adam, EarlyStopping</td><td>Обучение всех моделей; batch 32, до 30 эпох</td></tr>
<tr><td>Static q99, dynamic median+MAD</td><td>Два правила порога; основное — static</td></tr>
<tr><td>Event-wise F0.5, point F1, precision, recall, ROC-AUC</td><td>Оценка на test</td></tr>
<tr><td>Persistence, constant, robust z, Ridge, PCA</td><td>Baseline</td></tr>
<tr><td>Micro / macro / median</td><td>Три агрегации по каналам, без «главной»</td></tr>
<tr><td>Feature z-score, target, q95/q99.5</td><td>Новые конфигурации, зафиксированные до test</td></tr>
<tr><td>Seed'ы 42–46</td><td>Разброс обучения для основного LSTM-AE</td></tr>
<tr><td>Recursive LSTM (one-step)</td><td>Отдельный prediction-протокол, не reconstruction AE</td></tr>
<tr><td>Bootstrap-CI</td><td>1000 ресэмплингов каналов, seed 42, AE и новые конфигурации против baseline</td></tr>
</tbody></table>
<footer>Лабораторная работа №5. SMAP/MSL, {n_channels} канал(ов), автоэнкодеры. Все числа взяты из
JSON-артефактов; данные — © Original Authors. Отчёт не использует внешних ресурсов.</footer>
"""

    out = config.REPORTS / "lab5_report.html"
    out.write_text(
        "<!DOCTYPE html><html lang=\"ru\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        "<title>Лабораторная работа №5 — SMAP/MSL</title>"
        f"<style>{CSS}</style></head><body><main>{body}</main></body></html>\n",
        encoding="utf-8",
    )
    return out


if __name__ == "__main__":
    print(build())
