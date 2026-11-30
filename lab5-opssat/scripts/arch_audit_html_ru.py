from __future__ import annotations

import base64
import html
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
J = ROOT / "json" / "arch_audit"
R = ROOT / "reports" / "arch_audit"
OUT = R / "arch_audit_report.html"
inv = json.loads((J / "architectures_inventory.json").read_text(encoding="utf-8"))
ranking = json.loads((J / "ranking_table.json").read_text(encoding="utf-8"))
ts = datetime.now(timezone.utc).isoformat()

RU_HYP = {
    "A1_lstm": "LSTM-бутылочное горлышко сжимает всё окно в один вектор; резкие транзиенты сглаживаются, а ошибка реконструкции определяется нормальными высокодисперсными участками.",
    "A2_conv1d": "Свёрточный энкодер подстраивается под локальный шум и артефакты каналов; ошибка не выровнена с событиями, поэтому FP доминируют.",
    "A3_tcn": "Дилатированный TCN расширяет receptive field, но global pooling теряет временную локализацию; точечные аномалии размываются.",
    "A4_hybrid": "A4 — сильный reconstruction baseline, но reconstruction-only scoring даёт много FP; Event F0.5 чувствителен к калибровке и event matching. Потолок не доказан.",
    "hybrid_tcn_lstm": "Дополнительная next-point голова не выравнивает reconstruction error с интервалами событий; баланс голов может размывать сигнал.",
    "F-D": "Multi-scale gating добавляет ёмкость, но не event-level discrimination; F-D не превзошёл F-A.",
    "G1_comparable": "BiGRU-латент улучшает временной контекст, но модель всё ещё реконструирует нормальный шум; clipped-результат хуже A4, CI включает 0. No-clipping результата нет.",
    "G1_full": "Большая hidden-размерность добавляет ёмкость, но не устойчивость; Event F0.5 хуже comparable — возможны переобучение или сглаживание.",
    "G1_gated_fusion": "Gated fusion улучшает Point F1, но не Event F0.5; gating сдвигает распределение score, а не улучшает детекцию событий.",
    "multi_scale": "Тот же multi-scale family, что G1; алиас не добавляет независимого свидетельства.",
    "C-1": "C-1 выбран по validation reconstruction MSE; test не pristine, detection не сравнивался. Сигнал предварительный.",
    "C-2": "C-2 не прошёл admission по validation reconstruction: mean ratio 1.064102 > 1.05; detection-результата нет.",
    "conv1d_mad": "MAD-L1 меняет loss, но не event alignment; top5 last-point чувствителен к точечному шуму и FP.",
    "hybrid_mad": "MAD-L1 + top5 стабилизирует point scores, но Event F0.5 остаётся около baseline; prediction head и aggregation не устраняют FP.",
    "hybrid_mad_per_timestep": "Per-timestep scoring меняет агрегацию, но архитектура остаётся reconstruction-only; устойчивого CI+0 нет.",
    "vanilla_ae": "Полносвязный AE игнорирует временной порядок; window-mean размывает точечные аномалии.",
    "recursive_lstm": "Рекурсивное декодирование накапливает ошибку; point scoring доминируется FP.",
    "A4_t64_mean": "Round F использует window-level OR и gap 12; протокол несопоставим с F-final point overlap mean. Высокий event score не доказывает превосходство.",
    "A4_final": "A4 — текущий контроль; reconstruction-only scoring даёт FP-доминирование и слабый Event F0.5. Потолок не установлен.",
    "ESA_A4_per_channel": "Не обучен: ESA-2 остановлен на 122 GPU-часах; результата нет.",
    "ESA_A4_shared": "Не обучен: ESA-2C остановлен на 122 GPU-часах; ESA-2C-CPU остановлен. Результата нет.",
}

RU_LIM = {
    "A4_t64_mean": ["Протокол Round F несопоставим с F-final; нельзя смешивать 0.2531 и 0.0336."],
    "A4_final": ["Test ранее использовался; независимого подтверждения нет.", "H2 заблокирован: нет temporal score data."],
    "G1_comparable": ["Только clipped G1; no-clipping run отсутствует.", "Test comparative_only, seen all."],
    "G1_full": ["Sensitivity-конфигурация, не primary.", "Только clipped G1."],
    "G1_gated_fusion": ["Sensitivity-конфигурация.", "Только clipped G1."],
    "C-1": ["Admission по reconstruction, не detection (INC-06).", "Test не независимый."],
    "C-2": ["Нет test-метрик; кандидат не admitted."],
    "hybrid_mad_per_timestep": ["Спецификация partial: scoring details не извлечены полностью.", "Нет representative метрик в inventory."],
    "ESA_A4_per_channel": ["Нет результата; per-channel A4 deferred."],
    "ESA_A4_shared": ["Нет результата; shared A4 не завершён."],
}


def img64(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def fmt(v):
    return "—" if v is None else f"{v:.6f}"


def signed(v):
    return "—" if v is None else f"{v:+.6f}"


rank_html_parts = [
    '<section class="panel"><h2>Рейтинговая таблица</h2>',
    '<p class="note">Рейтинг имеет смысл <b>только внутри группы протокола</b>. Общий порядок — навигационный и действует только внутри группы протокола.</p>',
]
for group in ranking.get("groups", []):
    grp = [r for r in ranking.get("rows", []) if r.get("group") == group]
    grp.sort(key=lambda r: r.get("rank_in_group", 999))
    rank_html_parts.append(
        f"<h3>{html.escape(group)}</h3>"
        "<table><thead><tr><th>#</th><th>Архитектура</th><th>Event F0.5</th><th>Point F1</th><th>Baseline</th><th>Baseline Event</th><th>Baseline Point</th><th>Δ Event</th><th>Δ Point</th><th>Event comparable</th><th>Примечание</th></tr></thead><tbody>"
    )
    for r in grp:
        rank_html_parts.append(
            f"<tr><td>{r.get('rank_in_group', '')}</td><td>{html.escape(str(r.get('display', '')))}</td>"
            f"<td>{fmt(r.get('event'))}</td><td>{fmt(r.get('point'))}</td>"
            f"<td>{html.escape(str(r.get('baseline_name') or '—'))}</td><td>{fmt(r.get('baseline_event'))}</td><td>{fmt(r.get('baseline_point'))}</td>"
            f"<td>{signed(r.get('delta_event'))}</td><td>{signed(r.get('delta_point'))}</td>"
            f"<td>{html.escape(str(r.get('event_comparable')))}</td><td>{html.escape(str(r.get('note', '')))}</td></tr>"
        )
    rank_html_parts.append("</tbody></table>")
rank_html_parts.append("</section>")
ranking_html = "".join(rank_html_parts)

rows = []
cards = []
for a in inv["architectures"]:
    name = a["name"]
    ev = a["results"]["event_f0_5"]
    pt = a["results"]["point_f1"]
    rows.append(
        f"<tr><td><a href='#{html.escape(name)}'>{html.escape(name)}</a></td>"
        f"<td>{html.escape(', '.join(a['rounds']))}</td>"
        f"<td>{html.escape(a['specification_status'])}</td>"
        f"<td>{fmt(ev)}</td><td>{fmt(pt)}</td><td>{html.escape(a['role'])}</td>"
        f"<td><a href='schemes/{html.escape(name)}.png'>PNG</a></td></tr>"
    )
    png = R / "schemes" / f"{name}.png"
    image = f"<img class='scheme' src='{img64(png)}' alt='Схема {html.escape(name)}'>" if png.exists() else "<p class='warn'>PNG отсутствует</p>"
    lims = RU_LIM.get(name, ["Результат retrospective/comparative; независимого подтверждения нет."])
    lim_html = "".join(f"<li>{html.escape(x)}</li>" for x in lims)
    layers_html = "".join(f"<li>{html.escape(x)}</li>" for x in a.get("layers_text", []))
    params_html = "".join(
        f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>"
        for k, v in a.get("parameters_full", {}).items()
    )
    bc = a.get("baseline_comparison", {})
    if bc.get("status") == "not_computed":
        baseline_html = f"<h3>Сравнение с baseline</h3><p>{html.escape(bc.get('note', 'Baseline comparison not computed.'))}</p>"
    else:
        parts = ["<h3>Сравнение с baseline</h3>"]
        for block in bc.get("blocks", []):
            parts.append(f"<p><b>{html.escape(str(block.get('title', '')))}</b><br><span class='small'>{html.escape(str(block.get('protocol', '')))}</span></p>")
            parts.append("<table><thead><tr><th>Baseline</th><th>Event F0.5</th><th>Point F1</th><th>Δ Event</th><th>Δ Point</th><th>Event comparable</th></tr></thead><tbody>")
            for r in block.get("rows", []):
                parts.append(
                    f"<tr><td>{html.escape(str(r.get('baseline', '')))}</td>"
                    f"<td>{fmt(r.get('event_f0_5'))}</td><td>{fmt(r.get('point_f1'))}</td>"
                    f"<td>{signed(r.get('delta_event'))}</td><td>{signed(r.get('delta_point'))}</td>"
                    f"<td>{html.escape(str(block.get('event_comparable')))}</td></tr>"
                )
            parts.append("</tbody></table>")
            parts.append(f"<p class='small'>{html.escape(str(block.get('caveat', '')))}</p>")
        baseline_html = "".join(parts)
    cards.append(f"""
<section class='card' id='{html.escape(name)}'>
  <h2>{html.escape(a['display'])} <span class='tag'>{html.escape(name)}</span></h2>
  <div class='meta'>Раунды: {html.escape(', '.join(a['rounds']))} · Спецификация: <b>{html.escape(a['specification_status'])}</b> · Роль: <b>{html.escape(a['role'])}</b> · Latent: <b>{html.escape(str(a.get('parameters_full', {}).get('latent', 'not_recorded')))}</b></div>
  {image}
  <h3>Идентификация</h3>
  <ul>
    <li>Конфигурация: <code>{html.escape(a['config_path'])}</code> · SHA-256 <code>{html.escape(a['config_hash'])}</code></li>
    <li>Код: <code>{html.escape(a['code_path'])}</code> · SHA-256 <code>{html.escape(a['code_hash'])}</code></li>
    <li>Seeds: {html.escape(str(a['seeds']))} · Split: {html.escape(a['split'])}</li>
    <li>Preprocessing: {html.escape(a['preprocessing'])}</li>
    <li>Loss: {html.escape(a['loss'])} · Scoring: {html.escape(a['scoring'])}</li>
    <li>Параметры: {html.escape(str(a['params']))}</li>
  </ul>
  <h3>Все параметры</h3>
  <table><thead><tr><th>Параметр</th><th>Значение</th></tr></thead><tbody>{params_html}</tbody></table>
  <h3>Результаты</h3>
  <p>Event F0.5: <b>{fmt(ev)}</b> · Point F1: <b>{fmt(pt)}</b></p>
  <p class='small'>CI / Δ: {html.escape(str(a['results']['ci']))}</p>
  {baseline_html}
  <h3>Гипотеза поражения</h3>
  <p>{html.escape(RU_HYP.get(name, a['failure_hypothesis']))}</p>
  <p class='small'><b>Что могло бы изменить:</b> {html.escape(a.get('what_would_change', 'Гипотеза требует отдельной проверки; отдельный эксперимент не проводился.'))}</p>
  <h3>Ограничения</h3>
  <ul>{lim_html}</ul>
  <h3>Архитектура текстом</h3>
  <ol>{layers_html}</ol>
</section>""")

levels = {"detection": [], "calibration": [], "aggregation": []}
for h in inv["architectures"]:
    name = h["name"]
    level = "detection"
    if name in {"conv1d_mad", "hybrid_mad", "hybrid_mad_per_timestep"}:
        level = "aggregation"
    if name in {"G1_comparable", "G1_full", "G1_gated_fusion", "multi_scale"}:
        level = "calibration"
    levels[level].append((name, RU_HYP.get(name, h["failure_hypothesis"])))

level_titles = {"detection": "Уровень detection", "calibration": "Уровень calibration", "aggregation": "Уровень aggregation"}
fail_html = []
for level in ["detection", "calibration", "aggregation"]:
    fail_html.append(f"<h3>{level_titles[level]}</h3><ul>")
    for name, mech in levels[level]:
        fail_html.append(f"<li><b>{html.escape(name)}</b> — {html.escape(mech)}</li>")
    fail_html.append("</ul>")

open_questions = [
    "Почему для II-1C выбран G1, если существует только clipped-вариант и он не лучше A4?",
    "Изменит ли результат no-clipping G1? Такого прогона нет.",
    "Является ли A4 архитектурным потолком? Открытый вопрос.",
    "Может ли post-processing (event aggregation, калибровка) дать CI+0? Открытый вопрос.",
    "Могут ли attention, Transformer, GNN или VAE улучшить результат? Они не тестировались.",
    "Сопоставимы ли ранние Round A/B/C/D с F-final? Нет: протоколы и scoring различаются.",
    "Объясняет ли per-channel калибровка FP-доминирование? Частично, но изолированно не проверено.",
    "Какова роль короткой истории и degenerate-score каналов? Полностью не quantified.",
    "Поможет ли shared cross-channel модель? ESA-2C/2C-CPU не завершены.",
    "Насколько отказ связан с event matching (IoU, gap), а не с detection? Изолированно не проверено.",
]
open_html = "".join(f"<li>{html.escape(q)}</li>" for q in open_questions)

doc = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ЛР5 — Исчерпывающий архитектурный аудит</title>
<style>
:root {{ --ink:#1b2430; --muted:#5b6776; --line:#d8dee8; --bg:#f6f8fb; --card:#fff; --accent:#1f4e79; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif; color:var(--ink); background:var(--bg); line-height:1.55; }}
header {{ background:linear-gradient(135deg,#16324f,#1f4e79); color:#fff; padding:42px 24px; }}
header .wrap {{ max-width:1180px; margin:0 auto; }}
header h1 {{ margin:0 0 8px; font-size:30px; }}
header p {{ margin:4px 0; color:#dce8f5; }}
main {{ max-width:1180px; margin:0 auto; padding:24px; }}
section.card, section.panel {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:22px; margin:18px 0; box-shadow:0 2px 8px rgba(20,40,70,.04); }}
h2 {{ margin:0 0 10px; font-size:22px; color:var(--accent); }}
h3 {{ color:var(--accent); margin-top:20px; }}
table {{ width:100%; border-collapse:collapse; font-size:14px; }}
th, td {{ border-bottom:1px solid var(--line); padding:8px 6px; text-align:left; vertical-align:top; }}
th {{ background:#eef3f9; color:#243b55; }}
a {{ color:#1f4e79; }}
.tag {{ font-size:12px; background:#eef3f9; color:#456; padding:2px 8px; border-radius:999px; vertical-align:middle; }}
.meta {{ color:var(--muted); font-size:14px; margin-bottom:12px; }}
.scheme {{ display:block; max-width:100%; height:auto; margin:12px 0 18px; border:1px solid var(--line); border-radius:8px; background:#fff; }}
.warn {{ color:#a15c00; }}
.small {{ color:var(--muted); font-size:13px; }}
.note {{ background:#fff8e8; border-left:4px solid #d49a00; padding:12px 14px; border-radius:6px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; }}
.metric {{ background:#f3f7fc; border:1px solid var(--line); border-radius:8px; padding:12px; }}
.metric b {{ display:block; font-size:22px; color:var(--accent); }}
code {{ background:#eef3f9; padding:1px 5px; border-radius:4px; }}
@media (max-width:700px) {{ table {{ font-size:12px; }} header h1 {{ font-size:24px; }} }}
</style>
</head>
<body>
<header><div class="wrap">
<h1>ЛР5 — Исчерпывающий архитектурный аудит</h1>
<p>Round A–G + ESA-кандидаты · read-only · {ts}</p>
<p>21 архитектура/алиас/кандидат · 21 PNG · 21 MD · без обучения и inference</p>
</div></header>
<main>

<section class="panel">
<h2>Краткое резюме</h2>
<div class="grid">
<div class="metric"><b>21</b>запись архитектур</div>
<div class="metric"><b>21</b>PNG-схема</div>
<div class="metric"><b>21</b>MD-описание</div>
<div class="metric"><b>0</b>новых экспериментов</div>
</div>
<p>Аудит охватывает 16 архитектур Strategic Audit, A3/TCN, Hybrid TCN-LSTM, alias multi-scale и два ESA-кандидата. Для каждой записи есть схема, параметры, результаты (где сохранены) и гипотеза поражения.</p>
<p class="note">Главный вывод: ни одна архитектура не достигла устойчивого CI + 0. A4 остаётся контролем, но A4 ceiling не доказан. G1 не лучше A4 в clipped-варианте; no-clipping G1 отсутствует. F-D не дал преимущества. C-1/C-2 — validation-reconstruction истории, не detection-победители.</p>
</section>

<section class="panel">
<h2>Таблица инвентаризации</h2>
<table>
<thead><tr><th>Архитектура</th><th>Раунды</th><th>Спецификация</th><th>Event F0.5</th><th>Point F1</th><th>Роль</th><th>Схема</th></tr></thead>
<tbody>
{''.join(rows)}
</tbody></table>
</section>

{ranking_html}

{''.join(cards)}

<section class="panel">
<h2>Гипотезы поражения по уровням</h2>
{''.join(fail_html)}
</section>

<section class="panel">
<h2>Сводный анализ: почему CI + 0 не достигнут</h2>
<p>Ни одна архитектура не дала одновременно: Event F0.5 выше контроля, CI, исключающий 0, устойчивость по seed, отсутствие деградации Point F1 и отсутствие деградации подсистем.</p>
<h3>Detection</h3>
<p>Reconstruction-only score не отделяет аномалию от нормального режима; FP доминируют. Bottleneck/global pooling (A1–A3, vanilla) сглаживает транзиенты. Multi-scale (G1) и gated fusion (F-D) добавляют capacity, но не event alignment.</p>
<h3>Calibration</h3>
<p>q99 validation — эмпирический квантиль; на коротких и шумных каналах он нестабилен. Per-channel vs global threshold не изолирован. G1 clipped score distribution хуже A4; no-clipping не проверен.</p>
<h3>Aggregation</h3>
<p>Event F0.5 с one-to-one matching, IoU и gap 0 чувствителен к разбиению событий. Top5/last-point и point-overlap mean дают разные FP/FN балансы. Point F1 и Event F0.5 могут улучшаться в разные стороны.</p>
<h3>Что общего</h3>
<p>Reconstruction-only objective, ограничения SMAP/MSL, event matching protocol и ранее открытый test.</p>
</section>

<section class="panel">
<h2>Открытые вопросы</h2>
<ul>{open_html}</ul>
</section>

<section class="panel">
<h2>Что не утверждается</h2>
<ul>
<li>A4 architectural ceiling — <b>НЕ утверждается</b>.</li>
<li>Post-processing cannot improve — <b>НЕ утверждается</b>.</li>
<li>Other AE cannot improve — <b>НЕ утверждается</b>.</li>
</ul>
<p>Аудит описывает архитектуры и формулирует гипотезы, но не выбирает следующую архитектуру и не запускает эксперименты.</p>
</section>

<section class="panel small">
<h2>Источники</h2>
<p>Markdown-версия: <code>reports/arch_audit/arch_audit_report.md</code>. Inventory: <code>json/arch_audit/architectures_inventory.json</code>. Все PNG встроены в HTML как base64; внешние ссылки не требуются.</p>
</section>

</main>
</body></html>"""

OUT.write_text(doc, encoding="utf-8")
print("written", OUT)
print("bytes", OUT.stat().st_size)
print("cards", len(cards))
