from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
J = ROOT / "json" / "arch_audit"
R = ROOT / "reports" / "arch_audit"
inv = json.loads((J / "architectures_inventory.json").read_text(encoding="utf-8"))
rank = json.loads((J / "ranking_table.json").read_text(encoding="utf-8"))
openq = json.loads((J / "open_questions.json").read_text(encoding="utf-8"))
cross = (R / "cross_architecture_analysis.md").read_text(encoding="utf-8")


def fmt(v):
    return "—" if v is None else f"{v:.6f}"


def signed(v):
    return "—" if v is None else f"{v:+.6f}"


lines = []
lines.append("# ЛР5 — Исчерпывающий архитектурный аудит (Round A–G, ESA-кандидаты)")
lines.append("")
lines.append("**Режим:** read-only. Обучение, inference и вычисления на test не выполнялись.")
lines.append("")
lines.append("## 1. Executive summary")
lines.append("")
lines.append(f"Аудит охватывает **{len(inv['architectures'])} записей**: 16 архитектур Strategic Audit, A3/TCN, Hybrid TCN-LSTM, alias multi-scale и два ESA-кандидата. Для каждой записи есть PNG-схема, параметры, результаты (где сохранены), гипотеза поражения и ограничения.")
lines.append("")
lines.append("Главный вывод: **ни одна архитектура не достигла устойчивого CI + 0**. A4 остаётся контролем, но A4 ceiling не доказан. G1 не лучше A4 в clipped-варианте; no-clipping G1 отсутствует. F-D не дал преимущества. C-1/C-2 — validation-reconstruction истории, не detection-победители.")
lines.append("")
lines.append("## 2. Inventory table")
lines.append("")
lines.append("| Architecture | Rounds | Spec | Event F0.5 | Point F1 | Role |")
lines.append("|---|---|---|---:|---:|---|")
for a in inv["architectures"]:
    lines.append(f"| {a['name']} | {', '.join(a['rounds'])} | {a['specification_status']} | {fmt(a['results']['event_f0_5'])} | {fmt(a['results']['point_f1'])} | {a['role']} |")
lines.append("")
lines.append("## 3. Рейтинговая таблица")
lines.append("")
lines.append("Ранжирование — по **Δ Event F0.5 относительно primary baseline (Robust Z)** внутри группы протокола. Общий порядок навигационный; межпротокольное сравнение недопустимо.")
lines.append("")
for g in rank.get("groups", []):
    grp = [r for r in rank.get("rows", []) if r.get("group") == g]
    grp.sort(key=lambda r: r.get("rank_in_group", 999))
    lines.append(f"### {g}")
    lines.append("")
    lines.append("| # | Архитектура | Event F0.5 | Point F1 | Baseline | Baseline Event | Baseline Point | Δ Event | Δ Point | Event comparable | Примечание |")
    lines.append("|---:|---|---:|---:|---|---:|---:|---:|---:|---|---|")
    for r in grp:
        lines.append(
            f"| {r.get('rank_in_group', '')} | {r.get('display', '')} | {fmt(r.get('event'))} | {fmt(r.get('point'))} | "
            f"{r.get('baseline_name') or '—'} | {fmt(r.get('baseline_event'))} | {fmt(r.get('baseline_point'))} | "
            f"{signed(r.get('delta_event'))} | {signed(r.get('delta_point'))} | {r.get('event_comparable')} | {r.get('note', '')} |"
        )
    lines.append("")

lines.append("## 4. Детальные описания архитектур")
lines.append("")
for a in inv["architectures"]:
    lines.append(f"### {a['display']} (`{a['name']}`)")
    lines.append("")
    lines.append(f"![scheme](schemes/{a['name']}.png)")
    lines.append("")
    lines.append("**Идентификация**")
    lines.append("")
    lines.append(f"- Rounds: {', '.join(a['rounds'])}")
    lines.append(f"- Config: `{a['config_path']}` · SHA-256 `{a['config_hash']}`")
    lines.append(f"- Code: `{a['code_path']}` · SHA-256 `{a['code_hash']}`")
    lines.append(f"- Seeds: {a['seeds']} · Split: {a['split']}")
    lines.append(f"- Preprocessing: {a['preprocessing']}")
    lines.append(f"- Loss: {a['loss']} · Scoring: {a['scoring']}")
    lines.append(f"- Parameters: {a['params']}")
    lines.append(f"- Specification: **{a['specification_status']}** · Role: **{a['role']}**")
    lines.append("")
    lines.append("**Все параметры**")
    lines.append("")
    lines.append("| Параметр | Значение |")
    lines.append("|---|---|")
    for k, v in a.get("parameters_full", {}).items():
        lines.append(f"| {k} | {v} |")
    lines.append("")
    lines.append("**Результаты**")
    lines.append("")
    lines.append(f"- Event F0.5: `{fmt(a['results']['event_f0_5'])}`")
    lines.append(f"- Point F1: `{fmt(a['results']['point_f1'])}`")
    lines.append(f"- CI / Δ: `{a['results']['ci']}`")
    lines.append("")
    bc = a.get("baseline_comparison", {})
    lines.append("**Сравнение с baseline**")
    lines.append("")
    if bc.get("status") == "not_computed":
        lines.append(bc.get("note", "Baseline comparison not computed."))
        lines.append("")
    else:
        for block in bc.get("blocks", []):
            lines.append(f"*{block.get('title', '')}*")
            lines.append("")
            lines.append(f"Protocol: {block.get('protocol', '')}")
            lines.append("")
            lines.append("| Baseline | Event F0.5 | Point F1 | Δ Event | Δ Point | Event comparable |")
            lines.append("|---|---:|---:|---:|---:|---|")
            for r in block.get("rows", []):
                lines.append(
                    f"| {r.get('baseline')} | {fmt(r.get('event_f0_5'))} | {fmt(r.get('point_f1'))} | "
                    f"{signed(r.get('delta_event'))} | {signed(r.get('delta_point'))} | {block.get('event_comparable')} |"
                )
            lines.append("")
            lines.append(block.get("caveat", ""))
            lines.append("")
    lines.append("**Гипотеза поражения**")
    lines.append("")
    lines.append(a.get("failure_hypothesis", ""))
    lines.append("")
    lines.append(f"*Что могло бы изменить:* {a.get('what_would_change', 'Гипотеза требует отдельной проверки.')}")
    lines.append("")
    lines.append("**Ограничения**")
    lines.append("")
    for x in a.get("limitations", []):
        lines.append(f"- {x}")
    lines.append("")
    lines.append("**Архитектура текстом**")
    lines.append("")
    for i, x in enumerate(a.get("layers_text", []), 1):
        lines.append(f"{i}. {x}")
    lines.append("")

lines.append("## 5. Гипотезы поражения по уровням")
lines.append("")
for level in ["detection", "calibration", "aggregation"]:
    names = []
    for a in inv["architectures"]:
        n = a["name"]
        lv = "detection"
        if n in {"conv1d_mad", "hybrid_mad", "hybrid_mad_per_timestep"}:
            lv = "aggregation"
        if n in {"G1_comparable", "G1_full", "G1_gated_fusion", "multi_scale"}:
            lv = "calibration"
        if lv == level:
            names.append(n)
    lines.append(f"### {level.title()}-level")
    lines.append("")
    for n in names:
        a = next(x for x in inv["architectures"] if x["name"] == n)
        lines.append(f"- **{n}** — {a.get('failure_hypothesis', '')}")
    lines.append("")

lines.append("## 6. Сводный анализ")
lines.append("")
lines.append(cross.strip())
lines.append("")
lines.append("## 7. Открытые вопросы")
lines.append("")
for q in openq.get("questions", []):
    lines.append(f"- {q}")
lines.append("")
lines.append("## 8. Что не утверждается")
lines.append("")
lines.append("- A4 architectural ceiling — **НЕ утверждается**.")
lines.append("- Post-processing cannot improve — **НЕ утверждается**.")
lines.append("- Other AE cannot improve — **НЕ утверждается**.")
lines.append("")
lines.append("Аудит описывает архитектуры и формулирует гипотезы, но не выбирает следующую архитектуру и не запускает эксперименты.")

out = R / "arch_audit_report.md"
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("written", out)
print("bytes", out.stat().st_size)
