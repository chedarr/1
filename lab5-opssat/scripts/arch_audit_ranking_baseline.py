from __future__ import annotations

import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
J = ROOT / "json" / "arch_audit"
R = ROOT / "reports" / "arch_audit"
inv = json.loads((J / "architectures_inventory.json").read_text(encoding="utf-8"))
rank = json.loads((J / "ranking_table.json").read_text(encoding="utf-8"))
arch_by_name = {a["name"]: a for a in inv["architectures"]}

A4_HUBER = {
    "name": "A4_huber",
    "display": "A4 + Huber (II-1A)",
    "group": "F-final / II-1A",
    "event": 0.03640776699029127,
    "point": 0.28005559770073973,
    "spec": "full",
    "role": "provisional_leader",
    "note": "loss variant of A4; II-1A mixed_result",
    "baseline_name": "robust_z",
    "baseline_event": 0.04457050243111832,
    "baseline_point": 0.38214556827498253,
    "baseline_protocol": "CLASS-BASELINE; Event blocking any IoU > 0",
    "event_comparable": False,
    "point_comparable": True,
    "baseline_note": "Event F0.5 absolute values use any IoU > 0; Point F1 comparable.",
}


def primary_baseline(name, row):
    if name == "A4_huber":
        r = dict(A4_HUBER)
        r["delta_event"] = r["event"] - r["baseline_event"]
        r["delta_point"] = r["point"] - r["baseline_point"]
        return r
    a = arch_by_name.get(name)
    if not a:
        return None
    bc = a.get("baseline_comparison", {})
    for block in bc.get("blocks", []):
        for br in block.get("rows", []):
            if br.get("baseline") == "robust_z":
                return {
                    "baseline_name": "robust_z",
                    "baseline_event": br.get("event_f0_5"),
                    "baseline_point": br.get("point_f1"),
                    "baseline_protocol": block.get("protocol", ""),
                    "event_comparable": block.get("event_comparable"),
                    "point_comparable": block.get("point_comparable"),
                    "baseline_note": block.get("caveat", ""),
                    "delta_event": None if row.get("event") is None or br.get("event_f0_5") is None else row["event"] - br["event_f0_5"],
                    "delta_point": None if row.get("point") is None or br.get("point_f1") is None else row["point"] - br["point_f1"],
                }
    return None


# Rebuild rows with baseline columns.
rows = []
for r in rank.get("rows", []):
    base = primary_baseline(r["name"], r)
    nr = dict(r)
    if base:
        nr.update(base)
    else:
        nr.update({"baseline_name": None, "baseline_event": None, "baseline_point": None, "baseline_protocol": None, "event_comparable": None, "point_comparable": None, "baseline_note": "Baseline comparison not computed.", "delta_event": None, "delta_point": None})
    rows.append(nr)

for group in rank.get("groups", []):
    grp = [r for r in rows if r.get("group") == group]
    grp.sort(key=lambda r: (r.get("delta_event") is None, -(r.get("delta_event") or -1e9), -(r.get("delta_point") or -1e9)))
    for i, r in enumerate(grp, 1):
        r["rank_in_group"] = i
rows.sort(key=lambda r: (r.get("delta_event") is None, -(r.get("delta_event") or -1e9), -(r.get("delta_point") or -1e9)))
for i, r in enumerate(rows, 1):
    r["overall_order"] = i

payload = {
    "stage": "arch_audit_ranking_by_baseline",
    "note": "Ranking is by delta vs the primary baseline (Robust Z) within each protocol group. Overall order is navigational and NOT a cross-protocol comparison.",
    "groups": rank.get("groups", []),
    "rows": rows,
}
(J / "ranking_table.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def fmt(v):
    return "—" if v is None else f"{v:.6f}"


def signed(v):
    return "—" if v is None else f"{v:+.6f}"


def group_rows(g):
    grp = [r for r in rows if r.get("group") == g]
    grp.sort(key=lambda r: r.get("rank_in_group", 999))
    return grp


md_lines = [
    "## Рейтинговая таблица",
    "",
    "Ранжирование — по **Δ Event F0.5 относительно primary baseline (Robust Z)** внутри группы протокола. Общий порядок навигационный; межпротокольное сравнение недопустимо.",
    "",
]
for g in rank.get("groups", []):
    md_lines.append(f"### {g}")
    md_lines.append("")
    md_lines.append("| # | Архитектура | Event F0.5 | Point F1 | Baseline | Baseline Event | Baseline Point | Δ Event | Δ Point | Event comparable | Примечание |")
    md_lines.append("|---:|---|---:|---:|---|---:|---:|---:|---:|---|---|")
    for r in group_rows(g):
        md_lines.append(
            f"| {r.get('rank_in_group', '')} | {r.get('display', '')} | {fmt(r.get('event'))} | {fmt(r.get('point'))} | "
            f"{r.get('baseline_name') or '—'} | {fmt(r.get('baseline_event'))} | {fmt(r.get('baseline_point'))} | "
            f"{signed(r.get('delta_event'))} | {signed(r.get('delta_point'))} | {r.get('event_comparable')} | {r.get('note', '')} |"
        )
    md_lines.append("")
md_section = "\n".join(md_lines)

report = R / "arch_audit_report.md"
text = report.read_text(encoding="utf-8")
start = text.find("## Рейтинговая таблица")
if start != -1:
    nxt = re.search(r"\n## ", text[start + len("## Рейтинговая таблица"):])
    end = start + len("## Рейтинговая таблица") + (nxt.start() if nxt else len(text))
    text = text[:start] + md_section + text[end:]
else:
    text = text.rstrip() + "\n\n" + md_section + "\n"
report.write_text(text, encoding="utf-8")

html_lines = [
    '<section class="panel"><h2>Рейтинговая таблица</h2>',
    '<p class="note">Ранжирование — по <b>Δ Event F0.5 относительно primary baseline (Robust Z)</b> внутри группы протокола. Общий порядок навигационный; межпротокольное сравнение недопустимо.</p>',
]
for g in rank.get("groups", []):
    html_lines.append(f"<h3>{html.escape(g)}</h3>")
    html_lines.append("<table><thead><tr><th>#</th><th>Архитектура</th><th>Event F0.5</th><th>Point F1</th><th>Baseline</th><th>Baseline Event</th><th>Baseline Point</th><th>Δ Event</th><th>Δ Point</th><th>Event comparable</th><th>Примечание</th></tr></thead><tbody>")
    for r in group_rows(g):
        html_lines.append(
            f"<tr><td>{r.get('rank_in_group', '')}</td><td>{html.escape(str(r.get('display', '')))}</td>"
            f"<td>{fmt(r.get('event'))}</td><td>{fmt(r.get('point'))}</td>"
            f"<td>{html.escape(str(r.get('baseline_name') or '—'))}</td><td>{fmt(r.get('baseline_event'))}</td><td>{fmt(r.get('baseline_point'))}</td>"
            f"<td>{signed(r.get('delta_event'))}</td><td>{signed(r.get('delta_point'))}</td>"
            f"<td>{html.escape(str(r.get('event_comparable')))}</td><td>{html.escape(str(r.get('note', '')))}</td></tr>"
        )
    html_lines.append("</tbody></table>")
html_lines.append("</section>")
html_section = "\n".join(html_lines)

html_path = R / "arch_audit_report.html"
doc = html_path.read_text(encoding="utf-8")
start = doc.find('<section class="panel"><h2>Рейтинговая таблица</h2>')
if start == -1:
    raise SystemExit("ranking section not found")
end = doc.find("</section>", start) + len("</section>")
doc = doc[:start] + html_section + doc[end:]
html_path.write_text(doc, encoding="utf-8")

print("written", J / "ranking_table.json")
print("report", report)
print("html", html_path)
