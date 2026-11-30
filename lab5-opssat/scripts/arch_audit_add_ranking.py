from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
J = ROOT / "json" / "arch_audit"
R = ROOT / "reports" / "arch_audit"
inv = json.loads((J / "architectures_inventory.json").read_text(encoding="utf-8"))

GROUP = {
    "A4_final": "F-final / II-1A",
    "F-D": "F-final / II-1A",
    "A4_hybrid": "F-final / II-1A",
    "A4_t64_mean": "Round F (old)",
    "G1_comparable": "Round F (old)",
    "G1_full": "Round F (old)",
    "G1_gated_fusion": "Round F (old)",
    "multi_scale": "Round F (old)",
    "A1_lstm": "Round A–E",
    "A2_conv1d": "Round A–E",
    "A3_tcn": "Round A–E",
    "hybrid_tcn_lstm": "Round A–E",
    "conv1d_mad": "Round A–E",
    "hybrid_mad": "Round A–E",
    "hybrid_mad_per_timestep": "Round A–E",
    "vanilla_ae": "Round A–E",
    "recursive_lstm": "Round A–E",
    "C-1": "A4-v2",
    "C-2": "A4-v2",
    "ESA_A4_per_channel": "ESA",
    "ESA_A4_shared": "ESA",
}
ORDER = ["F-final / II-1A", "Round F (old)", "A4-v2", "Round A–E", "ESA"]

rows = []
for a in inv["architectures"]:
    rows.append({
        "name": a["name"],
        "display": a["display"],
        "group": GROUP.get(a["name"], "Other"),
        "event": a["results"]["event_f0_5"],
        "point": a["results"]["point_f1"],
        "spec": a["specification_status"],
        "role": a["role"],
        "note": "same A4 graph as A4_final" if a["name"] == "A4_hybrid" else ("alias of G1_comparable" if a["name"] == "multi_scale" else ""),
    })
# Synthetic loss variant for the current leader; not a separate architecture.
rows.append({
    "name": "A4_huber",
    "display": "A4 + Huber (II-1A)",
    "group": "F-final / II-1A",
    "event": 0.03643231953853933,
    "point": 0.2800384438481036,
    "spec": "full",
    "role": "provisional_leader",
    "note": "loss variant of A4, not a separate architecture; II-1A mixed_result",
})

for g in ORDER:
    grp = [r for r in rows if r["group"] == g]
    grp.sort(key=lambda r: (r["event"] is None, -(r["event"] or -1), -(r["point"] or -1)))
    for i, r in enumerate(grp, 1):
        r["rank_in_group"] = i
# Overall order by Event desc, nulls last; explicitly not a valid cross-protocol rank.
rows.sort(key=lambda r: (r["event"] is None, -(r["event"] or -1), -(r["point"] or -1)))
for i, r in enumerate(rows, 1):
    r["overall_order"] = i

payload = {
    "stage": "arch_audit_ranking",
    "note": "Ranking is only valid within a protocol group. The overall order is shown for navigation and is NOT a cross-protocol comparison.",
    "groups": ORDER,
    "rows": rows,
}
(J / "ranking_table.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

# MD section.
md = "\n## Рейтинговая таблица\n\n"
md += "Рейтинг имеет смысл **только внутри группы протокола**. Общий порядок ниже — навигационный и действует только внутри группы протокола.\n\n"
for g in ORDER:
    grp = [r for r in rows if r["group"] == g]
    grp.sort(key=lambda r: r["rank_in_group"])
    md += f"### {g}\n\n| # | Архитектура | Event F0.5 | Point F1 | Spec | Роль | Примечание |\n|---:|---|---:|---:|---|---|---|\n"
    for r in grp:
        ev = "—" if r["event"] is None else f"{r['event']:.6f}"
        pt = "—" if r["point"] is None else f"{r['point']:.6f}"
        md += f"| {r['rank_in_group']} | {r['display']} | {ev} | {pt} | {r['spec']} | {r['role']} | {r['note']} |\n"
    md += "\n"

report = R / "arch_audit_report.md"
text = report.read_text(encoding="utf-8")
if "## Рейтинговая таблица" not in text:
    text = text.rstrip() + "\n" + md
    report.write_text(text, encoding="utf-8")

# HTML section.
def esc(x):
    return html.escape(str(x))

sec = ['<section class="panel"><h2>Рейтинговая таблица</h2>',
       '<p class="note">Рейтинг имеет смысл <b>только внутри группы протокола</b>. Общий порядок — навигационный и действует только внутри группы протокола.</p>']
for g in ORDER:
    grp = [r for r in rows if r["group"] == g]
    grp.sort(key=lambda r: r["rank_in_group"])
    sec.append(f"<h3>{esc(g)}</h3><table><thead><tr><th>#</th><th>Архитектура</th><th>Event F0.5</th><th>Point F1</th><th>Spec</th><th>Роль</th><th>Примечание</th></tr></thead><tbody>")
    for r in grp:
        ev = "—" if r["event"] is None else f"{r['event']:.6f}"
        pt = "—" if r["point"] is None else f"{r['point']:.6f}"
        sec.append(f"<tr><td>{r['rank_in_group']}</td><td>{esc(r['display'])}</td><td>{ev}</td><td>{pt}</td><td>{esc(r['spec'])}</td><td>{esc(r['role'])}</td><td>{esc(r['note'])}</td></tr>")
    sec.append("</tbody></table>")
sec.append("</section>")
sec_html = "\n".join(sec)

html_path = R / "arch_audit_report.html"
doc = html_path.read_text(encoding="utf-8")
if "Рейтинговая таблица" not in doc:
    marker = "</tbody></table>\n</section>"
    idx = doc.find(marker)
    if idx == -1:
        raise SystemExit("inventory table marker not found")
    insert_at = idx + len(marker)
    doc = doc[:insert_at] + "\n\n" + sec_html + doc[insert_at:]
    html_path.write_text(doc, encoding="utf-8")

print("written", J / "ranking_table.json")
print("report", report)
print("html", html_path)
