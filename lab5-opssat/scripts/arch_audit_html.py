from __future__ import annotations

import base64
import html
import json
from datetime import datetime, timezone
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
J = ROOT / "json" / "arch_audit"
R = ROOT / "reports" / "arch_audit"
OUT = R / "arch_audit_report.html"
if OUT.exists():
    raise SystemExit("target exists: STOP")

inv = json.loads((J / "architectures_inventory.json").read_text(encoding="utf-8"))
fail = json.loads((J / "failure_hypotheses.json").read_text(encoding="utf-8"))
openq = json.loads((J / "open_questions.json").read_text(encoding="utf-8"))
ts = datetime.now(timezone.utc).isoformat()


def md(text: str) -> str:
    return markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])


def img64(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


arch_rows = []
cards = []
for a in inv["architectures"]:
    ev = a["results"]["event_f0_5"]
    pt = a["results"]["point_f1"]
    evs = "—" if ev is None else f"{ev:.6f}"
    pts = "—" if pt is None else f"{pt:.6f}"
    arch_rows.append(
        f"<tr><td><a href='#{html.escape(a['name'])}'>{html.escape(a['name'])}</a></td>"
        f"<td>{html.escape(', '.join(a['rounds']))}</td>"
        f"<td>{html.escape(a['specification_status'])}</td>"
        f"<td>{evs}</td><td>{pts}</td><td>{html.escape(a['role'])}</td>"
        f"<td><a href='schemes/{html.escape(a['name'])}.png'>PNG</a></td></tr>"
    )
    png = R / "schemes" / f"{a['name']}.png"
    image = f"<img class='scheme' src='{img64(png)}' alt='{html.escape(a['name'])} scheme'>" if png.exists() else "<p class='warn'>PNG missing</p>"
    md_path = R / "architectures" / f"{a['name']}.md"
    body = ""
    if md_path.exists():
        text = md_path.read_text(encoding="utf-8")
        text = "\n".join(line for line in text.splitlines() if not line.strip().startswith("![scheme]"))
        body = md(text)
    cards.append(f"""
    <section class='card' id='{html.escape(a['name'])}'>
      <h2>{html.escape(a['display'])} <span class='tag'>{html.escape(a['name'])}</span></h2>
      <div class='meta'>Rounds: {html.escape(', '.join(a['rounds']))} · Spec: <b>{html.escape(a['specification_status'])}</b> · Role: <b>{html.escape(a['role'])}</b></div>
      {image}
      {body}
    </section>""")

levels = {"detection": [], "calibration": [], "aggregation": []}
for h in fail["hypotheses"]:
    levels.setdefault(h["level"], []).append(h)
fail_html = []
for level in ["detection", "calibration", "aggregation"]:
    items = levels.get(level, [])
    if not items:
        continue
    fail_html.append(f"<h3>{level.title()}-level</h3><ul>")
    for h in items:
        fail_html.append(
            f"<li><b>{html.escape(h['architecture'])}</b> "
            f"<span class='status {html.escape(h['status'])}'>{html.escape(h['status'])}</span><br>"
            f"{html.escape(h['mechanism'])}<br><small>Evidence: {html.escape('; '.join(h['evidence']))}</small></li>"
        )
    fail_html.append("</ul>")

open_html = "".join(f"<li>{html.escape(q)}</li>" for q in openq["questions"])
cross_md = (R / "cross_architecture_analysis.md").read_text(encoding="utf-8")
report_md = (R / "arch_audit_report.md").read_text(encoding="utf-8")

doc = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ЛР5 — Исчерпывающий архитектурный аудит</title>
<style>
:root {{ --ink:#1b2430; --muted:#5b6776; --line:#d8dee8; --bg:#f6f8fb; --card:#fff; --accent:#1f4e79; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif; color:var(--ink); background:var(--bg); line-height:1.55; }}
header {{ background:linear-gradient(135deg,#16324f,#1f4e79); color:#fff; padding:42px 24px; }}
header .wrap {{ max-width:1180px; margin:0 auto; }}
header h1 {{ margin:0 0 8px; font-size:30px; }}
header p {{ margin:4px 0; color:#dce8f5; }}
main {{ max-width:1180px; margin:0 auto; padding:24px; }}
section.card, section.panel {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:22px; margin:18px 0; box-shadow:0 2px 8px rgba(20,40,70,.04); }}
h2 {{ margin:0 0 10px; font-size:22px; color:var(--accent); }}
h3 {{ color:var(--accent); margin-top:22px; }}
table {{ width:100%; border-collapse:collapse; font-size:14px; }}
th, td {{ border-bottom:1px solid var(--line); padding:8px 6px; text-align:left; vertical-align:top; }}
th {{ background:#eef3f9; color:#243b55; }}
a {{ color:#1f4e79; }}
.tag {{ font-size:12px; background:#eef3f9; color:#456; padding:2px 8px; border-radius:999px; vertical-align:middle; }}
.meta {{ color:var(--muted); font-size:14px; margin-bottom:12px; }}
.scheme {{ display:block; max-width:100%; height:auto; margin:12px 0 18px; border:1px solid var(--line); border-radius:8px; background:#fff; }}
.warn {{ color:#a15c00; }}
.status {{ font-size:12px; padding:1px 7px; border-radius:999px; background:#eef3f9; color:#345; }}
.status.confirmed {{ background:#e3f4e8; color:#1f6b3a; }}
.status.plausible {{ background:#fff4dd; color:#7a5200; }}
.status.speculative {{ background:#f1e8ff; color:#5b2d8e; }}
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
<h2>Executive summary</h2>
<div class="grid">
<div class="metric"><b>21</b>записей архитектур</div>
<div class="metric"><b>21</b>PNG-схем</div>
<div class="metric"><b>21</b>MD-описаний</div>
<div class="metric"><b>0</b>новых экспериментов</div>
</div>
<p>Аудит охватывает 16 архитектур Strategic Audit, A3/TCN, Hybrid TCN-LSTM, alias multi-scale и два ESA-кандидата. Для каждой записи есть схема, параметры, результаты (где сохранены) и гипотеза поражения.</p>
<p class="note">Главный вывод: ни одна архитектура не достигла устойчивого CI + 0. A4 остаётся контролем, но A4 ceiling не доказан. G1 не лучше A4 в clipped-варианте; no-clipping G1 отсутствует. F-D не дал преимущества. C-1/C-2 — validation-reconstruction истории, не detection-победители.</p>
</section>

<section class="panel">
<h2>Inventory table</h2>
<table>
<thead><tr><th>Architecture</th><th>Rounds</th><th>Spec</th><th>Event F0.5</th><th>Point F1</th><th>Role</th><th>Scheme</th></tr></thead>
<tbody>
{''.join(arch_rows)}
</tbody></table>
</section>

{''.join(cards)}

<section class="panel">
<h2>Failure hypotheses by level</h2>
{''.join(fail_html)}
</section>

<section class="panel">
<h2>Cross-architecture analysis</h2>
{md(cross_md)}
</section>

<section class="panel">
<h2>Open questions</h2>
<ul>{open_html}</ul>
</section>

<section class="panel">
<h2>Not claimed</h2>
<ul>
<li>A4 architectural ceiling — <b>НЕ утверждается</b>.</li>
<li>Post-processing cannot improve — <b>НЕ утверждается</b>.</li>
<li>Other AE cannot improve — <b>НЕ утверждается</b>.</li>
</ul>
<p>Аудит описывает архитектуры и формулирует гипотезы, но не выбирает следующую архитектуру и не запускает эксперименты.</p>
</section>

<section class="panel small">
<h2>Source report</h2>
<p>Markdown-версия: <code>reports/arch_audit/arch_audit_report.md</code>. Inventory: <code>json/arch_audit/architectures_inventory.json</code>. Все PNG встроены в этот HTML как base64; внешние ссылки не требуются.</p>
</section>

</main>
</body></html>"""

OUT.write_text(doc, encoding="utf-8")
print("written", OUT)
print("bytes", OUT.stat().st_size)
print("cards", len(cards))
