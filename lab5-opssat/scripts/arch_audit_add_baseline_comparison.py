from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
J = ROOT / "json" / "arch_audit"
A = ROOT / "reports" / "arch_audit" / "architectures"
inv = json.loads((J / "architectures_inventory.json").read_text(encoding="utf-8"))

OLD = {
    "robust_z": (0.27505723734418724, 0.3903954316834432),
    "persistence": (0.25095854474169743, 0.053476082254045626),
    "constant": (0.19253885120631922, 0.17768872434345695),
    "linear": (0.14840222337147602, 0.3428698670106576),
    "pca": (0.18383251087115846, 0.23391244179305443),
}
A4V2 = {
    "robust_z": (0.20771277802137988, 0.18948667643022285),
    "pca": (0.266712088569312, 0.20050066423865598),
    "persistence": (0.18742266765652063, 0.12633193896753006),
}
CLASS = {
    "pca": (0.21653543307086612, 0.30269826820853424, (0.1400869669868094, 0.22674787733033747), (-0.045835507909370646, 0.09355145251782856)),
    "robust_z": (0.04457050243111832, 0.38214556827498253, (-0.010941776015800691, 0.05148947913485597), (-0.029866419522282955, 0.247640412638802)),
    "isolation_forest": (0.10046728971962615, 0.18979880600177057, (0.03952055573756686, 0.09883093955359305), (-0.23843766483499784, 0.05879613742416571)),
    "linear_ae": (0.03476482617586912, 0.2432790199523454, (-0.009678131260163765, 0.007068885248541833), (-0.09374617918421041, 0.006466224244600553)),
    "persistence": (0.012898686679174482, 0.11355482380694942, (-0.035733833702137376, -0.00921440741253532), (-0.2857961636247863, -0.04482241534648781)),
}


def rows_for(model_event, model_point, baselines, event_comparable, point_comparable, ci_map=None):
    rows = []
    for name, vals in baselines.items():
        if len(vals) == 2:
            ev, pt = vals
            ci_ev = ci_pt = None
        else:
            ev, pt, ci_ev, ci_pt = vals
        rows.append({
            "baseline": name,
            "event_f0_5": ev,
            "point_f1": pt,
            "delta_event": None if model_event is None else model_event - ev,
            "delta_point": None if model_point is None else model_point - pt,
            "ci_event": list(ci_ev) if ci_ev else None,
            "ci_point": list(ci_pt) if ci_pt else None,
        })
    return {
        "model_metrics": {"event_f0_5": model_event, "point_f1": model_point},
        "event_comparable": event_comparable,
        "point_comparable": point_comparable,
        "rows": rows,
    }


for a in inv["architectures"]:
    name = a["name"]
    ev = a["results"]["event_f0_5"]
    pt = a["results"]["point_f1"]
    if name in {"A4_final", "A4_hybrid"}:
        a["baseline_comparison"] = {
            "status": "computed",
            "blocks": [
                {
                    "title": "A4/MSE (F-final) vs baselines",
                    "protocol": "A4-v2 baseline comparison; Event F0.5 not protocol-comparable, Point F1 comparable",
                    **rows_for(ev, pt, A4V2, False, True),
                    "caveat": "Event F0.5 for robust_z/PCA/persistence uses any-overlap and is not comparable; Point F1 is comparable.",
                },
                {
                    "title": "A4 + Huber (II-1A) vs baselines",
                    "protocol": "CLASS-BASELINE; Event F0.5 blocking (any IoU > 0), Point F1 comparable",
                    **rows_for(0.03640776699029127, 0.28005559770073973, CLASS, False, True),
                    "caveat": "A4+Huber is a loss variant; II-1A verdict mixed_result/not_winner. Event F0.5 absolute values use any IoU > 0.",
                },
            ],
        }
    elif name in {"F-D", "C-1"}:
        a["baseline_comparison"] = {
            "status": "computed",
            "blocks": [{
                "title": f"{a['display']} vs baselines",
                "protocol": "A4-v2 baseline comparison; Event F0.5 not protocol-comparable, Point F1 comparable",
                **rows_for(ev, pt, A4V2, False, True),
                "caveat": "Event F0.5 for robust_z/PCA/persistence uses any-overlap and is not comparable; Point F1 is comparable.",
            }],
        }
    elif name in {"C-2", "hybrid_mad_per_timestep"} or ev is None:
        a["baseline_comparison"] = {
            "status": "not_computed",
            "blocks": [],
            "note": "No representative test result for this architecture; baseline comparison is not computed.",
        }
    elif name.startswith("ESA_"):
        a["baseline_comparison"] = {
            "status": "not_computed",
            "blocks": [],
            "note": "ESA candidate was not trained; baseline comparison is not computed.",
        }
    else:
        a["baseline_comparison"] = {
            "status": "historical_reference",
            "blocks": [{
                "title": f"{a['display']} vs historical baselines",
                "protocol": "old all_configurations protocol; not directly comparable to F-final/II-1A",
                **rows_for(ev, pt, OLD, True, True),
                "caveat": "Historical old protocol (eval_stride=8/window mean/OR). Deltas are descriptive, not a cross-protocol proof.",
            }],
        }

(J / "architectures_inventory.json").write_text(json.dumps(inv, ensure_ascii=False, indent=2), encoding="utf-8")

for a in inv["architectures"]:
    md = A / f"{a['name']}.md"
    if not md.exists():
        continue
    text = md.read_text(encoding="utf-8")
    if "## Сравнение с baseline" in text:
        continue
    bc = a["baseline_comparison"]
    text += "\n\n## Сравнение с baseline\n\n"
    if bc["status"] == "not_computed":
        text += bc.get("note", "Baseline comparison not computed.") + "\n"
    else:
        for block in bc["blocks"]:
            text += f"### {block['title']}\n\n"
            text += f"Protocol: {block['protocol']}\n\n"
            text += "| Baseline | Event F0.5 | Point F1 | Δ Event | Δ Point | Event comparable |\n|---|---:|---:|---:|---:|---|\n"
            for r in block["rows"]:
                de = "—" if r["delta_event"] is None else f"{r['delta_event']:+.6f}"
                dp = "—" if r["delta_point"] is None else f"{r['delta_point']:+.6f}"
                text += f"| {r['baseline']} | {r['event_f0_5']:.6f} | {r['point_f1']:.6f} | {de} | {dp} | {block['event_comparable']} |\n"
            text += f"\n{block['caveat']}\n\n"
    md.write_text(text, encoding="utf-8")

print("updated", J / "architectures_inventory.json")
print("md", len(list(A.glob("*.md"))))
