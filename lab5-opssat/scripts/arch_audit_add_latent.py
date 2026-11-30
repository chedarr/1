from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
J = ROOT / "json" / "arch_audit"
A = ROOT / "reports" / "arch_audit" / "architectures"
inv = json.loads((J / "architectures_inventory.json").read_text(encoding="utf-8"))

LATENT = {
    "A1_lstm": "16",
    "A2_conv1d": "16",
    "A3_tcn": "16",
    "A4_hybrid": "16",
    "hybrid_tcn_lstm": "16",
    "F-D": "16",
    "G1_comparable": "16",
    "G1_full": "16",
    "G1_gated_fusion": "16",
    "multi_scale": "16",
    "C-1": "16",
    "C-2": "16 (Gaussian mu/logvar)",
    "conv1d_mad": "4",
    "hybrid_mad": "not_recorded",
    "hybrid_mad_per_timestep": "not_recorded",
    "vanilla_ae": "16",
    "recursive_lstm": "16",
    "A4_t64_mean": "16",
    "A4_final": "16",
    "ESA_A4_per_channel": "16",
    "ESA_A4_shared": "16",
}

for a in inv["architectures"]:
    pf = a.setdefault("parameters_full", {})
    pf["latent"] = LATENT.get(a["name"], "not_recorded")
    # keep a stable order: put latent near architecture/window
    ordered = {}
    for k in ["architecture", "window", "latent", "optimizer", "learning_rate", "batch_size"]:
        if k in pf:
            ordered[k] = pf[k]
    for k, v in pf.items():
        if k not in ordered:
            ordered[k] = v
    a["parameters_full"] = ordered

(J / "architectures_inventory.json").write_text(json.dumps(inv, ensure_ascii=False, indent=2), encoding="utf-8")

for a in inv["architectures"]:
    md = A / f"{a['name']}.md"
    if not md.exists():
        continue
    text = md.read_text(encoding="utf-8")
    if "Скрытое пространство" not in text:
        text = text.rstrip() + f"\n\n**Скрытое пространство:** `{a['parameters_full'].get('latent', 'not_recorded')}`\n"
        md.write_text(text, encoding="utf-8")

print("updated", J / "architectures_inventory.json")
