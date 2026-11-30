from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
J = ROOT / "json" / "arch_audit"
A = ROOT / "reports" / "arch_audit" / "architectures"
inv = json.loads((J / "architectures_inventory.json").read_text(encoding="utf-8"))

COMMON = {
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "batch_size": 32,
    "window": 64,
    "threshold": "q99 validation",
    "train_stride": 4,
    "eval_stride": "not_recorded",
    "epochs": "not_recorded",
    "patience": "not_recorded",
    "min_delta": "not_recorded",
    "checkpoint": "not_recorded",
    "clipping": "none",
    "masking": "none",
    "regularization": "not_recorded",
}
OV = {
    "A4_final": {"eval_stride": 1, "epochs": 50, "patience": 8, "min_delta": 1e-6, "checkpoint": "val_mse"},
    "A4_hybrid": {"eval_stride": 1, "epochs": 50, "patience": 8, "min_delta": 1e-6, "checkpoint": "val_mse"},
    "F-D": {"eval_stride": 1, "epochs": 50, "patience": 8, "min_delta": 1e-6, "checkpoint": "val_mse", "n_parameters": "215,295 (F=175)"},
    "G1_comparable": {"eval_stride": 1, "clipping": "[-20,20]", "fusion": "concat", "hidden": 32},
    "G1_full": {"eval_stride": 1, "clipping": "[-20,20]", "fusion": "concat", "hidden": 64},
    "G1_gated_fusion": {"eval_stride": 1, "clipping": "[-20,20]", "fusion": "gated_softmax", "hidden": 32},
    "multi_scale": {"eval_stride": 1, "clipping": "[-20,20]", "fusion": "concat", "hidden": 32},
    "C-1": {"eval_stride": 1, "consistency_weight": 0.1, "extra_tcn_dilation": 4},
    "C-2": {"eval_stride": 1, "kl_beta": 0.001, "latent": "Gaussian mu/logvar"},
    "A4_t64_mean": {"eval_stride": 8, "scoring": "window mean + OR"},
    "conv1d_mad": {"eval_stride": 8, "loss": "MAD-L1", "dropout": 0.3, "scoring": "top5 last point"},
    "hybrid_mad": {"eval_stride": 8, "loss": "MAD-L1", "scoring": "top5 last point"},
    "hybrid_mad_per_timestep": {"eval_stride": 8, "loss": "MAD-L1", "scoring": "per-timestep top5"},
    "A1_lstm": {"eval_stride": 8},
    "A2_conv1d": {"eval_stride": 8},
    "A3_tcn": {"eval_stride": 8},
    "hybrid_tcn_lstm": {"eval_stride": 8},
    "vanilla_ae": {"eval_stride": 8},
    "recursive_lstm": {"eval_stride": 8},
    "ESA_A4_per_channel": {"window": 256, "eval_stride": 1, "epochs": 50, "patience": 8, "min_delta": 1e-6, "checkpoint": "val_huber", "masking": "NaN mask in loss", "loss": "Huber 0.1", "preprocessing": "ESA adapted_7f, per-channel StandardScaler"},
    "ESA_A4_shared": {"window": 256, "eval_stride": 1, "epochs": 50, "patience": 8, "min_delta": 1e-6, "checkpoint": "val_huber", "masking": "NaN mask in loss", "loss": "Huber 0.1", "preprocessing": "ESA adapted_7f, per-channel StandardScaler, shared model"},
}

for a in inv["architectures"]:
    full = dict(COMMON)
    full.update({
        "architecture": a["display"],
        "loss": a["loss"],
        "scoring": a["scoring"],
        "preprocessing": a["preprocessing"],
        "seeds": a["seeds"],
        "split": a["split"],
        "n_parameters": a["params"],
    })
    full.update(OV.get(a["name"], {}))
    a["parameters_full"] = full

(J / "architectures_inventory.json").write_text(json.dumps(inv, ensure_ascii=False, indent=2), encoding="utf-8")

for a in inv["architectures"]:
    md = A / f"{a['name']}.md"
    if not md.exists():
        continue
    text = md.read_text(encoding="utf-8")
    if "## Все параметры" in text:
        continue
    lines = "\n".join(f"| {k} | {v} |" for k, v in a["parameters_full"].items())
    text = text.rstrip() + "\n\n## Все параметры\n\n| Параметр | Значение |\n|---|---|\n" + lines + "\n"
    md.write_text(text, encoding="utf-8")

print("updated", J / "architectures_inventory.json")
print("md", len(list(A.glob("*.md"))))
