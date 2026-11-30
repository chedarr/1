from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
J = ROOT / "json" / "arch_audit"
A = ROOT / "reports" / "arch_audit" / "architectures"

LAYERS = {
    "A1_lstm": ["Input (window=64, F)", "LSTM(latent=16)", "RepeatVector(64)", "LSTM(16, return_sequences=True)", "TimeDistributed Dense(F, tanh)"],
    "A2_conv1d": ["Input (64,F)", "Conv1D 32, k=3, same, ReLU", "Conv1D 64, k=5, same, ReLU", "Conv1D 128, k=3, dilation=2, ReLU", "Flatten", "Dense(latent)", "Dense(64*F, ReLU)", "Reshape(64,F)"],
    "A3_tcn": ["Input (64,F)", "TCN block 64, d=1 (2x causal Conv1D k=3 + residual)", "TCN block 64, d=2", "TCN block 128, d=4", "GlobalAveragePooling1D", "Dense(latent, ReLU)", "Dense(64*F, ReLU)", "Reshape(64,F)"],
    "A4_hybrid": ["Input (64,F)", "Conv1D 64, k=3, causal, ReLU (stem)", "TCN block 64, d=1", "TCN block 64, d=2", "LSTM(32)", "Dense(latent=16, ReLU)", "Dense(64*32, ReLU)", "Reshape(64,32)", "Conv1D 64, k=3, same, ReLU", "Conv1D 64, k=3, same, ReLU", "Conv1D F, k=3, same"],
    "hybrid_tcn_lstm": ["Input (64,F)", "TCN block 64, d=1", "TCN block 64, d=2", "LSTM(32)", "Dense(latent, ReLU)", "Reconstruction head: Dense(64*F, ReLU) + Reshape", "Prediction head: Dense(F)"],
    "F-D": ["Input (64,F)", "3 parallel causal TCN branches: k=3/5/9, d=1/2/4", "Softmax gated fusion", "Dense(64)", "LSTM(32)", "Dense(latent=16, ReLU)", "Dense(64*32, ReLU)", "Reshape(64,32)", "Conv1D 64", "Conv1D 64", "Conv1D F"],
    "G1_comparable": ["Input (64,F)", "3 parallel causal TCN branches: k=3/5/9, d=1/2/4, residual", "Concatenate + Conv1D(3*hidden, 1, ReLU)", "BiGRU(16, return_sequences=True)", "Conv1D(latent=16, 1)", "Decoder Conv1D(32, 1, ReLU)", "BiGRU(16, return_sequences=True)", "Conv1D(3*hidden, 1, ReLU)", "3 decoder branches: k=3/5/9, d=1/2/4", "Concatenate + Conv1D(F, 1)"],
    "G1_full": ["Input (64,F)", "3 parallel causal TCN branches, hidden=64, k=3/5/9, d=1/2/4, residual", "Concatenate + Conv1D(3*hidden, 1, ReLU)", "BiGRU(16, return_sequences=True)", "Conv1D(latent=16, 1)", "Symmetric decoder with hidden=64"],
    "G1_gated_fusion": ["Input (64,F)", "3 parallel causal TCN branches, k=3/5/9, d=1/2/4", "BranchSoftmax gated fusion + input projection", "BiGRU(16, return_sequences=True)", "Conv1D(latent=16, 1)", "Symmetric decoder"],
    "multi_scale": ["Input (64,F)", "3 parallel causal TCN branches", "Residual multi-scale fusion", "BiGRU(16)", "Latent T x 16", "Symmetric decoder"],
    "C-1": ["A4 encoder", "Extra TCN block d=4", "Consistency loss weight 0.1", "A4 decoder"],
    "C-2": ["A4 encoder", "Gaussian latent: mu/logvar", "KL beta=0.001", "A4 decoder"],
    "conv1d_mad": ["Input (64,F)", "Conv1D 32 k=3", "Conv1D 64 k=5", "Conv1D 128 k=3 d=2", "Flatten", "Dense(latent)", "Dense(64*F)", "Reshape", "MAD-L1 loss", "top5 last-point scoring"],
    "hybrid_mad": ["Input (64,F)", "TCN 64 d=1", "TCN 64 d=2", "LSTM(32)", "Dense(latent)", "Reconstruction head", "Prediction head", "MAD-L1 loss", "top5 last-point scoring"],
    "hybrid_mad_per_timestep": ["Input (64,F)", "TCN 64 d=1", "TCN 64 d=2", "LSTM(32)", "Per-timestep top5 scoring", "MAD-L1 loss"],
    "vanilla_ae": ["Input (64,F)", "Flatten", "Dense(64, ReLU)", "Dense(latent=16, ReLU)", "Dense(64, ReLU)", "Dense(64*F, tanh)", "Reshape(64,F)"],
    "recursive_lstm": ["Input (64,F)", "LSTM encoder", "Recursive decoder", "Point reconstruction"],
    "A4_t64_mean": ["A4 hybrid TCN-LSTM", "Window mean score", "OR event aggregation", "gap=12"],
    "A4_final": ["A4 hybrid TCN-LSTM", "Point overlap mean", "q99 validation threshold", "One-to-one event matching, gap=0"],
    "ESA_A4_per_channel": ["Input (256,7)", "A4 hybrid TCN-LSTM", "Masked Huber loss", "q99 validation threshold", "per-channel model"],
    "ESA_A4_shared": ["Input (256,7)", "A4 hybrid TCN-LSTM shared across 58 channels", "Masked Huber loss", "q99 validation threshold"],
}

inv = json.loads((J / "architectures_inventory.json").read_text(encoding="utf-8"))
for a in inv["architectures"]:
    a["layers_text"] = LAYERS.get(a["name"], [])
(J / "architectures_inventory.json").write_text(json.dumps(inv, ensure_ascii=False, indent=2), encoding="utf-8")

for a in inv["architectures"]:
    md = A / f"{a['name']}.md"
    if not md.exists():
        continue
    text = md.read_text(encoding="utf-8")
    if "## Архитектура текстом" in text:
        continue
    lines = "\n".join(f"{i+1}. {x}" for i, x in enumerate(a["layers_text"]))
    text = text.rstrip() + "\n\n## Архитектура текстом\n\n" + lines + "\n"
    md.write_text(text, encoding="utf-8")

print("updated", J / "architectures_inventory.json")
print("md_updated", len(list(A.glob("*.md"))))
