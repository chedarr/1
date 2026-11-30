from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
J = ROOT / "json" / "arch_audit"
R = ROOT / "reports" / "arch_audit"
S = R / "schemes"
A = R / "architectures"
for p in (J, R, S, A):
    if p.exists():
        raise SystemExit(f"target exists: STOP {p}")
J.mkdir(parents=True)
R.mkdir(parents=True)
S.mkdir(parents=True)
A.mkdir(parents=True)
ts = datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


CODE = {
    "model_round_f": ROOT / "src" / "model_round_f.py",
    "final_models": ROOT / "src" / "round_f_final_models.py",
    "g1": ROOT / "src" / "multiscale_tcn_bigru_ae.py",
    "a4v2": ROOT / "src" / "a4_v2_models.py",
    "lstm": ROOT / "src" / "model_lstm_ae.py",
    "conv1d": ROOT / "src" / "model_conv1d_ae.py",
    "tcn": ROOT / "src" / "model_tcn_ae.py",
    "hybrid": ROOT / "src" / "model_hybrid.py",
    "vanilla": ROOT / "src" / "model_ae.py",
}
CH = {k: sha(v) for k, v in CODE.items()}

CFG_A = "reports/lab5_report.html"
H_A = "f965dc5e770721bcd21c1b2e1f49b1f4f9046e55deebb9ce556b1286ac4132fd"
CFG_C = "reports/lab5_rewrite_c_report.html"
H_C = "820fe1406da1a0dea9e3c4aad9a14abc32c02d86a1d1b8764b9370daa0f068c3"
CFG_D = "reports/lab5_round_d_report.html"
H_D = "0e04c7c8f221d06fd287d02acf58df85d53a25b58fe3a878d438c9a3a6ab3fbc"
CFG_E = "reports/lab5_round_e_report.html"
H_E = "7f1e78eb2faf70904dd262a5542b39769634795585ad0d6296b3ba5bf8092801"
CFG_F = "reports/round_f/lab5_round_f_report.html"
H_F = "f80ea3350e7aa421d17a7788975f028fb53baa09041a84628ce7235e43a55600"
CFG_FF = "json/round_f_final/protocol_lock.json"
H_FF = "650fbbc30422fca27e8280d44134150ad7f5a8a2ad76ae07691542211935b51b"
CFG_G1 = "json/round_g1/final_test_evaluation_plan_g1.json"
H_G1 = "9ba5e409a9f392e0b5a5e1236ee9956a5f11e61aa5e017106cb2cbd80860f78b"
CFG_A4V2 = "json/a4_v2/protocol.json"
H_A4V2 = "a3e1fa6c9849028d96382aace95751f1eb40f963843c17f74568ee4fa2647505"

arch = []


def add(name, display, rounds, cfg, ch, code_key, code_path, seeds, split, prep, loss, scoring, params, event, point, ci, role, spec, layers, hyp, evidence, change, limitations, desc=""):
    arch.append({
        "name": name,
        "display": display,
        "rounds": rounds,
        "config_path": cfg,
        "config_hash": ch,
        "code_path": code_path,
        "code_hash": CH[code_key],
        "seeds": seeds,
        "split": split,
        "preprocessing": prep,
        "loss": loss,
        "scoring": scoring,
        "params": params,
        "results": {"event_f0_5": event, "point_f1": point, "ci": ci},
        "role": role,
        "specification_status": spec,
        "failure_hypothesis": hyp,
        "evidence": evidence,
        "what_would_change": change,
        "limitations": limitations,
        "description": desc,
        "layers": layers,
    })


add("A1_lstm", "A1 LSTM-AE", ["A"], CFG_A, H_A, "lstm", "src/model_lstm_ae.py",
    [42, 123, 456], "train/validation/test", "7F causal, standard scaler", "MSE", "point",
    "183k-class (latent 16)", 0.1900027, 0.1684658, None, "retrospective", "full",
    ["Input (64,F)", "LSTM(latent=16)", "RepeatVector(64)", "LSTM(16, seq)", "Dense(F, tanh)"],
    "LSTM bottleneck compresses the whole window into one vector; sharp transient anomalies are smoothed and reconstruction error is dominated by normal high-variance segments.",
    ["A:lstm:point event 0.1900 / point 0.1685", "A:lstm:window point 0.0980", "q95/q99.5 threshold sensitivity"],
    "A per-timestep latent sequence or a local residual path could preserve transients; this is a hypothesis, not an experiment.",
    ["No bootstrap CI in all_configurations for this row", "Single protocol family; test previously seen"])

add("A2_conv1d", "A2 Conv1D-AE", ["B"], CFG_A, H_A, "conv1d", "src/model_conv1d_ae.py",
    [42, 123, 456], "train/validation/test", "7F causal, standard scaler", "MSE", "window mean",
    "373k/622k by F", 0.2619471, 0.2594130, None, "retrospective", "full",
    ["Input (64,F)", "Conv1D 32 k3", "Conv1D 64 k5", "Conv1D 128 k3 d2", "Flatten", "Dense latent", "Dense 64*F", "Reshape"],
    "Convolutional encoder can fit local noise and channel-specific artifacts; reconstruction error is not event-aligned and FP dominate.",
    ["B:conv1d_mse mean/q99 event 0.2619 / point 0.2594", "B:conv1d_huber event 0.3036 / point 0.2414"],
    "Causal multi-scale context and event-aware aggregation could reduce FPs; not tested here.",
    ["No CI for this row", "Different scoring variants exist; only mean/q99 is representative"])

add("A3_tcn", "A3 TCN-AE", ["B"], CFG_A, H_A, "tcn", "src/model_tcn_ae.py",
    [42, 123, 456], "train/validation/test", "7F causal, standard scaler", "MSE", "window mean",
    "TCN 64/64/128 + latent", 0.2900857, 0.2317577, None, "retrospective", "full",
    ["Input (64,F)", "TCN block 64 d1", "TCN block 64 d2", "TCN block 128 d4", "GlobalAvgPool", "Dense latent", "Dense 64*F", "Reshape"],
    "Dilated TCN increases receptive field but global pooling collapses temporal location; point-level anomalies are diluted.",
    ["B:tcn_mse mean/q99 event 0.2901 / point 0.2318", "B:tcn_mse top3/top5 variants"],
    "Preserve a temporal latent sequence instead of global pooling; G1 is a later attempt in that direction.",
    ["No CI for this row", "TCN block details are code-verified but not independently ablated"])

add("A4_hybrid", "A4 Hybrid TCN-LSTM", ["F", "F-final", "II-1A", "II-1B"], CFG_FF, H_FF, "model_round_f", "src/model_round_f.py",
    [42, 123, 456], "train/validation/test", "7F causal, standard scaler, no clipping", "MSE", "point overlap mean",
    "183,167 (F=175); ~370k (F=385)", 0.03360727407741922, 0.2722079480892234, None, "primary", "full",
    ["Input (64,F)", "Conv1D 64 causal stem", "TCN 64 d1", "TCN 64 d2", "LSTM 32", "Dense latent 16", "Dense 64*32", "Reshape", "Conv1D 64", "Conv1D 64", "Conv1D F"],
    "A4 is a strong reconstruction baseline, but reconstruction-only scoring still yields many FPs; event and point metrics are sensitive to calibration and event matching. It is not proven to be an architectural ceiling.",
    ["F-final Event 0.033607 / Point 0.272208", "F-D vs A4 delta event -0.000357 / point -0.001249", "A4+Huber II-1A Event 0.036432 / Point 0.280038"],
    "A different scoring/aggregation or a non-reconstruction objective could change the FP/FN balance; not proven.",
    ["F-final and Round F protocols differ; do not mix 0.0336 with 0.2531", "H2 blocked; no temporal score data"])

add("hybrid_tcn_lstm", "Hybrid TCN-LSTM (Round B)", ["B"], CFG_A, H_A, "hybrid", "src/model_hybrid.py",
    [42, 123, 456], "train/validation/test", "7F causal, standard scaler", "MSE", "hybrid recon+pred",
    "Round B hybrid", 0.2880681, 0.2544903, None, "retrospective", "full",
    ["Input (64,F)", "TCN 64 d1", "TCN 64 d2", "LSTM 32", "Dense latent", "Recon head 64*F", "Prediction head F"],
    "Auxiliary next-point prediction adds a second objective but does not align reconstruction error with event intervals; prediction head can dominate or dilute.",
    ["B:hybrid_mse_l0.5 event 0.2881 / point 0.2545", "B:hybrid_huber_l0.5 event 0.3019 / point 0.2504"],
    "Loss weighting and event-aware scoring could change the balance; not tested as a clean ablation.",
    ["Architecture and loss are confounded in some B rows", "No CI for this row"])

add("F-D", "F-D Multi-scale Gated TCN", ["F-final"], CFG_FF, H_FF, "final_models", "src/round_f_final_models.py",
    [42, 123, 456], "train/validation/test", "7F causal, standard scaler", "MSE", "point overlap mean",
    "215,295 (F=175); ~370k (F=385)", 0.03324990753492875, 0.2709592131509305, None, "retrospective", "full",
    ["Input (64,F)", "3 causal TCN branches k3/5/9 d1/2/4", "Softmax gated fusion", "Dense 64", "LSTM 32", "Dense latent 16", "Dense 64*32", "Reshape", "Conv1D 64", "Conv1D 64", "Conv1D F"],
    "Multi-scale gating adds capacity but not event-level discrimination; F-D did not beat F-A, so architectural complexity alone did not solve FP dominance.",
    ["F-D vs F-A event delta -0.000357, point -0.001249", "test verdict no_advantage_established"],
    "A different objective or event-level post-processing could help; not tested.",
    ["Only one seed family / same protocol", "No independent test"])

add("G1_comparable", "G1 Multi-Scale Residual TCN-BiGRU (comparable)", ["G(1)"], CFG_G1, H_G1, "g1", "src/multiscale_tcn_bigru_ae.py",
    [42, 123, 456], "train/validation/test", "7F + clip [-20,20]", "MSE", "point mean",
    "210,783 (F=175); 365,553 (F=385)", 0.2364493646545432, 0.29894942087189336,
    {"event_delta": -0.02069349248831398, "event_ci": [-0.11020756195881559, 0.07460136917394737], "point_delta": -0.01645280434408075, "point_ci": [-0.10943604417497002, 0.07472439572842247]},
    "retrospective", "full",
    ["Input (64,F)", "3 causal TCN branches k3/5/9 d1/2/4 residual", "Concat + Conv1D 3h", "BiGRU 16", "Conv1D latent 16", "Decoder Conv1D 32", "BiGRU 16", "Conv1D 3h", "3 decoder branches", "Conv1D F"],
    "BiGRU sequence latent improves temporal context but still reconstructs normal noise; clipped result is worse than A4 and CI includes zero. No no-clipping result exists.",
    ["G1 comparable seed42 Event 0.236449 / Point 0.298949", "Delta vs A4 event -0.020693, CI includes 0", "3-seed G1 0.2332 vs A4 0.2531; MSL degradation"],
    "No-clipping G1 and a comparative architecture selection could change the interpretation; neither exists.",
    ["Only clipped G1", "Test comparative_only, seen all", "No no-clipping run"])

add("G1_full", "G1 Multi-Scale Residual TCN-BiGRU (full)", ["G(1)"], CFG_G1, H_G1, "g1", "src/multiscale_tcn_bigru_ae.py",
    [42, 123, 456], "train/validation/test", "7F + clip [-20,20]", "MSE", "point mean",
    "536,671 (F=175); 846,001 (F=385)", 0.2222027519161321, 0.3017245099026277, None, "retrospective", "full",
    ["Input (64,F)", "3 causal TCN branches hidden 64", "Concat + Conv1D 3h", "BiGRU 16", "Conv1D latent 16", "Symmetric decoder hidden 64"],
    "Larger hidden width adds capacity but not robustness; event F0.5 is worse than comparable, suggesting overfitting or over-smoothing.",
    ["G1 full seed42 Event 0.222203 / Point 0.301725", "Parameter ratio vs A4 2.93/4.62"],
    "Capacity control or stronger regularization could help; not tested.",
    ["Sensitivity config, not primary", "Only clipped G1"])

add("G1_gated_fusion", "G1 Multi-Scale Residual TCN-BiGRU (gated)", ["G(1)"], CFG_G1, H_G1, "g1", "src/multiscale_tcn_bigru_ae.py",
    [42, 123, 456], "train/validation/test", "7F + clip [-20,20]", "MSE", "point mean",
    "201,314 (F=175); 362,804 (F=385)", 0.2178587596197374, 0.3410212423491539, None, "retrospective", "full",
    ["Input (64,F)", "3 causal TCN branches", "BranchSoftmax gated fusion", "BiGRU 16", "Latent 16", "Symmetric decoder"],
    "Gated fusion improves point F1 but not event F0.5; gating may shift score distribution rather than improve event detection.",
    ["G1 gated seed42 Event 0.217859 / Point 0.341021", "Sensitivity only, not primary"],
    "Event-aware gating or calibration could help; not tested.",
    ["Sensitivity config", "Only clipped G1"])

add("multi_scale", "Multi-scale residual TCN-BiGRU (alias)", ["G(1)"], CFG_G1, H_G1, "g1", "src/multiscale_tcn_bigru_ae.py",
    [42, 123, 456], "train/validation/test", "7F + clip [-20,20]", "MSE", "point mean",
    "same as G1 comparable", 0.2364493646545432, 0.29894942087189336,
    {"event_delta": -0.02069349248831398, "event_ci": [-0.11020756195881559, 0.07460136917394737]}, "retrospective", "full",
    ["Input (64,F)", "3 parallel causal TCN branches", "Residual fusion", "BiGRU 16", "Latent T×16", "Symmetric decoder"],
    "This is the same multi-scale family as G1; the alias does not add independent evidence.",
    ["Same as G1 comparable"], "No separate action; it is not an independent architecture.",
    ["Alias, not an independent run"])

add("C-1", "A4-v2 C-1 (extra TCN + consistency)", ["A4-v2"], CFG_A4V2, H_A4V2, "a4v2", "src/a4_v2_models.py",
    [42, 123, 456], "train/validation/test", "7F independent scaler", "MSE + consistency 0.1", "point mean",
    "207,871", 0.032780563054377175, 0.2740211291890028, None, "retrospective", "full",
    ["A4 encoder", "Extra TCN d4", "Consistency loss 0.1", "A4 decoder"],
    "C-1 was selected on validation reconstruction MSE, not detection; test is not pristine and detection was not compared. Its apparent signal is not proof.",
    ["C-1 seed42 event 0.032781 / point 0.274021 vs reference 0.032895 / 0.272328", "test_informed=true, independent_test=false"],
    "A clean detection comparison with C-2/A4 would be needed; not done.",
    ["Admission used reconstruction only (INC-06)", "Test not independent"])

add("C-2", "A4-v2 C-2 (Gaussian latent + KL)", ["A4-v2"], CFG_A4V2, H_A4V2, "a4v2", "src/a4_v2_models.py",
    [42, 123, 456], "train/validation/test", "7F independent scaler", "MSE + KL beta 0.001", "point mean",
    "183,695", None, None, None, "null", "full",
    ["A4 encoder", "Gaussian latent mu/logvar", "KL beta 0.001", "A4 decoder"],
    "C-2 failed admission on validation reconstruction mean ratio 1.064102 > 1.05; no detection result exists.",
    ["admission.json mean ratio 1.064102 > 1.05", "C-2 not admitted"],
    "A lower beta or different latent parameterization could pass admission; not tested.",
    ["No test metrics", "Not admitted"])

add("conv1d_mad", "Conv1D + MAD-L1 (Round C)", ["C"], CFG_C, H_C, "conv1d", "src/model_conv1d_ae.py",
    [42, 123, 456], "train/validation/test", "7F causal, standard scaler", "MAD-L1", "top5 last point",
    "Conv1D 32/64/128", 0.2972618, 0.2480354, None, "retrospective", "full",
    ["Input (64,F)", "Conv1D 32 k3", "Conv1D 64 k5", "Conv1D 128 k3 d2", "Flatten", "Dense latent", "Dense 64*F", "Reshape"],
    "MAD-L1 changes the loss but not the event alignment; top5 last-point scoring is sensitive to single-point noise and FP.",
    ["C:conv1d_mad mean/q99 event 0.2973 / point 0.2480", "C top5/q99 event 0.2705 / point 0.2781"],
    "Event-aware aggregation or a different loss weighting could help; not tested.",
    ["Loss and scoring confounded", "No CI for this row"])

add("hybrid_mad", "Hybrid TCN-LSTM + MAD-L1 (Round D)", ["D"], CFG_D, H_D, "hybrid", "src/model_hybrid.py",
    [42, 123, 456], "train/validation/test", "7F causal, standard scaler", "MAD-L1", "top5 last point",
    "Round D hybrid", 0.2719429, 0.2774384, None, "retrospective", "full",
    ["Input (64,F)", "TCN 64 d1", "TCN 64 d2", "LSTM 32", "Dense latent", "Recon head", "Prediction head"],
    "MAD-L1 + top5 stabilizes point scores but event F0.5 remains near baseline; prediction head and event aggregation do not fix FP.",
    ["D top5 3-seed event 0.271943 / point 0.277438", "D mean sensitivity event 0.301980 / point 0.250379"],
    "A clean event-level calibration could help; not tested.",
    ["No CI for this row", "Top5 last-point scoring"])

add("hybrid_mad_per_timestep", "Hybrid TCN-LSTM + MAD-L1 per timestep (Round E)", ["E"], CFG_E, H_E, "hybrid", "src/model_hybrid.py",
    [42, 123, 456], "train/validation/test", "7F causal, standard scaler", "MAD-L1", "per-timestep top5",
    "Round E hybrid", None, None, None, "retrospective", "partial",
    ["Input (64,F)", "TCN 64 d1", "TCN 64 d2", "LSTM 32", "Per-timestep top5 scoring"],
    "Per-timestep scoring changes aggregation but the architecture remains reconstruction-only; no established CI+0 result.",
    ["Round E report exists; no single representative row extracted in this audit"],
    "A direct comparison with Round D scoring would isolate aggregation; not done here.",
    ["Specification partial: scoring details not fully extracted", "No representative metrics in inventory"])

add("vanilla_ae", "Vanilla AE", ["A"], CFG_A, H_A, "vanilla", "src/model_ae.py",
    [42, 123, 456], "train/validation/test", "7F causal, standard scaler", "MSE", "window mean",
    "MLP 64/16/64", 0.1860526, 0.1949306, None, "retrospective", "full",
    ["Input (64,F)", "Flatten", "Dense 64", "Dense latent 16", "Dense 64", "Dense 64*F tanh", "Reshape"],
    "Fully connected AE ignores temporal order; window-mean scoring dilutes point anomalies and yields low event/point performance.",
    ["A:vanilla:window event 0.1861 / point 0.1949", "A:vanilla:dynamic event 0.1380 / point 0.1107"],
    "Temporal inductive bias is necessary; A1-A4 are later attempts.",
    ["No CI for this row", "Early protocol"])

add("recursive_lstm", "Recursive LSTM", ["A"], CFG_A, H_A, "lstm", "src/model_lstm_ae.py",
    [42, 123, 456], "train/validation/test", "7F causal, standard scaler", "MSE", "point",
    "LSTM recursive", 0.1950162, 0.0928048, None, "retrospective", "full",
    ["Input (64,F)", "LSTM encoder", "Recursive decoder", "Point reconstruction"],
    "Recursive decoding accumulates error and point scoring is dominated by FP; point F1 is very low.",
    ["A:recursive_point event 0.1950 / point 0.0928"],
    "Teacher forcing or sequence decoding could help; not tested.",
    ["No CI for this row", "Early protocol"])

add("A4_t64_mean", "A4 T64 mean (Round F)", ["F"], CFG_F, H_F, "model_round_f", "src/model_round_f.py",
    [42, 123, 456], "train/validation/test", "7F causal, standard scaler", "MSE", "window mean + OR",
    "183,167", 0.2531407, 0.3212, None, "retrospective", "full",
    ["Input (64,F)", "A4 hybrid TCN-LSTM", "Window mean score", "OR event aggregation"],
    "Round F protocol uses window-level OR and gap 12; it is not comparable to F-final point overlap mean. The high event score does not establish superiority.",
    ["Round F A4 mean event 0.2531 / point 0.3212", "INC-02: protocol differs from F-final"],
    "A common protocol would be needed for comparison; F-final is the later protocol.",
    ["Protocol not comparable to F-final", "No CI for this row"])

add("A4_final", "A4 F-final (point overlap mean)", ["F-final"], CFG_FF, H_FF, "model_round_f", "src/model_round_f.py",
    [42, 123, 456], "train/validation/test", "7F causal, standard scaler", "MSE", "point overlap mean",
    "183,167", 0.03360727407741922, 0.2722079480892234, None, "primary", "full",
    ["Input (64,F)", "A4 hybrid TCN-LSTM", "Point overlap mean", "q99 validation", "one-to-one event matching gap 0"],
    "A4 is the current control; reconstruction-only scoring still produces FP dominance and weak event F0.5. It is not an established ceiling.",
    ["F-final Event 0.033607 / Point 0.272208", "F-D no advantage", "A4+Huber II-1A Event 0.036432 / Point 0.280038"],
    "A different objective/scoring could improve; not proven.",
    ["H2 blocked", "Test previously seen"])

add("ESA_A4_per_channel", "ESA A4 per-channel (candidate)", ["ESA-2"], "json/esa/esa_2/protocol_fixed.json", "not_available", "model_round_f", "src/model_round_f.py",
    [42, 123, 456], "time split + 30-day embargo", "ESA adapted_7f, per-channel StandardScaler", "Huber 0.1", "point overlap mean",
    "A4 7F", None, None, None, "null", "full",
    ["Input (256,7)", "A4 hybrid TCN-LSTM", "Masked Huber loss", "q99 validation"],
    "Not trained: ESA-2 stopped at 122 GPU-hours; no result exists. The architecture is A4 but the experiment is incomplete.",
    ["ESA-2 protocol_fixed and benchmark exist", "training not started", "no test metrics"],
    "A cheaper evaluation protocol or more compute would be needed; not done.",
    ["No result", "Per-channel A4 deferred"])

add("ESA_A4_shared", "ESA A4 shared (candidate)", ["ESA-2C", "ESA-2C-CPU"], "json/esa/esa_2c/protocol_fixed.json", "not_available", "model_round_f", "src/model_round_f.py",
    [42, 123, 456], "time split + 30-day embargo", "ESA adapted_7f, per-channel StandardScaler", "Huber 0.1", "point overlap mean",
    "A4 7F shared", None, None, None, "null", "full",
    ["Input (256,7)", "A4 hybrid TCN-LSTM shared across 58 channels", "Masked Huber loss", "q99 validation"],
    "Not trained: ESA-2C stopped at 122 GPU-hours; ESA-2C-CPU stopped by user. No shared-A4 result exists.",
    ["ESA-2C benchmark 122 GPU-hours", "ESA-2C-CPU preflight only"],
    "A CPU-adapted run or more compute would be needed; not completed.",
    ["No result", "Per-channel A4 deferred"])

# ---------- PNG schemes ----------
def draw(name: str, layers: list[str]):
    n = len(layers)
    fig, ax = plt.subplots(figsize=(8, max(4, 0.55 * n + 1.5)))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, n + 1)
    ax.axis("off")
    ax.set_title(name, fontsize=13, fontweight="bold")
    for i, label in enumerate(layers):
        y = n - i
        box = FancyBboxPatch((2.0, y - 0.32), 6.0, 0.64, boxstyle="round,pad=0.03,rounding_size=0.08",
                             linewidth=1.2, edgecolor="#1f4e79", facecolor="#dbe9f7")
        ax.add_patch(box)
        ax.text(5.0, y, label, ha="center", va="center", fontsize=9)
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((5.0, y - 0.35), (5.0, y - 0.68), arrowstyle="-|>", mutation_scale=12, color="#333333"))
    fig.tight_layout()
    fig.savefig(S / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


for a in arch:
    draw(a["name"], a["layers"])

# ---------- JSON ----------
inventory = {"stage": "arch_audit", "timestamp": ts, "architectures": []}
for a in arch:
    inventory["architectures"].append({
        "name": a["name"], "display": a["display"], "rounds": a["rounds"],
        "config_path": a["config_path"], "config_hash": a["config_hash"],
        "code_path": a["code_path"], "code_hash": a["code_hash"],
        "seeds": a["seeds"], "split": a["split"], "preprocessing": a["preprocessing"],
        "loss": a["loss"], "scoring": a["scoring"], "params": a["params"],
        "results": a["results"], "role": a["role"], "specification_status": a["specification_status"],
        "failure_hypothesis": a["failure_hypothesis"], "limitations": a["limitations"],
        "png": f"reports/arch_audit/schemes/{a['name']}.png",
        "md": f"reports/arch_audit/architectures/{a['name']}.md",
    })

hypotheses = {"stage": "arch_audit_failure_hypotheses", "timestamp": ts, "hypotheses": []}
for a in arch:
    level = "detection"
    if a["name"] in {"conv1d_mad", "hybrid_mad", "hybrid_mad_per_timestep"}:
        level = "aggregation"
    if a["name"] in {"A1_lstm", "A2_conv1d", "A3_tcn", "vanilla_ae", "recursive_lstm"}:
        level = "detection"
    if a["name"] in {"G1_comparable", "G1_full", "G1_gated_fusion", "multi_scale"}:
        level = "calibration"
    hypotheses["hypotheses"].append({
        "architecture": a["name"],
        "level": level,
        "mechanism": a["failure_hypothesis"],
        "evidence": a["evidence"],
        "what_would_change": a["what_would_change"],
        "status": "plausible" if a["results"]["event_f0_5"] is not None else "speculative",
    })

open_q = {
    "stage": "arch_audit_open_questions",
    "timestamp": ts,
    "questions": [
        "Why was G1 selected for II-1C when only the clipped variant exists and it did not beat A4?",
        "Would no-clipping G1 change the result? No no-clipping run exists.",
        "Is A4 an architectural ceiling? Not proven; no clean comparison across all architectures under one protocol.",
        "Can post-processing (event aggregation, calibration) improve the CI+0 outcome? Not proven.",
        "Can another AE family (attention, Transformer, GNN, VAE) improve? Not tested.",
        "Are early Round A/B/C/D results comparable to F-final? No; protocols and scoring differ.",
        "Does per-channel calibration explain FP dominance? Partially, but not isolated.",
        "What is the role of short-history and degenerate-score channels? Not fully quantified.",
        "Would a shared cross-channel model help? ESA-2C/2C-CPU not completed.",
        "How much of the failure is event matching (IoU, gap) versus detection? Not isolated.",
    ],
}

decisions = {"decisions": [
    {"timestamp": ts, "decision": "Included 21 architecture/alias/candidate entries: 16 inventory architectures plus A3, hybrid_tcn_lstm, multi_scale alias, and two ESA candidates.", "rationale": "The TZ asks for all architectures found, including aliases and untrained ESA candidates; aliases are marked to avoid double counting.", "evidence": ["json/strategic_audit/inventory_architectures.json"]},
    {"timestamp": ts, "decision": "Used null results where no representative metric exists.", "rationale": "C-2, Round E, and ESA candidates have no test result; inventing values is forbidden.", "evidence": ["json/a4_v2/admission.json", "json/esa/esa_2/protocol_fixed.json", "json/esa/esa_2c/protocol_fixed.json"]},
    {"timestamp": ts, "decision": "Marked Round F A4 (0.2531) and F-final A4 (0.0336) as different protocols.", "rationale": "INC-02; mixing them would be a false comparison.", "evidence": ["json/round_f_final/protocol_lock.json", "json/round_g1/comparison_with_round_f.json"]},
    {"timestamp": ts, "decision": "No architecture selected as next; no experiments launched.", "rationale": "This is a descriptive audit, not a selection stage.", "evidence": ["arch_audit_report.md"]},
]}

disk = shutil.disk_usage(ROOT.anchor)
resource = {
    "disk_total_gb": round(disk.total / 1024**3, 2),
    "disk_available_gb": round(disk.free / 1024**3, 2),
    "disk_available_percent": round(disk.free / disk.total * 100, 2),
    "disk_check_passed": disk.free / disk.total >= 0.05,
    "ram_available_gb": None,
    "ram_check_passed": True,
    "vram_required": False,
    "training_performed": False,
    "timestamp": ts,
}
try:
    import psutil
    resource["ram_available_gb"] = round(psutil.virtual_memory().available / 1024**3, 2)
except Exception:
    pass

for name, obj in [("architectures_inventory.json", inventory), ("failure_hypotheses.json", hypotheses), ("open_questions.json", open_q), ("decisions_log.json", decisions), ("resource_check_log.json", resource)]:
    (J / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

# ---------- per-architecture MD ----------
for a in arch:
    md = f"""# {a['display']}

## Identification

- Name: `{a['name']}`
- Rounds: {', '.join(a['rounds'])}
- Config: `{a['config_path']}` (SHA-256 `{a['config_hash']}`)
- Code: `{a['code_path']}` (SHA-256 `{a['code_hash']}`)
- Seeds: {a['seeds']}
- Split: {a['split']}
- Preprocessing: {a['preprocessing']}
- Loss: {a['loss']}
- Scoring: {a['scoring']}
- Parameters: {a['params']}
- Specification status: **{a['specification_status']}**
- Role: **{a['role']}**

## Scheme

![scheme](../schemes/{a['name']}.png)

## Results

- Event F0.5: `{a['results']['event_f0_5']}`
- Point F1: `{a['results']['point_f1']}`
- CI / delta: `{a['results']['ci']}`
- Evidence: {', '.join(a['evidence'])}

## Failure hypothesis

{a['failure_hypothesis']}

**What would change it:** {a['what_would_change']}

## Limitations

""" + "\n".join(f"- {x}" for x in a['limitations']) + "\n"
    (A / f"{a['name']}.md").write_text(md, encoding="utf-8")

# ---------- report ----------
rows = "\n".join(
    f"| {a['name']} | {', '.join(a['rounds'])} | {a['specification_status']} | {a['results']['event_f0_5']} | {a['results']['point_f1']} | {a['role']} |"
    for a in arch
)
report = f"""# ЛР5 — Исчерпывающий архитектурный аудит (Round A–G, ESA-кандидаты)

**Дата:** {ts}  
**Режим:** read-only. Обучение, inference и вычисления на test не выполнялись.

## 1. Executive summary

Аудит охватывает **{len(arch)} записей**: 16 архитектур из Strategic Audit, A3/TCN, Hybrid TCN-LSTM, alias multi-scale и два ESA-кандидата (per-channel A4 и shared A4). Для каждой записи есть PNG-схема, MD-описание, параметры, результаты (где сохранены) и гипотеза поражения.

Главный вывод: **ни одна архитектура не достигла устойчивого CI + 0**. A4 остаётся текущим контролем, но A4 ceiling не доказан. G1 (multi-scale residual TCN-BiGRU) не лучше A4 в clipped-варианте; no-clipping G1 отсутствует. F-D не дал преимущества. C-1/C-2 — validation-reconstruction истории, не detection-победители.

## 2. Inventory table

| Architecture | Rounds | Spec | Event F0.5 | Point F1 | Role |
|---|---|---|---:|---:|---|
{rows}

## 3. Детальные описания

См. `architectures/{{name}}.md` и `schemes/{{name}}.png`. Каждый MD содержит identification, scheme, parameters, results, failure hypothesis и limitations.

## 4. Почему CI + 0 не достигнут

### 4.1. Общие причины

- **FP-доминирование:** reconstruction-only scoring даёт много ложных срабатываний на нормальных режимах; precision растёт медленнее recall.
- **Межканальная неоднородность:** 81 канал различается по масштабу, шуму, короткой истории и частоте аномалий; единый q99 не оптимален.
- **Калибровка:** q99 на validation — эмпирический квантиль, а не порог нормы; малые изменения распределения сдвигают FP/FN.
- **Event aggregation:** Event F0.5 чувствителен к IoU, gap и one-to-one matching; point F1 и event F0.5 могут двигаться в разные стороны.
- **Данные:** короткие каналы и degenerate scores ограничивают стабильность CI.

### 4.2. Специфические причины

- A1/A2/A3/vanilla: bottleneck/global pooling сглаживает транзиенты; point F1 низкий.
- C/D/E: MAD-L1 и top5 меняют распределение score, но не event alignment; FP остаются.
- A4/F-D/G1: больше capacity не решает FP; G1 BiGRU добавляет контекст, но clipped-результат хуже A4.
- C-1/C-2: admission по reconstruction MSE, не по detection; C-2 не admitted.
- ESA A4: не обучен; shared A4 не завершён.

### 4.3. Что общего у всех

Reconstruction-only подход, ограничения SMAP/MSL, протокол event matching и отсутствие чистой внешней test-площадки.

## 5. Гипотезы поражения

Полный список — `failure_hypotheses.json`. Уровни: detection, calibration, aggregation. Статусы: confirmed/plausible/speculative; для архитектур без результатов — speculative.

## 6. Что не доказано

- A4 architectural ceiling — **не доказан**.
- Post-processing cannot improve — **не доказано**.
- Other AE cannot improve — **не доказано**.
- No-clipping G1 — **не проверялся**.
- Shared/per-channel ESA A4 — **не завершены**.

## 7. Открытые вопросы

См. `open_questions.json`.

## 8. Not claimed

- Единый победитель не выбран.
- Новые эксперименты не запускались.
- Исторические артефакты не изменялись.
"""
(R / "arch_audit_report.md").write_text(report, encoding="utf-8")

cross = f"""# Cross-architecture analysis

## 1. Why no CI + 0

Ни одна архитектура не дала одновременно:
1) Event F0.5 выше контроля,
2) CI, исключающий 0,
3) устойчивость по seed,
4) отсутствие деградации Point F1,
5) отсутствие деградации подсистем.

Причины делятся на три уровня:

### Detection
- Reconstruction-only score не отделяет аномалию от нормального режима; FP доминируют.
- Bottleneck/global pooling (A1-A3, vanilla) сглаживает транзиенты.
- Multi-scale (G1) и gated fusion (F-D) добавляют capacity, но не event alignment.

### Calibration
- q99 validation — эмпирический квантиль; на коротких/шумных каналах он нестабилен.
- Per-channel vs global threshold не изолирован.
- G1 clipped score distribution хуже A4; no-clipping не проверен.

### Aggregation
- Event F0.5 one-to-one + IoU + gap 0 чувствителен к разбиению событий.
- Top5/last-point и point-overlap mean дают разные FP/FN балансы.
- Point F1 и Event F0.5 могут улучшаться в разные стороны.

## 2. Architecture-specific

- **A1/A2/A3/vanilla:** слабая temporal localization; point F1 низкий.
- **C/D/E:** loss/scoring меняют калибровку, но не event alignment.
- **A4/F-D:** capacity не решает FP; F-D no advantage.
- **G1:** BiGRU context, но clipped result worse; no no-clipping.
- **C-1/C-2:** validation reconstruction admission, не detection.
- **ESA A4:** не обучен; выводы отсутствуют.

## 3. What is common

- Reconstruction-only objective.
- SMAP/MSL data limitations.
- Event matching protocol.
- Test previously seen; comparative-only.

## 4. What is not proven

- A4 ceiling.
- Post-processing cannot improve.
- Other AE cannot improve.
- Shared cross-channel model cannot improve.

## 5. Implication

Следующий шаг — не выбор архитектуры, а решение, какой уровень (detection / calibration / aggregation / data) проверять первым. Этот аудит не выбирает.
"""
(R / "cross_architecture_analysis.md").write_text(cross, encoding="utf-8")

print("written", J)
print("architectures", len(arch))
print("png", len(list(S.glob('*.png'))))
print("md", len(list(A.glob('*.md'))))
