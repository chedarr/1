from __future__ import annotations

"""Stage R - AE regularization batch (R0..R4 x seeds 42/123/456).

CPU only, deterministic, torch threads 1. Train/validation normal only.
Holdout rows are filtered out during chunked reading and never retained.
No anomaly metrics are computed. No Stage E.
"""

import csv
import hashlib
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "raw"
BASE = ROOT / "json" / "opssat_ad_ae_improvement"
RER = ROOT / "json" / "opssat_ad_ae_improvement_rerun" / "stage_c_rerun"
OUT = ROOT / "json" / "opssat_ad_ae_regularization"
REP = ROOT / "reports" / "opssat_ad_ae_regularization"

FEATURES = ["mean", "var", "std", "len", "duration", "len_weighted", "gaps_squared",
            "n_peaks", "smooth10_n_peaks", "smooth20_n_peaks", "var_div_duration",
            "var_div_len", "diff_peaks", "diff2_peaks", "diff_var", "diff2_var",
            "kurtosis", "skew"]
SEEDS = [42, 123, 456]
MAX_EPOCHS = 500
PATIENCE = 20
BATCH_SIZE = 64
LR = 1e-3
ARCH = "18-20-12-20-18"

CONFIGS = [
    {"config_id": "R0", "dropout": 0.00, "weight_decay": 0.0},
    {"config_id": "R1", "dropout": 0.05, "weight_decay": 0.0},
    {"config_id": "R2", "dropout": 0.10, "weight_decay": 0.0},
    {"config_id": "R3", "dropout": 0.00, "weight_decay": 1e-5},
    {"config_id": "R4", "dropout": 0.05, "weight_decay": 1e-5},
]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def canonical_json_bytes(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def id_sha(ids) -> str:
    return sha256_bytes("\n".join(str(int(x)) for x in sorted(ids)).encode("utf-8"))


def tensor_sha(sd) -> str:
    items = []
    for name in sorted(sd):
        t = sd[name].detach().cpu().contiguous()
        items.append({"name": name, "dtype": str(t.dtype), "shape": list(t.shape),
                      "bytes_hex": t.numpy().tobytes().hex()})
    return sha256_bytes(canonical_json_bytes(items))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


class AE(nn.Module):
    """AE-B3 topology with dropout after each 20-unit hidden ReLU only."""

    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(18, 20), nn.ReLU(),
                                     nn.Linear(20, 12), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(12, 20), nn.ReLU(),
                                     nn.Linear(20, 18))
        self.enc_dropout = nn.Dropout(dropout)
        self.dec_dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.enc_dropout(torch.relu(self.encoder[0](x)))       # after encoder ReLU(20)
        z = torch.relu(self.encoder[2](h))                          # latent, no dropout
        d = self.dec_dropout(torch.relu(self.decoder[0](z)))        # after decoder ReLU(20)
        return self.decoder[2](d)                                   # output, no dropout


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_inputs():
    contract = json.loads((BASE / "contracts/stage_b/stage_b_contract.json").read_text(encoding="utf-8"))
    train_ids = sorted(int(x) for x in contract["population"]["train_normal_segment_ids"])
    val_ids = sorted(int(x) for x in contract["population"]["validation_normal_segment_ids"])
    if len(train_ids) != 1014 or len(val_ids) != 240:
        raise SystemExit("population count mismatch")
    allowed = set(train_ids) | set(val_ids)

    kept = []
    for ch in pd.read_csv(DATA / "dataset.csv", usecols=["segment"] + FEATURES, chunksize=256):
        m = ch["segment"].isin(allowed)
        if m.any():
            kept.append(ch.loc[m])
    df = pd.concat(kept, ignore_index=True)
    if len(df) != 1254:
        raise SystemExit(f"unexpected retained rows: {len(df)} (holdout must be filtered out)")
    df = df.set_index("segment")
    if len(set(df.index)) != 1254:
        raise SystemExit("duplicate segment rows")
    X_train = df.loc[train_ids, FEATURES].to_numpy(dtype=np.float64)
    X_val = df.loc[val_ids, FEATURES].to_numpy(dtype=np.float64)
    if X_train.shape != (1014, 18) or X_val.shape != (240, 18):
        raise SystemExit("subset shape mismatch")

    scaler = joblib.load(RER / "preprocessing" / "scaler.joblib")
    if int(scaler.n_samples_seen_) != 1014 or scaler.mean_.shape != (18,):
        raise SystemExit("unexpected scaler fit")
    scaler_params = json.loads((RER / "preprocessing" / "scaler_parameters.json").read_text(encoding="utf-8"))
    scaler_sha = sha256_bytes(canonical_json_bytes(scaler_params))
    recorded = json.loads((RER / "preprocessing" / "scaler_sha256.json").read_text(encoding="utf-8"))
    if scaler_sha != recorded["canonical_parameters_sha256"]:
        raise SystemExit("scaler canonical SHA mismatch")

    Xtr = scaler.transform(X_train).astype(np.float32)
    Xva = scaler.transform(X_val).astype(np.float32)
    return contract, train_ids, val_ids, Xtr, Xva, scaler_sha, scaler_params


def train_one(cfg: dict, seed: int, xtr: torch.Tensor, xva: torch.Tensor,
              train_sha: str, val_sha: str, run_dir: Path, scaler_sha: str) -> dict:
    seed_all(seed)
    model = AE(cfg["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=cfg["weight_decay"])
    loss_fn = nn.MSELoss()
    n = len(xtr)
    best_state = None
    best_epoch = -1
    best_val = math.inf
    bad = 0
    history = []
    t0 = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        g = torch.Generator().manual_seed(seed * 1000 + epoch)
        perm = torch.randperm(n, generator=g)
        total = 0.0
        for start in range(0, n, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            xb = xtr[idx]
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, xb)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)
        train_loss = total / n

        model.eval()
        with torch.no_grad():
            rec = model(xva)
            val_mse = float(torch.mean((rec - xva) ** 2).item())

        improved = val_mse < best_val
        if improved:
            best_val = val_mse
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        history.append({
            "epoch": epoch, "train_loss": train_loss, "validation_mse": val_mse,
            "learning_rate": LR, "best": improved, "early_stop_counter": bad,
            "elapsed_s": round(time.time() - t0, 6),
        })
        if bad >= PATIENCE:
            break

    if best_state is None:
        raise SystemExit("no best state")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        rec = model(xva)
        scores = torch.mean((rec - xva) ** 2, dim=1).cpu().numpy().astype(np.float64)
    recomputed_val = float(np.mean(scores))
    if not math.isclose(recomputed_val, best_val, rel_tol=1e-6, abs_tol=1e-9):
        raise SystemExit(f"recomputed validation MSE mismatch: {recomputed_val} vs {best_val}")

    epochs_run = len(history)
    early_stopped = epochs_run < MAX_EPOCHS
    config = {
        "artifact": "stage_r_run_config",
        "stage": "R",
        "config_id": cfg["config_id"],
        "seed": seed,
        "architecture": ARCH,
        "layers": [18, 20, 12, 20, 18],
        "hidden_activation": "relu",
        "output_activation": "linear",
        "loss": "mse",
        "optimizer": "adam",
        "learning_rate": LR,
        "weight_decay": cfg["weight_decay"],
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "early_stopping": {"monitor": "normal_validation_reconstruction_mse",
                           "patience": PATIENCE, "restore_best": True},
        "dropout": cfg["dropout"],
        "dropout_placement": ["after_encoder_hidden_relu_20", "after_decoder_hidden_relu_20"],
        "dropout_not_at": ["input", "latent", "output"],
        "device": "cpu",
        "deterministic_algorithms": True,
        "torch_num_threads": 1,
        "torch_num_interop_threads": 1,
        "train_rows": int(len(xtr)),
        "validation_rows": int(len(xva)),
        "train_subset_sha256": train_sha,
        "validation_subset_sha256": val_sha,
        "feature_count": 18,
        "feature_order": FEATURES,
        "scaler_fit_scope": "train_only",
        "scaler_n_samples_seen": 1014,
        "scaler_canonical_sha256": scaler_sha,
        "holdout_used": False,
        "anomaly_labels_used": False,
        "torch_version": torch.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    ckpt = {
        "state_dict": best_state,
        "config": config,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_validation_mse": best_val,
        "architecture": ARCH,
        "feature_order": FEATURES,
        "train_subset_sha256": train_sha,
        "validation_subset_sha256": val_sha,
        "torch_version": torch.__version__,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "checkpoint.pt"
    torch.save(ckpt, ckpt_path)
    ckpt_file_sha = sha256_file(ckpt_path)
    ckpt_tensor_sha = tensor_sha(best_state)

    # reload verification
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model2 = AE(cfg["dropout"])
    model2.load_state_dict(loaded["state_dict"])
    model2.eval()
    with torch.no_grad():
        out1 = model(xva)
        out2 = model2(xva)
    all_tensors_equal = all(torch.equal(loaded["state_dict"][k], best_state[k]) for k in best_state)
    outputs_equal = torch.equal(out1, out2)

    log = {
        "artifact": "stage_r_training_log",
        "config_id": cfg["config_id"],
        "seed": seed,
        "epochs": history,
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "best_validation_mse": best_val,
        "best_validation_mse_recomputed_from_scores": recomputed_val,
        "final_epoch": history[-1]["epoch"],
        "early_stopped": early_stopped,
        "max_epochs_reached": not early_stopped,
        "patience": PATIENCE,
        "restored_best": True,
        "monitor": "normal_validation_reconstruction_mse",
        "elapsed_s": round(time.time() - t0, 6),
    }

    metrics = {
        "artifact": "stage_r_best_metrics",
        "stage": "R",
        "config_id": cfg["config_id"],
        "seed": seed,
        "dropout": cfg["dropout"],
        "weight_decay": cfg["weight_decay"],
        "architecture": ARCH,
        "best_epoch": best_epoch,
        "best_validation_mse": best_val,
        "best_validation_mse_recomputed_from_scores": recomputed_val,
        "epochs_run": epochs_run,
        "early_stopped": early_stopped,
        "max_epochs_reached": not early_stopped,
        "best_train_loss": history[best_epoch - 1]["train_loss"],
        "validation_score_stats": {
            "mean": float(np.mean(scores)),
            "std_ddof0": float(np.std(scores, ddof=0)),
            "median": float(np.median(scores)),
            "min": float(np.min(scores)),
            "max": float(np.max(scores)),
            "finite_count": int(np.isfinite(scores).sum()),
            "count": int(len(scores)),
        },
        "checkpoint_file_sha256": ckpt_file_sha,
        "canonical_state_dict_sha256": ckpt_tensor_sha,
        "tensor_count": len(best_state),
        "names": sorted(best_state.keys()),
        "reload_verified": bool(all_tensors_equal and outputs_equal),
        "all_tensors_equal": bool(all_tensors_equal),
        "validation_outputs_equal": bool(outputs_equal),
        "uses_anomaly_labels": False,
        "uses_holdout": False,
        "anomaly_metrics_computed": False,
    }

    config["scaler_canonical_sha256"] = scaler_sha
    return {
        "config": config, "log": log, "metrics": metrics,
        "checkpoint_file_sha256": ckpt_file_sha,
        "canonical_state_dict_sha256": ckpt_tensor_sha,
    }


def main() -> None:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True)

    contract, train_ids, val_ids, Xtr, Xva, scaler_sha, scaler_params = load_inputs()
    train_sha = id_sha(train_ids)
    val_sha = id_sha(val_ids)
    xtr = torch.from_numpy(Xtr)
    xva = torch.from_numpy(Xva)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)

    results = []
    for cfg in CONFIGS:
        for seed in SEEDS:
            run_id = f"{cfg['config_id']}_{seed}"
            run_dir = OUT / "runs" / run_id
            print(f"[stage-r] training {run_id} dropout={cfg['dropout']} wd={cfg['weight_decay']}", flush=True)
            r = train_one(cfg, seed, xtr, xva, train_sha, val_sha, run_dir, scaler_sha)
            write_json(run_dir / "config.json", r["config"])
            write_json(run_dir / "training_log.json", r["log"])
            write_json(run_dir / "weights_sha256.json", {
                "artifact": "stage_r_weights_sha256",
                "config_id": cfg["config_id"],
                "seed": seed,
                "architecture": ARCH,
                "best_epoch": r["metrics"]["best_epoch"],
                "best_validation_mse": r["metrics"]["best_validation_mse"],
                "checkpoint_file_sha256": r["checkpoint_file_sha256"],
                "canonical_state_dict_sha256": r["canonical_state_dict_sha256"],
                "tensor_count": r["metrics"]["tensor_count"],
                "names": sorted(r["metrics"].get("names", [])) or None,
                "serialization": "canonical_T21_all_state_dict_including_buffers",
            })
            write_json(run_dir / "best_metrics.json", r["metrics"])
            results.append(r)
            print(f"[stage-r]   best_epoch={r['metrics']['best_epoch']} "
                  f"best_val_mse={r['metrics']['best_validation_mse']!r} "
                  f"early_stopped={r['metrics']['early_stopped']}", flush=True)

    # Aggregate per config
    by_config = {}
    for cfg in CONFIGS:
        runs = [r for r in results if r["metrics"]["config_id"] == cfg["config_id"]]
        vals = np.array([r["metrics"]["best_validation_mse"] for r in runs], dtype=np.float64)
        epochs = np.array([r["metrics"]["best_epoch"] for r in runs], dtype=np.float64)
        reached = np.array([1.0 if r["metrics"]["max_epochs_reached"] else 0.0 for r in runs])
        by_config[cfg["config_id"]] = {
            "config_id": cfg["config_id"],
            "dropout": cfg["dropout"],
            "weight_decay": cfg["weight_decay"],
            "n_runs": len(runs),
            "seeds": [r["metrics"]["seed"] for r in runs],
            "best_validation_mse": {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=0)),
                "std_ddof1": float(np.std(vals, ddof=1)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "median": float(np.median(vals)),
            },
            "mean_best_epoch": float(np.mean(epochs)),
            "share_max_epochs_reached": float(np.mean(reached)),
            "runs": [{
                "seed": r["metrics"]["seed"],
                "best_validation_mse": r["metrics"]["best_validation_mse"],
                "best_epoch": r["metrics"]["best_epoch"],
                "epochs_run": r["metrics"]["epochs_run"],
                "early_stopped": r["metrics"]["early_stopped"],
                "max_epochs_reached": r["metrics"]["max_epochs_reached"],
                "checkpoint_file_sha256": r["checkpoint_file_sha256"],
                "canonical_state_dict_sha256": r["canonical_state_dict_sha256"],
            } for r in sorted(runs, key=lambda x: x["metrics"]["seed"])],
        }

    best_cfg = min(by_config, key=lambda c: by_config[c]["best_validation_mse"]["mean"])
    best_mean = by_config[best_cfg]["best_validation_mse"]["mean"]
    tie_group = [c for c in by_config
                 if (by_config[c]["best_validation_mse"]["mean"] - best_mean) / best_mean < 0.01]
    if len(tie_group) > 1:
        selected = min(tie_group, key=lambda c: (
            by_config[c]["best_validation_mse"]["std"],
            by_config[c]["dropout"],
            by_config[c]["weight_decay"],
            by_config[c]["best_validation_mse"]["mean"],
            c,
        ))
        tie_break_applied = True
    else:
        selected = best_cfg
        tie_break_applied = False

    ranking = sorted(by_config, key=lambda c: by_config[c]["best_validation_mse"]["mean"])
    aggregate = {
        "artifact": "stage_r_aggregate_comparison",
        "stage": "R",
        "metric": "normal_validation_reconstruction_mse",
        "selection_metric": "lowest_mean_best_validation_mse",
        "selection_rule": ("lowest mean validation MSE; if mean difference <1% relative to best, "
                           "prefer lower variance, then less regularization "
                           "(lower dropout, then lower weight decay)"),
        "seeds": SEEDS,
        "run_count": len(results),
        "configs": by_config,
        "ranking_by_mean_validation_mse": ranking,
        "lowest_mean_config": best_cfg,
        "tie_group_within_1pct": tie_group,
        "tie_break_applied": tie_break_applied,
        "selected_configuration": selected,
        "selected_config_details": {
            "dropout": by_config[selected]["dropout"],
            "weight_decay": by_config[selected]["weight_decay"],
            "mean_best_validation_mse": by_config[selected]["best_validation_mse"]["mean"],
            "std_best_validation_mse": by_config[selected]["best_validation_mse"]["std"],
            "mean_best_epoch": by_config[selected]["mean_best_epoch"],
            "share_max_epochs_reached": by_config[selected]["share_max_epochs_reached"],
        },
        "selection_rationale": (
            f"{selected} selected. Lowest mean validation MSE: {best_cfg} "
            f"({best_mean:.12f}). "
            + (f"Within-1% tie group {tie_group}; lower variance then less regularization applied."
               if tie_break_applied else
               "No within-1% tie required tie-breaking.")
        ),
        "anomaly_metrics_used": False,
        "holdout_used": False,
        "labels_used": False,
    }
    write_json(OUT / "aggregate_comparison.json", aggregate)

    status = "pass" if (len(results) == 15 and all(
        r["metrics"]["reload_verified"] and np.isfinite(r["metrics"]["best_validation_mse"])
        for r in results)) else "fail"

    summary = {
        "artifact": "stage_r_summary",
        "stage": "R",
        "stage_r_status": status,
        "run_type": "regularization_batch",
        "configs": [c["config_id"] for c in CONFIGS],
        "seeds": SEEDS,
        "run_count": len(results),
        "expected_run_count": 15,
        "train_normal_count": 1014,
        "validation_normal_count": 240,
        "holdout_rows_retained": 0,
        "features": 18,
        "scaler_source": str(RER / "preprocessing" / "scaler.joblib"),
        "scaler_canonical_sha256": scaler_sha,
        "scaler_refit": False,
        "architecture": ARCH,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "selected_configuration": selected,
        "selected_config_details": aggregate["selected_config_details"],
        "selection_rationale": aggregate["selection_rationale"],
        "anomaly_metrics_used": False,
        "holdout_features_read": False,
        "holdout_labels_read": False,
        "holdout_inference_executed": False,
        "holdout_evaluation_executed": False,
        "stage_e_started": False,
        "historical_artifacts_modified": False,
        "artifacts_root": str(OUT),
    }
    write_json(OUT / "stage_r_summary.json", summary)

    # Report
    lines = [
        "# Stage R - AE Regularization Batch",
        "",
        f"**Status:** `{status}`  ",
        "**Runs:** 5 configurations x 3 seeds = 15  ",
        "**Metric:** normal-validation reconstruction MSE (no anomaly metrics)  ",
        "**Holdout:** not read, not retained, no inference/evaluation  ",
        "",
        "## 5 x 3 results (best validation MSE)",
        "",
        "| Config | Dropout | Weight decay | Seed 42 | Seed 123 | Seed 456 | Mean | Std | Min | Max | Median | Mean best epoch | Max-epoch share |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cfg in CONFIGS:
        c = by_config[cfg["config_id"]]
        run_map = {r["seed"]: r["best_validation_mse"] for r in c["runs"]}
        b = c["best_validation_mse"]
        lines.append(
            f"| {cfg['config_id']} | {cfg['dropout']:.2f} | {cfg['weight_decay']:g} | "
            f"{run_map[42]:.9f} | {run_map[123]:.9f} | {run_map[456]:.9f} | "
            f"{b['mean']:.9f} | {b['std']:.9f} | {b['min']:.9f} | {b['max']:.9f} | "
            f"{b['median']:.9f} | {c['mean_best_epoch']:.1f} | {c['share_max_epochs_reached']:.2f} |"
        )
    lines += [
        "",
        "## Selection",
        "",
        f"- Lowest mean validation MSE: **{best_cfg}** ({best_mean:.12f}).",
        f"- Within-1% tie group: `{tie_group}`.",
        f"- Tie-break applied: **{tie_break_applied}** (lower variance, then less regularization).",
        f"- **Selected configuration: `{selected}`** "
        f"(dropout {by_config[selected]['dropout']:.2f}, "
        f"weight decay {by_config[selected]['weight_decay']:g}).",
        "",
        "## Training protocol",
        "",
        f"AE `{ARCH}`, ReLU hidden, Linear output, MSE, Adam lr {LR:g}, batch {BATCH_SIZE}, "
        f"max {MAX_EPOCHS} epochs, early stopping patience {PATIENCE} on normal validation MSE, "
        "restore best, save best checkpoint only. CPU, deterministic, torch threads 1. "
        "Dropout only after encoder hidden ReLU(20) and decoder hidden ReLU(20).",
        "",
        "## Isolation",
        "",
        "Train 1,014 / validation 240 normal segments only. Scaler loaded from Stage C-Rerun "
        "and not refit. Holdout features/labels were not read; no holdout inference or evaluation. "
        "Stage E was not started.",
    ]
    (REP / "regularization_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("[stage-r] status", status, "selected", selected)
    for cfg in CONFIGS:
        b = by_config[cfg["config_id"]]["best_validation_mse"]
        print(f"[stage-r] {cfg['config_id']} mean={b['mean']!r} std={b['std']!r} "
              f"min={b['min']!r} max={b['max']!r} median={b['median']!r}")


if __name__ == "__main__":
    main()
