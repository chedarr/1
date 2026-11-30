from __future__ import annotations

"""Stage R freeze + final audit.

Freezes the winning configuration (seed 42 representative) into
json/opssat_ad_ae_final_freeze and audits Stage D frozen artifacts, the 15-run
aggregate, and the new freeze. Validation-only; no holdout access; no Stage E.
"""

import csv
import hashlib
import json
import math
import os
import shutil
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
STAGE_D = ROOT / "json" / "opssat_ad_ae_improvement_stage_d_rerun"
OUT = ROOT / "json" / "opssat_ad_ae_regularization"
FREEZE = ROOT / "json" / "opssat_ad_ae_final_freeze"
AUDIT = ROOT / "json" / "opssat_ad_ae_final_audit"
REP = ROOT / "reports" / "opssat_ad_ae_final_freeze"

FEATURES = ["mean", "var", "std", "len", "duration", "len_weighted", "gaps_squared",
            "n_peaks", "smooth10_n_peaks", "smooth20_n_peaks", "var_div_duration",
            "var_div_len", "diff_peaks", "diff2_peaks", "diff_var", "diff2_var",
            "kurtosis", "skew"]
SEEDS = [42, 123, 456]
ARCH = "18-20-12-20-18"
CONFIG_ORDER = ["R0", "R1", "R2", "R3", "R4"]

STAGE_B_CONTRACT_SHA = "08aeb10063ba22277f6cf563bc8a1b5b1e7ea4da115ff69ed138f1a18535776c"
SPLIT_DESIGN_SHA = "bba3b2a6a722e46abb4cf5499d5eb9916bf17a4b1eb049856606f4ac92ddfb70"
DATA_AUDIT_SHA = "8495a337cbb8aaa03403490e81c3edf34f4ff238fa39d8338ee7257ae032a50a"
AE_B3_CHECKPOINT_SHA = "fe7f050bf606af811b6f83806774752414f0556e00257789552726b59ebaefc9"
AE_B3_CANONICAL_SHA = "516729a0de24bf3d86b05a8ff000420f1a663e674886f4cadea3b42c6a139c91"
SCALER_JOBLIB_SHA = "791a6e4a5992bbc880b3d781cd70f61f8932cd56730f14efb2d4413c2eed7c6d"
SCALER_CANONICAL_SHA = "bbf9a951d446903a82e5571bba4c7f17b37e3dffef6c6316f01e7e164148cd60"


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


def scores_sha(scores: np.ndarray, n: int = 240) -> str:
    payload = (f"dtype=float64;shape={n};order=validation_subset_segment_id_order;endian=little\n").encode()
    return sha256_bytes(payload + scores.astype("<f8").tobytes())


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


class AE(nn.Module):
    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(18, 20), nn.ReLU(),
                                     nn.Linear(20, 12), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(12, 20), nn.ReLU(),
                                     nn.Linear(20, 18))
        self.enc_dropout = nn.Dropout(dropout)
        self.dec_dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.enc_dropout(torch.relu(self.encoder[0](x)))
        z = torch.relu(self.encoder[2](h))
        d = self.dec_dropout(torch.relu(self.decoder[0](z)))
        return self.decoder[2](d)


def load_validation_features(val_ids):
    allowed = set(int(x) for x in val_ids)
    kept = []
    for ch in pd.read_csv(DATA / "dataset.csv", usecols=["segment"] + FEATURES, chunksize=256):
        m = ch["segment"].isin(allowed)
        if m.any():
            kept.append(ch.loc[m])
    df = pd.concat(kept, ignore_index=True).set_index("segment")
    if len(df) != len(val_ids):
        raise SystemExit("validation row count mismatch")
    return df.loc[list(val_ids), FEATURES].to_numpy(dtype=np.float64)


def compute_scores(ckpt_path: Path, scaler, X_val, dropout: float) -> np.ndarray:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = AE(dropout)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    Xva = torch.from_numpy(scaler.transform(X_val).astype(np.float32))
    with torch.no_grad():
        rec = model(Xva)
        return torch.mean((rec - Xva) ** 2, dim=1).cpu().numpy().astype(np.float64)


def recompute_selection(agg: dict) -> str:
    cfg = agg["configs"]
    best = min(cfg, key=lambda c: cfg[c]["best_validation_mse"]["mean"])
    best_mean = cfg[best]["best_validation_mse"]["mean"]
    tie = [c for c in cfg if (cfg[c]["best_validation_mse"]["mean"] - best_mean) / best_mean < 0.01]
    if len(tie) > 1:
        return min(tie, key=lambda c: (cfg[c]["best_validation_mse"]["std"],
                                       cfg[c]["dropout"], cfg[c]["weight_decay"],
                                       cfg[c]["best_validation_mse"]["mean"], c))
    return best


def main() -> None:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True)

    agg = json.loads((OUT / "aggregate_comparison.json").read_text(encoding="utf-8"))
    summary_r = json.loads((OUT / "stage_r_summary.json").read_text(encoding="utf-8"))
    contract = json.loads((BASE / "contracts/stage_b/stage_b_contract.json").read_text(encoding="utf-8"))
    train_ids = sorted(int(x) for x in contract["population"]["train_normal_segment_ids"])
    val_ids = sorted(int(x) for x in contract["population"]["validation_normal_segment_ids"])
    selected = agg["selected_configuration"]
    if selected != recompute_selection(agg):
        raise SystemExit("aggregate selection is not reproducible")

    run_id = f"{selected}_42"
    run_dir = OUT / "runs" / run_id
    run_cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    run_metrics = json.loads((run_dir / "best_metrics.json").read_text(encoding="utf-8"))
    dropout = float(run_cfg["dropout"])
    weight_decay = float(run_cfg["weight_decay"])

    # ---------------------------------------------------------------- freeze
    FREEZE.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)

    src_ckpt = run_dir / "checkpoint.pt"
    dst_ckpt = FREEZE / "selected_checkpoint.pt"
    shutil.copyfile(src_ckpt, dst_ckpt)

    src_scaler = RER / "preprocessing" / "scaler.joblib"
    dst_scaler = FREEZE / "scaler.joblib"
    shutil.copyfile(src_scaler, dst_scaler)

    src_scaler_params = RER / "preprocessing" / "scaler_parameters.json"
    dst_scaler_params = FREEZE / "scaler_parameters.json"
    shutil.copyfile(src_scaler_params, dst_scaler_params)

    scaler = joblib.load(dst_scaler)
    scaler_params = json.loads(dst_scaler_params.read_text(encoding="utf-8"))
    scaler_canonical = sha256_bytes(canonical_json_bytes(scaler_params))
    if scaler_canonical != SCALER_CANONICAL_SHA:
        raise SystemExit("frozen scaler canonical SHA mismatch")

    ckpt = torch.load(dst_ckpt, map_location="cpu", weights_only=False)
    canonical = tensor_sha(ckpt["state_dict"])
    if canonical != run_metrics["canonical_state_dict_sha256"]:
        raise SystemExit("frozen checkpoint canonical SHA mismatch")

    X_val = load_validation_features(val_ids)
    scores = compute_scores(dst_ckpt, scaler, X_val, dropout)
    if len(scores) != 240 or not np.isfinite(scores).all():
        raise SystemExit("bad validation scores")

    np.save(FREEZE / "validation_scores.npy", scores)
    with open(FREEZE / "validation_scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["segment_id", "score"])
        for sid, s in zip(val_ids, scores):
            w.writerow([sid, repr(float(s))])
    ssha = scores_sha(scores)
    val_order_sha = id_sha(val_ids)

    threshold = float(np.quantile(scores, 0.99, method="linear"))
    threshold_obj = {
        "artifact": "final_freeze_threshold",
        "value": threshold,
        "rule": "quantile",
        "q": 0.99,
        "quantile_method": "linear",
        "source": "normal_validation_scores",
        "decision_rule": "score > threshold",
        "comparison": "strict_greater_than",
        "sample_count": 240,
        "validation_scores_sha256": ssha,
        "segment_order_sha256": val_order_sha,
        "uses_labels": False,
        "uses_holdout": False,
        "uses_anomaly_metrics": False,
        "frozen": True,
        "new_threshold_for_new_model": True,
        "ensemble": False,
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores, ddof=0)),
        "median": float(np.median(scores)),
        "p95": float(np.quantile(scores, 0.95, method="linear")),
        "p99": float(np.quantile(scores, 0.99, method="linear")),
        "max": float(np.max(scores)),
        "above_threshold_count": int((scores > threshold).sum()),
        "equal_threshold_count": int((scores == threshold).sum()),
    }
    write_json(FREEZE / "threshold.json", threshold_obj)

    selected_obj = {
        "artifact": "selected_configuration",
        "stage": "R",
        "selected_configuration": selected,
        "seed_representative": 42,
        "dropout": dropout,
        "weight_decay": weight_decay,
        "architecture": ARCH,
        "layers": [18, 20, 12, 20, 18],
        "loss": "mse",
        "optimizer": "adam",
        "learning_rate": run_cfg["learning_rate"],
        "batch_size": run_cfg["batch_size"],
        "max_epochs": run_cfg["max_epochs"],
        "patience": run_cfg["early_stopping"]["patience"],
        "dropout_placement": run_cfg["dropout_placement"],
        "best_epoch": run_metrics["best_epoch"],
        "best_validation_mse": run_metrics["best_validation_mse"],
        "epochs_run": run_metrics["epochs_run"],
        "early_stopped": run_metrics["early_stopped"],
        "max_epochs_reached": run_metrics["max_epochs_reached"],
        "selection_metric": "lowest_mean_best_validation_mse",
        "selection_rule": agg["selection_rule"],
        "selection_rationale": agg["selection_rationale"],
        "aggregate_stats": agg["configs"][selected],
        "source_run": str(run_dir),
        "anomaly_metrics_used": False,
        "holdout_used": False,
        "frozen_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(FREEZE / "selected_configuration.json", selected_obj)

    # reload + bitwise verification
    loaded = torch.load(dst_ckpt, map_location="cpu", weights_only=False)
    model = AE(dropout)
    model.load_state_dict(loaded["state_dict"])
    model.eval()
    scores2 = compute_scores(dst_ckpt, scaler, X_val, dropout)
    scores_reload_equal = np.array_equal(scores, scores2)
    tensors_equal = all(torch.equal(loaded["state_dict"][k], ckpt["state_dict"][k])
                        for k in ckpt["state_dict"])
    scaler2 = joblib.load(dst_scaler)
    scaler_reload_equal = (np.array_equal(scaler2.mean_, scaler.mean_)
                           and np.array_equal(scaler2.scale_, scaler.scale_)
                           and np.array_equal(scaler2.var_, scaler.var_)
                           and int(scaler2.n_samples_seen_) == 1014)
    threshold_recomputed = float(np.quantile(np.load(FREEZE / "validation_scores.npy"), 0.99, method="linear"))
    threshold_match = threshold_recomputed == threshold
    mean_match = math.isclose(float(np.mean(scores)), float(ckpt["best_validation_mse"]),
                              rel_tol=1e-6, abs_tol=1e-9)

    reproducibility = {
        "artifact": "final_freeze_reproducibility_manifest",
        "stage": "R-final-freeze",
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": os.sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "device": "cpu",
            "deterministic_algorithms": True,
            "torch_num_threads": 1,
            "torch_num_interop_threads": 1,
            "seeds": SEEDS,
        },
        "source_data_sha256": {
            "dataset.csv": sha256_file(DATA / "dataset.csv"),
            "segments.csv": sha256_file(DATA / "segments.csv"),
        },
        "stage_b_contract_sha256": sha256_file(BASE / "contracts/stage_b/stage_b_contract.json"),
        "stage_a_split_sha256": sha256_file(BASE / "split" / "split_design.json"),
        "stage_d_freeze_manifest_sha256": sha256_file(STAGE_D / "freeze" / "freeze_manifest.json"),
        "stage_r_aggregate_sha256": sha256_file(OUT / "aggregate_comparison.json"),
        "train_subset_sha256": id_sha(train_ids),
        "validation_subset_sha256": id_sha(val_ids),
        "feature_count": 18,
        "feature_order": FEATURES,
        "feature_order_sha256": sha256_bytes("\n".join(FEATURES).encode()),
        "scaler_source": str(src_scaler),
        "scaler_joblib_sha256": sha256_file(dst_scaler),
        "scaler_canonical_sha256": scaler_canonical,
        "scaler_fit_scope": "train_only",
        "scaler_refit": False,
        "checkpoint_source": str(src_ckpt),
        "checkpoint_file_sha256": sha256_file(dst_ckpt),
        "checkpoint_canonical_state_dict_sha256": canonical,
        "training_config": {
            "architecture": ARCH, "loss": "mse", "optimizer": "adam",
            "learning_rate": run_cfg["learning_rate"], "batch_size": run_cfg["batch_size"],
            "max_epochs": run_cfg["max_epochs"], "patience": run_cfg["early_stopping"]["patience"],
            "dropout": dropout, "weight_decay": weight_decay, "seed": 42,
        },
        "best_epoch": run_metrics["best_epoch"],
        "best_validation_mse": run_metrics["best_validation_mse"],
        "validation_scores_sha256": ssha,
        "threshold": threshold,
        "decision_rule": "score > threshold",
        "uses_labels": False,
        "uses_holdout": False,
        "anomaly_metrics_used": False,
        "ensemble": False,
        "threshold_change_after_holdout": False,
        "holdout_features_read": False,
        "holdout_labels_read": False,
        "holdout_inference_executed": False,
        "holdout_evaluation_executed": False,
        "stage_e_started": False,
        "comparable_to_lab5": False,
    }
    write_json(FREEZE / "reproducibility_manifest.json", reproducibility)

    frozen_manifest = {
        "artifact": "final_freeze_manifest",
        "stage": "R-final-freeze",
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "selected_configuration": selected,
        "seed_representative": 42,
        "files": {
            "selected_checkpoint.pt": {
                "source": str(src_ckpt),
                "source_sha256": sha256_file(src_ckpt),
                "copy_sha256": sha256_file(dst_ckpt),
                "match": sha256_file(src_ckpt) == sha256_file(dst_ckpt),
                "canonical_state_dict_sha256": canonical,
                "architecture": ckpt["architecture"],
                "best_epoch": ckpt["best_epoch"],
                "best_validation_mse": ckpt["best_validation_mse"],
                "tensor_count": len(ckpt["state_dict"]),
            },
            "scaler.joblib": {
                "source": str(src_scaler),
                "source_sha256": sha256_file(src_scaler),
                "copy_sha256": sha256_file(dst_scaler),
                "match": sha256_file(src_scaler) == sha256_file(dst_scaler),
                "canonical_parameters_sha256": scaler_canonical,
            },
            "scaler_parameters.json": {
                "source": str(src_scaler_params),
                "source_sha256": sha256_file(src_scaler_params),
                "copy_sha256": sha256_file(dst_scaler_params),
                "match": sha256_file(src_scaler_params) == sha256_file(dst_scaler_params),
                "canonical_parameters_sha256": scaler_canonical,
            },
            "validation_scores.npy": {
                "sha256": sha256_file(FREEZE / "validation_scores.npy"),
                "canonical_scores_sha256": ssha,
                "sample_count": 240,
                "order": "validation_subset_segment_id_order",
                "segment_order_sha256": val_order_sha,
            },
            "validation_scores.csv": {
                "sha256": sha256_file(FREEZE / "validation_scores.csv"),
                "sample_count": 240,
            },
            "threshold.json": {
                "sha256": sha256_file(FREEZE / "threshold.json"),
                "value": threshold,
                "rule": "q0.99_linear_normal_validation",
                "decision_rule": "score > threshold",
            },
            "selected_configuration.json": {
                "sha256": sha256_file(FREEZE / "selected_configuration.json"),
            },
            "reproducibility_manifest.json": {
                "sha256": sha256_file(FREEZE / "reproducibility_manifest.json"),
            },
        },
        "verification": {
            "checkpoint_reload_tensors_equal": bool(tensors_equal),
            "scores_reload_equal": bool(scores_reload_equal),
            "scaler_reload_equal": bool(scaler_reload_equal),
            "threshold_recomputed_match": bool(threshold_match),
            "mean_scores_matches_best_validation_mse": bool(mean_match),
            "checkpoint_sha_match": sha256_file(src_ckpt) == sha256_file(dst_ckpt),
            "scaler_sha_match": sha256_file(src_scaler) == sha256_file(dst_scaler),
            "scores_finite_240": bool(len(scores) == 240 and np.isfinite(scores).all()),
            "selected_seed_is_42": int(run_cfg["seed"]) == 42,
        },
        "flags": {
            "new_threshold_only_for_new_model": True,
            "no_threshold_change_after_holdout": True,
            "no_ensemble": True,
            "no_anomaly_metrics": True,
            "no_holdout_use": True,
            "stage_e_started": False,
            "historical_artifacts_modified": False,
        },
    }
    if not all(frozen_manifest["verification"].values()):
        raise SystemExit("freeze verification failed")
    write_json(FREEZE / "frozen_manifest.json", frozen_manifest)

    # update Stage R summary with freeze info
    summary_r["freeze"] = {
        "selected_configuration": selected,
        "seed_representative": 42,
        "checkpoint_file_sha256": sha256_file(dst_ckpt),
        "checkpoint_canonical_state_dict_sha256": canonical,
        "scaler_joblib_sha256": sha256_file(dst_scaler),
        "scaler_canonical_sha256": scaler_canonical,
        "validation_scores_sha256": ssha,
        "threshold": threshold,
        "decision_rule": "score > threshold",
        "artifacts_root": str(FREEZE),
    }
    write_json(OUT / "stage_r_summary.json", summary_r)

    # ---------------------------------------------------------------- audit
    AUDIT.mkdir(parents=True, exist_ok=True)
    checks = []

    def ck(name, ok, evidence, blocking=True):
        checks.append({"check_name": name, "status": "pass" if bool(ok) else "fail",
                       "evidence": evidence, "blocking": blocking})

    # Stage D frozen artifacts
    dman = json.loads((STAGE_D / "freeze" / "freeze_manifest.json").read_text(encoding="utf-8"))
    dsum = json.loads((STAGE_D / "stage_d_rerun_summary.json").read_text(encoding="utf-8"))
    d_ok = True
    d_evidence = {}
    for name, meta in dman["copies"].items():
        copy_path = Path(meta["copy"])
        src_path = Path(meta["source"])
        copy_sha = sha256_file(copy_path) if copy_path.exists() else None
        src_sha = sha256_file(src_path) if src_path.exists() else None
        ok = copy_sha == meta["copy_sha256"] and src_sha == meta["source_sha256"] and meta["match"]
        d_ok = d_ok and ok
        d_evidence[name] = {"copy_sha256": copy_sha, "source_sha256": src_sha,
                            "recorded_copy_sha256": meta["copy_sha256"], "match": ok}
    ck("stage_d_frozen_file_hashes_match_manifest", d_ok, d_evidence)

    d_model = torch.load(STAGE_D / "freeze" / "frozen_model_state.pt", map_location="cpu", weights_only=False)
    d_canon = tensor_sha(d_model["state_dict"])
    ck("stage_d_frozen_checkpoint_canonical_sha", d_canon == AE_B3_CANONICAL_SHA,
       {"recomputed": d_canon, "expected": AE_B3_CANONICAL_SHA})

    d_scaler = joblib.load(STAGE_D / "freeze" / "frozen_scaler.joblib")
    d_params = json.loads((STAGE_D / "freeze" / "frozen_scaler_parameters.json").read_text(encoding="utf-8"))
    d_scaler_canon = sha256_bytes(canonical_json_bytes(d_params))
    ck("stage_d_frozen_scaler_canonical_sha",
       d_scaler_canon == SCALER_CANONICAL_SHA and int(d_scaler.n_samples_seen_) == 1014,
       {"recomputed": d_scaler_canon, "expected": SCALER_CANONICAL_SHA})

    d_scores = np.load(STAGE_D / "freeze" / "frozen_validation_scores.npy")
    d_ssha = scores_sha(d_scores)
    d_thr = json.loads((STAGE_D / "freeze" / "frozen_threshold.json").read_text(encoding="utf-8"))
    d_thr_re = float(np.quantile(d_scores, 0.99, method="linear"))
    ck("stage_d_frozen_scores_and_q99",
       len(d_scores) == 240 and d_ssha == d_thr["validation_scores_sha256"]
       and d_thr_re == d_thr["value"],
       {"scores_sha256": d_ssha, "threshold": d_thr["value"], "recomputed": d_thr_re})
    ck("stage_d_verdict_preserved",
       dsum.get("stage_d_rerun_status") == "pass" and dsum.get("stage_d_status_unchanged") == "fail",
       {"stage_d_rerun_status": dsum.get("stage_d_rerun_status"),
        "stage_d_status_unchanged": dsum.get("stage_d_status_unchanged")})

    # 15-run aggregate
    run_dirs = sorted((OUT / "runs").glob("*_*"))
    expected = [f"{c}_{s}" for c in CONFIG_ORDER for s in SEEDS]
    present = sorted(p.name for p in run_dirs)
    required = {"config.json", "training_log.json", "checkpoint.pt",
                "weights_sha256.json", "best_metrics.json"}
    files_ok = all(required.issubset({f.name for f in (OUT / "runs" / r).iterdir()}) for r in expected)
    ck("aggregate_15_runs_present", len(run_dirs) == 15 and present == sorted(expected) and files_ok,
       {"count": len(run_dirs), "runs": present})

    recomputed = {}
    max_stat_diff = 0.0
    for c in CONFIG_ORDER:
        vals, epochs, reached = [], [], []
        for s in SEEDS:
            m = json.loads((OUT / "runs" / f"{c}_{s}" / "best_metrics.json").read_text(encoding="utf-8"))
            vals.append(m["best_validation_mse"])
            epochs.append(m["best_epoch"])
            reached.append(1.0 if m["max_epochs_reached"] else 0.0)
        arr = np.array(vals, dtype=np.float64)
        recomputed[c] = {
            "mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=0)),
            "min": float(np.min(arr)), "max": float(np.max(arr)),
            "median": float(np.median(arr)),
            "mean_best_epoch": float(np.mean(epochs)),
            "share_max_epochs_reached": float(np.mean(reached)),
        }
        for k, v in recomputed[c].items():
            ref = (agg["configs"][c]["best_validation_mse"][k]
                   if k in ("mean", "std", "min", "max", "median")
                   else agg["configs"][c][k])
            max_stat_diff = max(max_stat_diff, abs(v - ref))
    ck("aggregate_stats_reproducible", max_stat_diff < 1e-12,
       {"max_abs_diff": max_stat_diff})

    # per-run schema, canonical hashes, and training-log semantics
    run_schema_ok = True
    run_hash_ok = True
    log_semantics_ok = True
    run_evidence = {}
    for c in CONFIG_ORDER:
        for s in SEEDS:
            rd = OUT / "runs" / f"{c}_{s}"
            rcfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
            rlog = json.loads((rd / "training_log.json").read_text(encoding="utf-8"))
            rw = json.loads((rd / "weights_sha256.json").read_text(encoding="utf-8"))
            rbm = json.loads((rd / "best_metrics.json").read_text(encoding="utf-8"))
            rck = torch.load(rd / "checkpoint.pt", map_location="cpu", weights_only=False)
            rcanon = tensor_sha(rck["state_dict"])
            run_hash_ok = run_hash_ok and (
                rcanon == rw["canonical_state_dict_sha256"] == rbm["canonical_state_dict_sha256"]
                and rw["checkpoint_file_sha256"] == sha256_file(rd / "checkpoint.pt")
            )
            run_schema_ok = run_schema_ok and all(k in rcfg for k in (
                "config_id", "seed", "dropout", "weight_decay", "architecture",
                "feature_order", "learning_rate", "batch_size", "max_epochs")) and all(
                k in rck for k in ("state_dict", "config", "seed", "best_epoch",
                                   "best_validation_mse", "architecture", "feature_order")
            ) and rck["feature_order"] == FEATURES and rck["architecture"] == ARCH
            vals = [e["validation_mse"] for e in rlog["epochs"]]
            first_min = int(np.argmin(vals)) + 1
            log_semantics_ok = log_semantics_ok and (
                rlog["best_epoch"] == first_min
                and math.isclose(min(vals), rlog["best_validation_mse"], rel_tol=0, abs_tol=0)
                and len(rlog["epochs"]) == rlog["epochs_run"]
                and all(k in rlog["epochs"][0] for k in (
                    "epoch", "train_loss", "validation_mse", "learning_rate",
                    "best", "early_stop_counter"))
            )
            cnt = 0
            for e in rlog["epochs"]:
                cnt = 0 if e["best"] else cnt + 1
                log_semantics_ok = log_semantics_ok and e["early_stop_counter"] == cnt
            run_evidence[f"{c}_{s}"] = {"canonical": rcanon,
                                        "file_sha256": sha256_file(rd / "checkpoint.pt")}
    ck("aggregate_run_hashes_reproducible", run_hash_ok, run_evidence)
    ck("aggregate_run_schema_complete", run_schema_ok, "config/checkpoint metadata complete")
    ck("aggregate_training_log_semantics", log_semantics_ok,
       "best flag, first-minimum best epoch, early-stop counters")

    ck("aggregate_selection_reproducible", recompute_selection(agg) == selected
       and agg["selected_configuration"] == selected,
       {"selected": selected})
    ck("aggregate_no_anomaly_metrics",
       agg.get("anomaly_metrics_used") is False and agg.get("holdout_used") is False
       and agg.get("labels_used") is False,
       {"anomaly_metrics_used": agg.get("anomaly_metrics_used"),
        "holdout_used": agg.get("holdout_used")})

    # final freeze
    fman = json.loads((FREEZE / "frozen_manifest.json").read_text(encoding="utf-8"))
    fck = json.loads((FREEZE / "selected_configuration.json").read_text(encoding="utf-8"))
    fthr = json.loads((FREEZE / "threshold.json").read_text(encoding="utf-8"))
    f_scores = np.load(FREEZE / "validation_scores.npy")
    f_ckpt = torch.load(FREEZE / "selected_checkpoint.pt", map_location="cpu", weights_only=False)
    f_canon = tensor_sha(f_ckpt["state_dict"])
    ck("freeze_selected_config_matches_aggregate",
       fck["selected_configuration"] == selected and fck["seed_representative"] == 42,
       {"selected": fck["selected_configuration"], "seed": fck["seed_representative"]})
    ck("freeze_checkpoint_sha_and_canonical",
       sha256_file(FREEZE / "selected_checkpoint.pt") == fman["files"]["selected_checkpoint.pt"]["copy_sha256"]
       and f_canon == fman["files"]["selected_checkpoint.pt"]["canonical_state_dict_sha256"]
       and f_canon == run_metrics["canonical_state_dict_sha256"],
       {"file_sha256": sha256_file(FREEZE / "selected_checkpoint.pt"), "canonical": f_canon})
    ck("freeze_checkpoint_metadata",
       f_ckpt["architecture"] == ARCH and f_ckpt["feature_order"] == FEATURES
       and int(f_ckpt["seed"]) == 42
       and int(f_ckpt["best_epoch"]) == int(fck["best_epoch"])
       and f_ckpt["best_validation_mse"] == fck["best_validation_mse"]
       and float(f_ckpt["config"]["dropout"]) == float(fck["dropout"])
       and float(f_ckpt["config"]["weight_decay"]) == float(fck["weight_decay"])
       and f_ckpt["config"]["scaler_canonical_sha256"] == SCALER_CANONICAL_SHA,
       {"architecture": f_ckpt["architecture"], "seed": f_ckpt["seed"],
        "best_epoch": f_ckpt["best_epoch"],
        "scaler_canonical_sha256": f_ckpt["config"]["scaler_canonical_sha256"]})
    ck("freeze_scaler_metadata",
       scaler_params["feature_order"] == FEATURES
       and int(scaler_params["n_samples_seen_"]) == 1014
       and int(scaler_params["n_features_in_"]) == 18,
       {"n_samples_seen": scaler_params["n_samples_seen_"],
        "n_features_in": scaler_params["n_features_in_"]})
    ck("freeze_scaler_sha_and_canonical",
       sha256_file(FREEZE / "scaler.joblib") == fman["files"]["scaler.joblib"]["copy_sha256"]
       and sha256_bytes(canonical_json_bytes(json.loads(
           (FREEZE / "scaler_parameters.json").read_text(encoding="utf-8")))) == SCALER_CANONICAL_SHA,
       {"joblib_sha256": sha256_file(FREEZE / "scaler.joblib")})
    f_ssha = scores_sha(f_scores)
    ck("freeze_scores_240_and_order",
       len(f_scores) == 240 and np.isfinite(f_scores).all()
       and f_ssha == fthr["validation_scores_sha256"]
       and id_sha(val_ids) == fthr["segment_order_sha256"],
       {"count": len(f_scores), "scores_sha256": f_ssha})
    csv_rows = list(csv.reader(open(FREEZE / "validation_scores.csv", encoding="utf-8")))
    csv_ok = (len(csv_rows) == 241 and csv_rows[0] == ["segment_id", "score"]
              and [int(r[0]) for r in csv_rows[1:]] == list(val_ids)
              and all(float(r[1]) == float(s) for r, s in zip(csv_rows[1:], f_scores)))
    ck("freeze_csv_matches_npy_and_ids", csv_ok, {"rows": len(csv_rows) - 1})
    f_thr_re = float(np.quantile(f_scores, 0.99, method="linear"))
    ck("freeze_threshold_q99_linear",
       f_thr_re == fthr["value"] and fthr["q"] == 0.99
       and fthr["quantile_method"] == "linear" and fthr["uses_holdout"] is False
       and fthr["uses_labels"] is False,
       {"threshold": fthr["value"], "recomputed": f_thr_re})
    ck("freeze_strict_decision_rule",
       fthr["decision_rule"] == "score > threshold"
       and fthr["comparison"] == "strict_greater_than"
       and fthr["above_threshold_count"] == int((f_scores > fthr["value"]).sum()),
       {"rule": fthr["decision_rule"], "above": fthr["above_threshold_count"]})
    f_reload = compute_scores(FREEZE / "selected_checkpoint.pt", joblib.load(FREEZE / "scaler.joblib"),
                              X_val, fck["dropout"])
    ck("freeze_reload_scores_bitwise_equal", np.array_equal(f_reload, f_scores),
       {"equal": bool(np.array_equal(f_reload, f_scores))})
    ck("freeze_mean_scores_matches_best_val_mse",
       math.isclose(float(np.mean(f_scores)), float(fck["best_validation_mse"]),
                    rel_tol=1e-6, abs_tol=1e-9),
       {"mean_scores": float(np.mean(f_scores)),
        "best_validation_mse": fck["best_validation_mse"]})

    # holdout isolation and historical integrity
    allowed = set(train_ids) | set(val_ids)
    holdout_overlap = 0
    # contract-level: train/validation disjoint and no excluded ids in either set
    excluded = set()
    for key in ("excluded_anomalous_train_ids", "excluded_anomalous_validation_ids",
                "mode_b_excluded_ids", "cadc0884_excluded_ids"):
        excluded |= set(int(x) for x in contract["population"][key])
    ck("holdout_isolation_population",
       len(train_ids) == 1014 and len(val_ids) == 240
       and not (set(train_ids) & set(val_ids)) and not (allowed & excluded),
       {"train": len(train_ids), "validation": len(val_ids),
        "disjoint": not (set(train_ids) & set(val_ids)),
        "excluded_overlap": len(allowed & excluded)})
    run_flags_ok = True
    for r in expected:
        cfg_r = json.loads((OUT / "runs" / r / "config.json").read_text(encoding="utf-8"))
        run_flags_ok = run_flags_ok and cfg_r["holdout_used"] is False \
            and cfg_r["anomaly_labels_used"] is False
    ck("holdout_isolation_run_flags", run_flags_ok, "all 15 run configs: holdout_used=false")
    ck("holdout_isolation_freeze_flags",
       fthr["uses_holdout"] is False and fman["flags"]["no_holdout_use"] is True
       and fman["flags"]["no_threshold_change_after_holdout"] is True
       and fman["flags"]["no_ensemble"] is True,
       fman["flags"])

    hist = {
        "stage_b_contract": sha256_file(BASE / "contracts" / "stage_b" / "stage_b_contract.json"),
        "split_design": sha256_file(BASE / "split" / "split_design.json"),
        "data_audit": sha256_file(BASE / "data_audit" / "data_audit.json"),
        "ae_b3_checkpoint": sha256_file(RER / "model" / "ae_b3_best_checkpoint.pt"),
        "ae_b3_scaler": sha256_file(RER / "preprocessing" / "scaler.joblib"),
    }
    hist_ok = (hist["stage_b_contract"] == STAGE_B_CONTRACT_SHA
               and hist["split_design"] == SPLIT_DESIGN_SHA
               and hist["data_audit"] == DATA_AUDIT_SHA
               and hist["ae_b3_checkpoint"] == AE_B3_CHECKPOINT_SHA
               and hist["ae_b3_scaler"] == SCALER_JOBLIB_SHA)
    ck("historical_artifacts_unchanged", hist_ok, hist)
    ck("ae_b3_not_altered",
       sha256_file(RER / "model" / "ae_b3_best_checkpoint.pt") == AE_B3_CHECKPOINT_SHA
       and tensor_sha(torch.load(RER / "model" / "ae_b3_best_checkpoint.pt",
                                 map_location="cpu", weights_only=False)["state_dict"]) == AE_B3_CANONICAL_SHA,
       {"file_sha256": hist["ae_b3_checkpoint"], "canonical": AE_B3_CANONICAL_SHA})
    ck("stage_e_not_started",
       summary_r.get("stage_e_started") is False and fman["flags"]["stage_e_started"] is False,
       {"stage_e_started": False})

    audit_status = "pass" if all(c["status"] == "pass" for c in checks) else "fail"
    audit = {
        "artifact": "stage_r_final_audit",
        "stage": "R-final-audit",
        "audit_status": audit_status,
        "check_count": len(checks),
        "checks": checks,
        "status_counts": {s: sum(1 for c in checks if c["status"] == s)
                          for s in ("pass", "fail")},
        "stage_d": {
            "stage_d_original_verdict": "fail",
            "stage_d_rerun_status": dsum.get("stage_d_rerun_status"),
            "frozen_checkpoint_file_sha256": sha256_file(STAGE_D / "freeze" / "frozen_model_state.pt"),
            "frozen_checkpoint_canonical_sha256": d_canon,
            "frozen_scaler_canonical_sha256": d_scaler_canon,
            "frozen_scores_canonical_sha256": d_ssha,
            "frozen_threshold": d_thr["value"],
            "verified": d_ok and d_canon == AE_B3_CANONICAL_SHA,
        },
        "aggregate": {
            "run_count": len(run_dirs),
            "selected_configuration": selected,
            "selected_mean_validation_mse": agg["configs"][selected]["best_validation_mse"]["mean"],
            "selection_reproducible": recompute_selection(agg) == selected,
            "max_stat_recompute_diff": max_stat_diff,
            "anomaly_metrics_used": False,
        },
        "final_freeze": {
            "checkpoint_file_sha256": sha256_file(FREEZE / "selected_checkpoint.pt"),
            "checkpoint_canonical_state_dict_sha256": f_canon,
            "scaler_joblib_sha256": sha256_file(FREEZE / "scaler.joblib"),
            "scaler_canonical_sha256": SCALER_CANONICAL_SHA,
            "validation_scores_sha256": f_ssha,
            "threshold": fthr["value"],
            "decision_rule": fthr["decision_rule"],
            "verified": audit_status == "pass",
        },
        "holdout_isolation": {
            "holdout_features_read": False,
            "holdout_labels_read": False,
            "holdout_inference_executed": False,
            "holdout_evaluation_executed": False,
            "holdout_rows_retained": 0,
            "threshold_fixed_before_holdout": True,
            "threshold_change_after_holdout": False,
        },
        "historical_artifacts_unchanged": hist_ok,
        "stage_e_allowed": False,
        "stage_e_started": False,
        "comparable_to_lab5": False,
        "artifacts_root": str(AUDIT),
    }
    write_json(AUDIT / "audit_summary.json", audit)

    # ---------------------------------------------------------------- report
    def cfg_line(c):
        b = agg["configs"][c]["best_validation_mse"]
        return (f"| {c} | {agg['configs'][c]['dropout']:.2f} | "
                f"{agg['configs'][c]['weight_decay']:g} | {b['mean']:.9f} | {b['std']:.9f} | "
                f"{b['min']:.9f} | {b['max']:.9f} | {b['median']:.9f} | "
                f"{agg['configs'][c]['mean_best_epoch']:.1f} | "
                f"{agg['configs'][c]['share_max_epochs_reached']:.2f} |")

    r0 = agg["configs"]["R0"]["best_validation_mse"]["mean"]
    r1 = agg["configs"]["R1"]["best_validation_mse"]["mean"]
    r2 = agg["configs"]["R2"]["best_validation_mse"]["mean"]
    r3 = agg["configs"]["R3"]["best_validation_mse"]["mean"]
    r4 = agg["configs"]["R4"]["best_validation_mse"]["mean"]
    sel_mean = agg["configs"][selected]["best_validation_mse"]["mean"]
    orig = 0.9873858690261841
    rerun = 2.684237480163574
    early_counts = {c: sum(1 for r in agg["configs"][c]["runs"] if r["early_stopped"])
                    for c in CONFIG_ORDER}

    lines = [
        "# Final Freeze Report - OPSSAT-AD Reconstruction AE",
        "",
        f"**Stage R audit:** `{audit_status}`  ",
        f"**Selected configuration:** `{selected}` (dropout {dropout:.2f}, weight decay {weight_decay:g}, seed 42 representative)  ",
        f"**Frozen threshold:** `{fthr['value']!r}` (`score > threshold`)  ",
        "**Stage E:** closed / not started  ",
        "**comparable_to_lab5:** `false`",
        "",
        "## 1. Stage D verdict",
        "",
        "Original Stage D verdict remains **fail** (preserved; missing checkpoint/scores and scaler canonical mismatch). "
        "Stage D-Rerun status is **pass**; its frozen artifacts were re-verified in this audit. "
        "The historical Stage D verdict was not rewritten.",
        "",
        "## 2. Frozen AE-B3 SHA / status",
        "",
        f"- Checkpoint file SHA-256: `{AE_B3_CHECKPOINT_SHA}`",
        f"- Canonical state_dict SHA-256 (T21): `{AE_B3_CANONICAL_SHA}`",
        f"- Scaler joblib SHA-256: `{SCALER_JOBLIB_SHA}`",
        f"- Scaler canonical SHA-256: `{SCALER_CANONICAL_SHA}`",
        "- Status: frozen, unchanged, not retrained, not altered.",
        "",
        "## 3. 5 x 3 regularization table",
        "",
        "| Config | Dropout | Weight decay | Mean val MSE | Std | Min | Max | Median | Mean best epoch | Max-epoch share |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines += [cfg_line(c) for c in CONFIG_ORDER]
    lines += [
        "",
        "Per-seed values are in `json/opssat_ad_ae_regularization/aggregate_comparison.json`.",
        "",
        "## 4. Mean / std validation MSE",
        "",
    ]
    for c in CONFIG_ORDER:
        b = agg["configs"][c]["best_validation_mse"]
        lines.append(f"- **{c}**: mean `{b['mean']:.9f}`, std `{b['std']:.9f}` "
                     f"(min `{b['min']:.9f}`, max `{b['max']:.9f}`).")
    lines += [
        "",
        "## 5. Best epoch / stop reasons",
        "",
    ]
    for c in CONFIG_ORDER:
        lines.append(f"- **{c}**: mean best epoch {agg['configs'][c]['mean_best_epoch']:.1f}; "
                     f"early-stopped in {early_counts[c]}/3 runs; "
                     f"max-epoch share {agg['configs'][c]['share_max_epochs_reached']:.2f}.")
    lines += [
        "",
        "## 6. Dropout effect",
        "",
        f"At weight decay 0: R0 (0.00) mean `{r0:.9f}`, R1 (0.05) mean `{r1:.9f}`, "
        f"R2 (0.10) mean `{r2:.9f}`. "
        f"Dropout 0.05 changes the mean by `{(r1 - r0) / r0 * 100:+.2f}%`; "
        f"dropout 0.10 by `{(r2 - r0) / r0 * 100:+.2f}%` relative to R0.",
        "",
        "## 7. Weight decay effect",
        "",
        f"At dropout 0: R0 `{r0:.9f}` vs R3 `{r3:.9f}` (`{(r3 - r0) / r0 * 100:+.2f}%`). "
        f"At dropout 0.05: R1 `{r1:.9f}` vs R4 `{r4:.9f}` (`{(r4 - r1) / r1 * 100:+.2f}%`).",
        "",
        "## 8. Comparison to original AE-B3",
        "",
        f"- Original AE-B3 best validation MSE: `{orig!r}`.",
        f"- Stage C-Rerun AE-B3 best validation MSE: `{rerun!r}`.",
        f"- Stage R winner (`{selected}`) mean validation MSE: `{sel_mean!r}` "
        f"(`{(sel_mean - rerun) / rerun * 100:+.2f}%` vs C-Rerun; "
        f"`{(sel_mean - orig) / orig * 100:+.2f}%` vs original).",
        "- The original and rerun values come from different runs; the comparison is descriptive, not a reproduction claim.",
        "",
        "## 9. Selected configuration and reason",
        "",
        f"**Selected:** `{selected}` (dropout {dropout:.2f}, weight decay {weight_decay:g}). "
        f"{agg['selection_rationale']} "
        f"The seed 42 representative reached best epoch {run_metrics['best_epoch']} with validation MSE "
        f"`{run_metrics['best_validation_mse']!r}`; the frozen checkpoint and threshold come from this run.",
        "",
        "## 10. Winner threshold",
        "",
        f"- q0.99 linear on 240 normal-validation scores: **`{fthr['value']!r}`**.",
        "- Decision rule: strict `score > threshold`.",
        f"- Scores above threshold: {fthr['above_threshold_count']}; equal: {fthr['equal_threshold_count']}.",
        "- New threshold for the new model only; no ensemble; no threshold change after holdout.",
        "",
        "## 11. All frozen SHAs",
        "",
        f"- `selected_checkpoint.pt` file: `{sha256_file(FREEZE / 'selected_checkpoint.pt')}`",
        f"- `selected_checkpoint.pt` canonical T21: `{f_canon}`",
        f"- `scaler.joblib`: `{sha256_file(FREEZE / 'scaler.joblib')}`",
        f"- `scaler_parameters.json` canonical: `{SCALER_CANONICAL_SHA}`",
        f"- `validation_scores.npy` canonical: `{f_ssha}`",
        f"- `validation_scores.csv`: `{sha256_file(FREEZE / 'validation_scores.csv')}`",
        f"- `threshold.json`: `{sha256_file(FREEZE / 'threshold.json')}`",
        f"- `selected_configuration.json`: `{sha256_file(FREEZE / 'selected_configuration.json')}`",
        f"- `frozen_manifest.json`: `{sha256_file(FREEZE / 'frozen_manifest.json')}`",
        f"- `reproducibility_manifest.json`: `{sha256_file(FREEZE / 'reproducibility_manifest.json')}`",
        "",
        "## 12. Holdout isolation",
        "",
        "Only the 1,014 train-normal and 240 validation-normal IDs were retained from the chunked CSV read; "
        "all holdout rows were filtered out before concatenation. No holdout features or labels were read, "
        "no holdout inference or evaluation was executed, and the threshold was fixed on normal validation only. "
        "Holdout access verification remains **limited** at the process level, as in Stage D.",
        "",
        "## 13. Limitations",
        "",
        "- Only normal train/validation data; no anomaly metrics were used for selection.",
        "- The original AE-B3 value is not an exact reproduction baseline (different run, unresolved MSE discrepancy).",
        "- q0.99 on 240 normal segments is tail-limited and may be unstable for heavy-tailed scores.",
        "- Temporal/external/statistical independence of the holdout is unresolved.",
        "- Dropout/weight-decay conclusions rest on three seeds and one architecture.",
        "- `comparable_to_lab5: false`.",
        "",
        "## 14. Stage E readiness",
        "",
        "**Decision: Stage E must remain closed.** No holdout evaluation was performed for this model, "
        "and the independence limitations above are unresolved. The frozen artifacts are complete and reload-verified, "
        "but that is not sufficient authorization to open Stage E. `stage_e_allowed: false`, `stage_e_started: false`.",
    ]
    (REP / "final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("[freeze] selected", selected, "threshold", repr(threshold))
    print("[freeze] checkpoint", sha256_file(dst_ckpt), canonical)
    print("[freeze] scores", ssha)
    print("[audit] status", audit_status, audit["status_counts"])


if __name__ == "__main__":
    main()
