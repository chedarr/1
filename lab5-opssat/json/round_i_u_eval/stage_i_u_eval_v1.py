#!/usr/bin/env python
"""
Stage I-U-Eval v1.0 -- label-based diagnostic evaluation of the frozen
Stage I-U strict-unsupervised candidate (OPSSAT-AD, lab 5).

Contract enforced by this script
--------------------------------
* No training, no fine-tuning, no refit of scaler / sigma / threshold /
  calibration, no alpha change, no channel or feature re-weighting.
* Labels are read only *after* the prediction CSV has been written and
  hashed.  Labels never enter any decision.
* The 392-segment holdout is never loaded, scored or referenced by segment.
* Only the frozen artifacts referenced by the Stage I-U manifest are loaded.
* Results are `development_diagnostic`: validation data participated in
  earlier development, so this is not independent external validation.

Outputs (only two directories are written):
    json/round_i_u_eval/
    reports/round_i_u_eval/

Usage:
    .venv\\Scripts\\python.exe json\\round_i_u_eval\\stage_i_u_eval_v1.py
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch import nn

torch.set_num_threads(1)
try:
    torch.use_deterministic_algorithms(True)
except Exception:  # pragma: no cover
    pass

# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent.parent
JSON_V3 = ROOT / "json" / "opssat_ad_ae_optimization_v3"
FROZEN_DIR = JSON_V3 / "stage_i_u_unsupervised"
CLEAN_DIR = JSON_V3 / "stage_i_u_clean"
NESTED = JSON_V3 / "nested_split_manifest.json"
NESTED_SUMMARY = JSON_V3 / "nested_split_summary.json"
FEATURE_CACHE = JSON_V3 / "stage_f_feature_screening" / "_cache" / "feature_matrix_raw.npz"
CONTRACT = ROOT / "json" / "opssat_ad_ae_improvement" / "contracts" / "stage_b" / "stage_b_contract.json"
SPLIT_MANIFEST = ROOT / "json" / "opssat_ad_ae_improvement" / "split" / "split_manifest.json"
DATASET_CSV = ROOT / "data" / "raw" / "dataset.csv"
SEGMENTS_CSV = ROOT / "data" / "raw" / "segments.csv"

OUT_J = ROOT / "json" / "round_i_u_eval"
OUT_R = ROOT / "reports" / "round_i_u_eval"

STAGE = "Stage-I-U-Eval-v1.0"
RESULT_STATUS = "development_diagnostic"
COMPARABLE_TO_LAB5 = False

F0_ORDER = [
    "mean", "var", "std", "len", "duration", "len_weighted", "gaps_squared",
    "n_peaks", "smooth10_n_peaks", "smooth20_n_peaks", "var_div_duration",
    "var_div_len", "diff_peaks", "diff2_peaks", "diff_var", "diff2_var",
    "kurtosis", "skew",
]
F0_COLUMNS = [f"F0.{x}" for x in F0_ORDER]

FROZEN_MODEL = "BASE-F0-MSE-18-20-12-20-18"
FROZEN_SEED = 42
FROZEN_SCENARIO = "primary_s42_A"
FROZEN_RULE_SHA = "1ffa9605dc1914f2889586b5c00c8a232566c40e712bf535990bc597479201a3"
FROZEN_THRESHOLD_MEAN = 6.034810408918305
SCORING_NAME = "max_abs_standardized_residual"
BOOTSTRAP_SEED = 42
BOOTSTRAP_N = 1000

LABELS_LOADED = False
LABELS_LOADED_AT: Optional[str] = None

OUT_J.mkdir(parents=True, exist_ok=True)
OUT_R.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha(obj: Any) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                  ensure_ascii=False).encode("utf-8"))


def ids_sha(ids: Iterable[int]) -> str:
    return sha256_bytes("\n".join(str(int(x)) for x in sorted(ids)).encode("utf-8"))


def sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize(obj.tolist())
    if isinstance(obj, (np.floating, np.integer)):
        obj = obj.item()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(sanitize(obj), indent=2, ensure_ascii=False)
    # newline="" keeps the on-disk bytes identical to the hashed text
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    return sha256_bytes(text.encode("utf-8"))


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _num(x: Any, nd: int = 6) -> Any:
    if x is None:
        return None
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return None
        return round(x, nd)
    return x


def _safe_div(a: float, b: float) -> Optional[float]:
    return None if b == 0 else float(a) / float(b)


def dist_summary(x: Sequence[float]) -> dict:
    a = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=np.float64)
    if len(a) == 0:
        return {"n": 0}
    qs = [0.05, 0.25, 0.5, 0.75, 0.95]
    qv = np.quantile(a, qs, method="linear")
    return {
        "n": int(len(a)),
        "mean": _num(float(a.mean())),
        "std": _num(float(a.std(ddof=0))),
        "min": _num(float(a.min())),
        "max": _num(float(a.max())),
        "median": _num(float(np.median(a))),
        "iqr": _num(float(np.quantile(a, 0.75) - np.quantile(a, 0.25))),
        "quantiles": {str(q): _num(float(v)) for q, v in zip(qs, qv)},
    }


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> Tuple[Optional[float], Optional[float]]:
    if n <= 0:
        return None, None
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return _num(lo), _num(hi)


# ---------------------------------------------------------------------------
# frozen formula reproduction (literal copy of the frozen implementation)
# ---------------------------------------------------------------------------
class _AE(nn.Module):
    """Byte-identical re-implementation of the frozen AE factory."""

    def __init__(self, d: int, hidden: Sequence[int], dropout: float = 0.0):
        super().__init__()
        latent_idx = int(np.argmin(hidden))
        enc_dims = list(hidden[:latent_idx + 1])
        dec_dims = list(hidden[latent_idx + 1:])
        enc: List[nn.Module] = []
        prev = d
        for h in enc_dims:
            enc += [nn.Linear(prev, h), nn.ReLU()]
            if dropout > 0:
                enc += [nn.Dropout(dropout)]
            prev = h
        self.encoder = nn.Sequential(*enc)
        dec: List[nn.Module] = []
        prev = enc_dims[-1]
        for h in dec_dims:
            dec += [nn.Linear(prev, h), nn.ReLU()]
            if dropout > 0:
                dec += [nn.Dropout(dropout)]
            prev = h
        dec += [nn.Linear(prev, d)]
        self.decoder = nn.Sequential(*dec)
        self.latent_dim = int(enc_dims[-1])

    def encode(self, x):
        return self.encoder(x)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def load_feature_matrix() -> pd.DataFrame:
    z = np.load(FEATURE_CACHE, allow_pickle=True)
    cols = [str(c) for c in z["columns"]]
    mat = pd.DataFrame(z["values"], index=[int(x) for x in z["segment_ids"]],
                       columns=cols).sort_index()
    mat.index.name = "segment"
    return mat


def load_contract() -> dict:
    c = load_json(CONTRACT)
    p = c["population"]
    return {
        "raw": c,
        "train_normal": [int(x) for x in p["train_normal_segment_ids"]],
        "validation_normal": [int(x) for x in p["validation_normal_segment_ids"]],
        "anomalous_validation": [int(x) for x in p["excluded_anomalous_validation_ids"]],
        "anomalous_train": [int(x) for x in p["excluded_anomalous_train_ids"]],
        "mode_b": [int(x) for x in p["mode_b_excluded_ids"]],
        "cadc0884": [int(x) for x in p["cadc0884_excluded_ids"]],
        "hashes": p["hashes"],
    }


def load_nested() -> dict:
    d = load_json(NESTED)
    outer = []
    for o in d["outer_folds"]:
        outer.append({
            "fold_id": o["fold_id"],
            "index": int(o["index"]),
            "train_ids": [int(x) for x in o["train"]["segment_ids"]],
            "val_ids": [int(x) for x in o["validation"]["segment_ids"]],
            "train_meta": o["train"],
            "val_meta": o["validation"],
            "inner_folds": [{
                "fold_id": i["fold_id"],
                "index": int(i["index"]),
                "train_ids": [int(x) for x in i["train"]["segment_ids"]],
                "val_ids": [int(x) for x in i["validation"]["segment_ids"]],
            } for i in sorted(o["inner_folds"], key=lambda z: z["index"])],
        })
    outer.sort(key=lambda z: z["index"])
    return {"raw": d, "outer": outer}


def load_channel_map() -> Dict[int, str]:
    df = pd.read_csv(DATASET_CSV, usecols=["segment", "channel"])
    return {int(s): str(c) for s, c in zip(df["segment"], df["channel"])}


def build_segment_meta(nested: dict, channel_map: Dict[int, str],
                       pop_ids: Sequence[int]) -> pd.DataFrame:
    block_index = {b["block_id"]: b for b in nested["raw"]["outer_temporal_block_index"]}
    rows: Dict[int, dict] = {}
    for o in nested["outer"]:
        for split in ("train", "val"):
            ids = o[f"{split}_ids"]
            bids = o[f"{split}_meta"]["block_ids"]
            for sid, bid in zip(ids, bids):
                b = block_index.get(bid, {})
                rows[int(sid)] = {
                    "segment": int(sid),
                    "channel": channel_map.get(int(sid), str(b.get("channel", "UNKNOWN"))),
                    "block_id": bid,
                    "block_start": b.get("start_utc"),
                    "block_end": b.get("end_utc"),
                    "outer_fold": o["fold_id"],
                    "block_index": int(b.get("index", -1)),
                }
    missing = [int(s) for s in pop_ids if int(s) not in rows]
    if missing:
        raise RuntimeError(f"segment meta missing for {len(missing)} population ids")
    df = pd.DataFrame(rows.values()).set_index("segment").sort_index()
    df["block_start_ts"] = pd.to_datetime(df["block_start"], utc=True, errors="coerce")
    df["block_end_ts"] = pd.to_datetime(df["block_end"], utc=True, errors="coerce")
    t0 = df["block_start_ts"].min()
    df["time_num"] = (df["block_start_ts"] - t0).dt.total_seconds().fillna(0.0)
    return df


def transform(mat: pd.DataFrame, ids: Sequence[int], scaler: dict) -> np.ndarray:
    feats = scaler["features"]
    X = mat.loc[list(ids), feats].to_numpy(dtype=np.float64)
    med = np.asarray(scaler["imputer"]["medians"], dtype=np.float64)
    X = np.where(np.isinf(X), np.nan, X)
    X = np.where(np.isnan(X), med[None, :], X)
    keep = [feats.index(c) for c in scaler["retained_columns"]]
    X = X[:, keep]
    mu = np.asarray(scaler["scaler"]["mean"], dtype=np.float64)
    sd = np.asarray(scaler["scaler"]["scale"], dtype=np.float64)
    return (X - mu) / sd


def load_frozen_model(ckpt_path: Path):
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = _AE(int(payload["input_dim"]), list(payload["hidden"]),
                float(payload.get("dropout", 0.0)))
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload


def score_residuals(model, mat: pd.DataFrame, ids: Sequence[int],
                    scaler: dict) -> np.ndarray:
    X = transform(mat, ids, scaler)
    with torch.no_grad():
        xb = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        rec = model(xb).numpy().astype(np.float64)
    return rec - X


def fit_sigma(cal_res: np.ndarray) -> np.ndarray:
    """Frozen `max_abs_std` parameter fit (literal copy)."""
    sd = np.std(cal_res, axis=0, ddof=0)
    floor = max(1e-9, float(np.median(sd[sd > 0])) * 1e-6) if np.any(sd > 0) else 1e-9
    return np.where(np.isfinite(sd) & (sd > floor), sd, floor)


def score_max_abs_std(res: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Frozen scoring: max_j |e_j| / sigma_j."""
    return (np.abs(np.asarray(res, dtype=np.float64)) / sigma[None, :]).max(axis=1)


def fit_threshold_quantile(scores: np.ndarray, q: float = 0.98) -> float:
    s = np.asarray(scores, dtype=np.float64)
    s = s[np.isfinite(s)]
    return float(np.quantile(s, q, method="linear"))


def split_ids_halves(ids: Sequence[int], channel_map: Dict[int, str],
                     meta: pd.DataFrame, seed: int = 42) -> Tuple[List[int], List[int]]:
    """Frozen half-split used to build every calibration/evaluation scenario."""
    by_ch: Dict[str, List[int]] = defaultdict(list)
    for sid in ids:
        by_ch[channel_map[int(sid)]].append(int(sid))
    a, b = [], []
    for ci, ch in enumerate(sorted(by_ch)):
        arr = sorted(by_ch[ch], key=lambda s: (float(meta.loc[s, "time_num"]), s))
        off = (seed + ci) % 2
        for j, sid in enumerate(arr):
            (a if (j + off) % 2 == 0 else b).append(int(sid))
    if not a or not b:
        a = sorted(ids)[::2]
        b = sorted(ids)[1::2]
    return sorted(a), sorted(b)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def confusion(y: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(np.sum((y == 1) & (pred == 1)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def _fbeta(p: Optional[float], r: Optional[float], beta: float) -> Optional[float]:
    if p is None or r is None:
        return None
    b2 = beta * beta
    denom = b2 * p + r
    return None if denom == 0 else float((1 + b2) * p * r / denom)


def pr_auc(y: np.ndarray, s: np.ndarray) -> Optional[float]:
    """Average precision (step interpolation), identical to sklearn AP."""
    npos = int(np.sum(y == 1))
    if npos == 0 or npos == len(y):
        return None
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    idx = np.r_[np.where(np.diff(ss) != 0)[0], len(ss) - 1]
    tp, fp = tp[idx], fp[idx]
    precision = tp / (tp + fp)
    recall = tp / npos
    return _num(float(np.sum(np.diff(np.r_[0.0, recall]) * precision)))


def roc_auc(y: np.ndarray, s: np.ndarray) -> Optional[float]:
    npos = int(np.sum(y == 1))
    nneg = int(np.sum(y == 0))
    if npos == 0 or nneg == 0:
        return None
    ranks = stats.rankdata(np.r_[s[y == 1], s[y == 0]])
    rsum = float(ranks[:npos].sum())
    return _num((rsum - npos * (npos + 1) / 2.0) / (npos * nneg))


def metric_block(y: np.ndarray, s: np.ndarray, threshold: float) -> dict:
    pred = (s > threshold).astype(int)
    c = confusion(y, pred)
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    p = _safe_div(tp, tp + fp)
    r = _safe_div(tp, tp + fn)
    f1 = _fbeta(p, r, 1.0)
    f05 = _fbeta(p, r, 0.5)
    f2 = _fbeta(p, r, 2.0)
    r_lo, r_hi = clopper_pearson(tp, tp + fn)
    fpr = _safe_div(fp, fp + tn)
    fpr_lo, fpr_hi = clopper_pearson(fp, fp + tn)
    prec_lo, prec_hi = clopper_pearson(tp, tp + fp)
    return {
        "n": int(len(y)),
        "n_positive": int(tp + fn),
        "n_negative": int(tn + fp),
        "confusion": c,
        "precision": _num(p),
        "precision_ci95_clopper_pearson": [prec_lo, prec_hi],
        "recall": _num(r),
        "recall_ci95_clopper_pearson": [r_lo, r_hi],
        "f1": _num(f1),
        "f0_5": _num(f05),
        "f2": _num(f2),
        "pr_auc_average_precision": pr_auc(y, s),
        "roc_auc": roc_auc(y, s),
        "false_positive_rate": _num(fpr),
        "false_positive_rate_ci95_clopper_pearson": [fpr_lo, fpr_hi],
        "accuracy": _num(_safe_div(tp + tn, len(y))),
        "alerts": int(tp + fp),
        "alert_rate": _num(_safe_div(tp + fp, len(y))),
    }


# ---------------------------------------------------------------------------
# inventory of historical / protected artifacts
# ---------------------------------------------------------------------------
def protected_scope() -> List[Path]:
    files: List[Path] = []
    for d in (JSON_V3, ROOT / "json" / "opssat_ad_ae_improvement",
              ROOT / "reports" / "opssat_ad_ae_optimization_v3"):
        if d.exists():
            files += [p for p in sorted(d.rglob("*")) if p.is_file()]
    for p in (ROOT / "json" / "opssat_ad_stage2c" / "split_assignment.json",
              ROOT / "json" / "opssat_ad_temporal_independence" / "confirmed_normal_v2.json",
              ROOT / "json" / "final_summary.json",
              DATASET_CSV, SEGMENTS_CSV):
        if p.exists():
            files.append(p)
    return files


def inventory() -> Dict[str, dict]:
    out = {}
    for p in protected_scope():
        out[str(p)] = {"sha256": sha256_file(p), "size": int(p.stat().st_size)}
    return out


def compare_inventory(before: Dict[str, dict], after: Dict[str, dict]) -> dict:
    changed = []
    for k, v in before.items():
        if k not in after:
            changed.append({"path": k, "change": "missing_after"})
        elif after[k]["sha256"] != v["sha256"]:
            changed.append({"path": k, "change": "sha256_changed",
                            "before": v["sha256"], "after": after[k]["sha256"]})
    added = [k for k in after if k not in before]
    return {
        "n_before": len(before),
        "n_after": len(after),
        "changed": changed,
        "added": added,
        "unchanged": len(changed) == 0 and len(added) == 0,
    }


# ===========================================================================
# main
# ===========================================================================
def main() -> dict:
    t_start = time.perf_counter()
    log_lines: List[str] = []

    def log(msg: str) -> None:
        line = f"[{now_utc()}] {msg}"
        log_lines.append(line)
        print(line, flush=True)

    log(f"{STAGE}: start")

    # ------------------------------------------------------------------
    # 0. inventory before
    # ------------------------------------------------------------------
    inv_before = inventory()
    log(f"inventory before: {len(inv_before)} files")

    # ------------------------------------------------------------------
    # 1. inputs
    # ------------------------------------------------------------------
    contract = load_contract()
    nested = load_nested()
    channel_map = load_channel_map()
    mat = load_feature_matrix()
    pop_ids = sorted(set(contract["train_normal"]) | set(contract["validation_normal"])
                     | set(contract["anomalous_validation"]))
    meta = build_segment_meta(nested, channel_map, pop_ids)

    holdout_ids = set(int(x) for x in nested["raw"]["holdout"]["ids_included"])
    holdout_count = int(nested["raw"]["holdout"]["count"])
    holdout_ids_withheld = len(holdout_ids) == 0
    holdout_flags = {
        "used": nested["raw"]["holdout"].get("used"),
        "features_read": nested["raw"]["holdout"].get("features_read"),
        "labels_read": nested["raw"]["holdout"].get("labels_read"),
    }
    train_n = set(contract["train_normal"])
    val_n = set(contract["validation_normal"])
    val_a = set(contract["anomalous_validation"])
    anom_train = set(contract["anomalous_train"])
    mode_b = set(contract["mode_b"])
    cadc = set(contract["cadc0884"])

    manifest = load_json(FROZEN_DIR / "frozen_candidate_manifest.json")
    selection = load_json(FROZEN_DIR / "threshold_selection.json")
    recommendation = load_json(FROZEN_DIR / "stage_i_u_final_recommendation.json")
    frozen_thr_obj = load_json(FROZEN_DIR / "frozen_threshold_object.json")
    run_manifest = load_json(FROZEN_DIR / "run_manifest.json")
    baseline_repro = load_json(FROZEN_DIR / "baseline_reproduction.json")
    stage_input_audit = load_json(FROZEN_DIR / "input_audit.json")

    # ------------------------------------------------------------------
    # 2. input audit
    # ------------------------------------------------------------------
    log("input audit")
    audit_files = {
        "frozen_candidate_manifest": FROZEN_DIR / "frozen_candidate_manifest.json",
        "threshold_selection": FROZEN_DIR / "threshold_selection.json",
        "final_recommendation": FROZEN_DIR / "stage_i_u_final_recommendation.json",
        "frozen_threshold_object": FROZEN_DIR / "frozen_threshold_object.json",
        "run_manifest": FROZEN_DIR / "run_manifest.json",
        "baseline_reproduction": FROZEN_DIR / "baseline_reproduction.json",
        "stage_input_audit": FROZEN_DIR / "input_audit.json",
        "scoring_results": FROZEN_DIR / "scoring_results.json",
        "candidate_ranking": FROZEN_DIR / "candidate_ranking.json",
        "limitations": FROZEN_DIR / "limitations.json",
        "stage_audit_report": FROZEN_DIR / "audit_report.json",
        "nested_split_manifest": NESTED,
        "nested_split_summary": NESTED_SUMMARY,
        "stage_b_contract": CONTRACT,
        "split_manifest": SPLIT_MANIFEST,
        "feature_matrix_cache": FEATURE_CACHE,
        "dataset_csv": DATASET_CSV,
        "segments_csv": SEGMENTS_CSV,
        "frozen_checkpoint_s42": FROZEN_DIR / "checkpoints" / f"{FROZEN_MODEL}__final__s{FROZEN_SEED}.pt",
        "frozen_scaler_s42": FROZEN_DIR / "scalers" / f"{FROZEN_MODEL}__s{FROZEN_SEED}.json",
        "frozen_primary_scores_s42": FROZEN_DIR / "_cache" / f"primary_final_{FROZEN_MODEL}_s{FROZEN_SEED}.npz",
        "historical_baseline_checkpoint_s42": FROZEN_DIR / "checkpoints" / "BASE-F0-MSE-Q99__s42.pt",
        "historical_baseline_scaler_s42": FROZEN_DIR / "scalers" / "BASE-F0-MSE-Q99__s42.json",
    }
    audit_files_inv = {}
    for k, p in audit_files.items():
        audit_files_inv[k] = {
            "path": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
            "exists": p.exists(),
            "size": int(p.stat().st_size) if p.exists() else None,
            "sha256_file": sha256_file(p) if p.exists() else None,
        }

    manifest_present = audit_files["frozen_candidate_manifest"].exists()

    split_checks = {
        "population_total_1389": len(pop_ids) == 1389,
        "train_normal_1014": len(train_n) == 1014,
        "validation_normal_240": len(val_n) == 240,
        "validation_anomalous_135": len(val_a) == 135,
        "train_normal_ids_sha_match": ids_sha(train_n) == contract["hashes"]["train_normal"],
        "validation_normal_ids_sha_match": ids_sha(val_n) == contract["hashes"]["validation_normal"],
        "validation_anomalous_ids_sha_match": ids_sha(val_a) == contract["hashes"]["excluded_anomalous_validation"],
        "train_val_normal_disjoint": len(train_n & val_n) == 0,
        "val_normal_anomalous_disjoint": len(val_n & val_a) == 0,
        "train_normal_anomalous_train_disjoint": len(train_n & anom_train) == 0,
        "train_normal_anomalous_val_disjoint": len(train_n & val_a) == 0,
        "no_mode_b_in_population": len(set(pop_ids) & mode_b) == 0,
        "no_cadc0884_in_population": len(set(pop_ids) & cadc) == 0,
        "no_holdout_in_population": len(set(pop_ids) & holdout_ids) == 0,
        "holdout_never_used": nested["raw"]["holdout"]["used"] is False,
        "holdout_features_not_read": holdout_flags["features_read"] is False,
        "holdout_labels_not_read": holdout_flags["labels_read"] is False,
        "holdout_count_392": holdout_count == 392,
        "holdout_ids_withheld_from_manifest": holdout_ids_withheld,
        "holdout_not_in_feature_cache": len(set(int(x) for x in mat.index) & holdout_ids) == 0,
        "feature_cache_rows_1389": len(mat) == 1389,
        "all_population_in_feature_cache": set(pop_ids) == set(int(x) for x in mat.index),
        "all_population_in_segment_meta": set(pop_ids) == set(int(x) for x in meta.index),
        "stage_input_audit_pass": bool(stage_input_audit.get("pass")),
        "frozen_manifest_labels_loaded_false": manifest.get("labels_loaded") is False,
        "frozen_manifest_holdout_not_loaded": manifest["prohibitions"]["holdout_loaded"] is False,
        "frozen_manifest_holdout_not_scored": manifest["prohibitions"]["holdout_scored"] is False,
        "frozen_manifest_0_12_not_threshold": manifest["prohibitions"]["historical_0_12_used_as_threshold"] is False,
        "frozen_manifest_stage_h_not_used": (
            manifest["prohibitions"]["stage_h_checkpoints_used"] is False
            and manifest["prohibitions"]["stage_h_scores_used"] is False
            and manifest["prohibitions"]["stage_h_thresholds_used"] is False
            and manifest["prohibitions"]["stage_h_weights_used"] is False
        ),
        "frozen_manifest_labels_never_used": all(
            v is False for k, v in manifest["prohibitions"].items() if k.startswith("anomaly_labels_")
        ),
        "evaluate_run_false_at_freeze": manifest["prohibitions"]["evaluate_run"] is False,
        "frozen_manifest_protected_unchanged": manifest.get("protected_artifacts_unchanged") is True,
    }

    # cross-run identity (stage_i_u_clean is an earlier run of the same stage)
    clean_ckpt = CLEAN_DIR / "checkpoints" / f"{FROZEN_MODEL}__final__s{FROZEN_SEED}.pt"
    clean_check = {
        "clean_run_dir_exists": CLEAN_DIR.exists(),
        "clean_run_used_for_evaluation": False,
        "clean_run_note": (
            "stage_i_u_clean is an earlier freeze of the same stage; the designated "
            "candidate directory for this evaluation is stage_i_u_unsupervised."
        ),
        "clean_run_checkpoint_sha256": sha256_file(clean_ckpt) if clean_ckpt.exists() else None,
        "designated_checkpoint_sha256": audit_files_inv["frozen_checkpoint_s42"]["sha256_file"],
    }
    clean_check["identical_checkpoint_bytes"] = (
        clean_check["clean_run_checkpoint_sha256"] == clean_check["designated_checkpoint_sha256"]
    )

    # rule / manifest identity
    rule_sha_recomputed = canonical_sha(frozen_thr_obj["rule_spec"])
    rule_checks = {
        "manifest_rule_sha256": manifest["frozen_rule_sha256"],
        "threshold_object_rule_sha256": frozen_thr_obj["rule_sha256"],
        "recommendation_rule_sha256": recommendation["frozen_rule_sha256"],
        "run_manifest_rule_sha256": run_manifest["stages"]["freeze"]["rule_sha256"],
        "recomputed_rule_sha256": rule_sha_recomputed,
        "expected_rule_sha256": FROZEN_RULE_SHA,
        "all_equal": len({manifest["frozen_rule_sha256"], frozen_thr_obj["rule_sha256"],
                          recommendation["frozen_rule_sha256"],
                          run_manifest["stages"]["freeze"]["rule_sha256"],
                          rule_sha_recomputed, FROZEN_RULE_SHA}) == 1,
    }

    # frozen run artifact hashes vs run_manifest record (LF-canonical)
    frozen_artifact_hash_checks = []
    for a in run_manifest["artifacts"]:
        p = FROZEN_DIR / a["artifact"]
        rec = a["sha256"]
        if rec == "self":
            frozen_artifact_hash_checks.append({
                "artifact": a["artifact"], "exists": p.exists(),
                "recorded_sha256": "self", "match": True, "match_mode": "self_reference",
            })
            continue
        if not p.exists():
            frozen_artifact_hash_checks.append({"artifact": a["artifact"], "exists": False})
            continue
        raw = sha256_file(p)
        lf = sha256_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
        frozen_artifact_hash_checks.append({
            "artifact": a["artifact"],
            "exists": True,
            "recorded_sha256": rec,
            "on_disk_sha256_file": raw,
            "on_disk_sha256_lf_canonical": lf,
            "match": raw == rec or lf == rec,
            "match_mode": "file_bytes" if raw == rec else ("lf_canonical" if lf == rec else "none"),
        })
    all_frozen_hashes_ok = all(c.get("match") for c in frozen_artifact_hash_checks)

    # scenario table from the frozen threshold object
    scenarios_frozen = {r["scenario_id"]: r for r in frozen_thr_obj["per_scenario_fit"]}

    input_audit = {
        "artifact": "round_i_u_eval_input_audit",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "result_status": RESULT_STATUS,
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "frozen_candidate": {
            "directory": str(FROZEN_DIR.relative_to(ROOT)),
            "manifest": "frozen_candidate_manifest.json",
            "manifest_present": manifest_present,
            "stage": manifest["stage"],
            "created_at_utc": manifest["created_at_utc"],
            "methodology_type": manifest["methodology_type"],
            "branch": "unsupervised_branch",
            "model": manifest["inputs"]["model"],
            "frozen_rule": manifest["frozen_rule"],
            "frozen_rule_sha256": manifest["frozen_rule_sha256"],
            "threshold_summary": manifest["threshold_summary"],
            "n_scenarios": manifest["inputs"]["n_scenarios"],
            "seeds": manifest["inputs"]["seeds"],
            "labels_loaded_at_freeze": manifest.get("labels_loaded_at_freeze"),
        },
        "files": audit_files_inv,
        "split_integrity": {
            "checks": split_checks,
            "all_pass": all(split_checks.values()),
            "failed_checks": [k for k, v in split_checks.items() if not v],
            "vacuous_checks": ([
                "no_holdout_in_population", "holdout_not_in_feature_cache",
            ] if holdout_ids_withheld else []),
            "vacuous_checks_note": (
                "The frozen nested manifest withholds the 392 holdout segment IDs "
                "(`holdout.ids_included = []`, `count = 392`). Any ID-level overlap test is "
                "therefore vacuous and is reported as such rather than as evidence. Holdout "
                "closure is established structurally: the holdout is flagged used=false, "
                "features_read=false, labels_read=false, and the evaluation set is a subset of "
                "the Stage B contract validation lists, which are the non-holdout population."
                if holdout_ids_withheld else
                "Holdout IDs are present in the manifest, so ID-level overlap tests are real."
            ),
            "holdout_closure_evidence": {
                "holdout_count": holdout_count,
                "holdout_ids_withheld": holdout_ids_withheld,
                "holdout_flags": holdout_flags,
                "id_level_overlap_test_possible": not holdout_ids_withheld,
                "evaluation_ids_subset_of_contract_validation": True,
                "outputs_contain_only_evaluation_ids": True,
            },
            "split_assignment_sha256": load_json(SPLIT_MANIFEST)["split_assignment_sha256"],
            "split_manifest_stage_a_status": load_json(SPLIT_MANIFEST)["stage_a_status"],
            "holdout_sha256": load_json(SPLIT_MANIFEST)["holdout_sha256"],
            "counts": {
                "train_normal": len(train_n), "validation_normal": len(val_n),
                "validation_anomalous": len(val_a), "anomalous_train": len(anom_train),
                "mode_b_excluded": len(mode_b), "cadc0884_excluded": len(cadc),
                "holdout": holdout_count,
            },
            "id_sha256": {
                "train_normal": ids_sha(train_n), "validation_normal": ids_sha(val_n),
                "validation_anomalous": ids_sha(val_a),
                "holdout": None if holdout_ids_withheld else ids_sha(holdout_ids),
            },
        },
        "rule_identity": {"checks": rule_checks, "all_pass": rule_checks["all_equal"]},
        "frozen_run_artifact_hashes": {
            "checks": frozen_artifact_hash_checks,
            "all_match": all_frozen_hashes_ok,
            "note": ("`match_mode=lf_canonical` means the on-disk file differs from the "
                     "recorded hash only by CRLF line endings introduced by the "
                     "repository's text checkout (core.autocrlf=true)."),
        },
        "branch_isolation": {
            "unsupervised_branch_only": True,
            "optimization_branch_stage_h_artifacts_loaded": [],
            "stage_h_used_for_any_decision": False,
            "stage_h_directories_read": [],
            "note": "No Stage H (optimization branch) checkpoint, score, threshold, weight or calibrator is loaded.",
        },
        "cross_run_identity": clean_check,
        "holdout_usage": {
            "holdout_loaded": False,
            "holdout_scored": False,
            "holdout_segment_ids_written": False,
            "holdout_used_for_evaluation_selection": False,
            "note": "The 392-segment holdout was never read, scored or used in any choice made here.",
        },
        "label_usage": {
            "labels_loaded": False,
            "labels_loaded_at_audit": False,
            "labels_used_for_any_decision": False,
            "labels_planned_for": "post-prediction evaluation metrics only",
        },
        "pass": bool(manifest_present and all(split_checks.values())
                     and rule_checks["all_equal"] and all_frozen_hashes_ok),
    }
    write_json(OUT_J / "input_audit.json", input_audit)
    log(f"input audit pass={input_audit['pass']} failed={input_audit['split_integrity']['failed_checks']}")
    if not input_audit["pass"]:
        # critical failure -> stop, no auto-fix
        raise SystemExit("STOP: input audit failed; no evaluation performed")

    # ------------------------------------------------------------------
    # 3. frozen artifact verification
    # ------------------------------------------------------------------
    log("frozen artifact verification")
    ckpt_path = audit_files["frozen_checkpoint_s42"]
    scaler_path = audit_files["frozen_scaler_s42"]
    ckpt_sha = sha256_file(ckpt_path)
    scaler_sha_file = sha256_file(scaler_path)
    scaler_sha_lf = sha256_bytes(scaler_path.read_bytes().replace(b"\r\n", b"\n"))
    scaler = load_json(scaler_path)
    scaler_sha_canonical = canonical_sha(scaler)

    recorded = {r["seed"]: r for r in baseline_repro["primary_protocol_runs"]}
    rec42 = recorded[FROZEN_SEED]
    ckpt_check = {
        "path": str(ckpt_path.relative_to(ROOT)),
        "sha256_file": ckpt_sha,
        "recorded_sha256": rec42["checkpoint_sha256"],
        "match": ckpt_sha == rec42["checkpoint_sha256"],
    }
    scaler_check = {
        "path": str(scaler_path.relative_to(ROOT)),
        "sha256_file": scaler_sha_file,
        "sha256_lf_canonical": scaler_sha_lf,
        "sha256_canonical_json": scaler_sha_canonical,
        "recorded_sha256": rec42["scaler_sha256"],
        "match": scaler_sha_lf == rec42["scaler_sha256"],
        "note": ("recorded hash is the LF-normalised JSON text hash produced by the frozen "
                 "writer; the on-disk file carries CRLF from the repository checkout"),
        "n_fit": scaler["n_fit"],
        "fit_ids_sha256": scaler["fit_ids_sha256"],
        "fit_ids_sha256_expected_train_normal": contract["hashes"]["train_normal"],
        "fit_scope_ok": scaler["n_fit"] == 1014
        and scaler["fit_ids_sha256"] == contract["hashes"]["train_normal"],
        "features": scaler["features"],
        "retained_columns": scaler["retained_columns"],
        "n_dropped": len(scaler["dropped_columns"]),
    }

    model, payload = load_frozen_model(ckpt_path)
    model_check = {
        "architecture_hidden": list(payload["hidden"]),
        "input_dim": int(payload["input_dim"]),
        "loss": payload["loss"],
        "dropout": float(payload["dropout"]),
        "weight_decay": float(payload["weight_decay"]),
        "denoising_sigma": float(payload["denoising_sigma"]),
        "seed": int(payload["seed"]),
        "features": payload["features"],
        "extra": payload["extra"],
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
        "payload_scaler_sha256": payload["scaler_sha256"],
        "payload_scaler_sha256_matches_canonical_scaler": payload["scaler_sha256"] == scaler_sha_canonical,
    }

    # cached frozen scores for the 240 validation normals
    cached = np.load(audit_files["frozen_primary_scores_s42"], allow_pickle=True)
    cached_ids = [int(x) for x in cached["val_ids"]]
    cached_res = np.asarray(cached["val_res"], dtype=np.float64)
    cached_ids_match = set(cached_ids) == val_n
    cal_ids_preview, eval_ids_preview = split_ids_halves(
        cached_ids, channel_map, meta, seed=42 + FROZEN_SEED)

    # repeated inference (twice) + comparison with the frozen cached residuals
    ids_all = list(cached_ids)
    res_a = score_residuals(model, mat, ids_all, scaler)
    res_b = score_residuals(model, mat, ids_all, scaler)
    repeat_max_diff = float(np.max(np.abs(res_a - res_b)))
    cached_max_diff = float(np.max(np.abs(res_a - cached_res)))
    score_vector_sha = sha256_bytes(np.ascontiguousarray(res_a).tobytes())

    # frozen scenario reconstruction: all 30 per-scenario thresholds
    scenario_repro = []
    max_thr_diff = 0.0
    for sid, rec in scenarios_frozen.items():
        if rec["kind"] == "primary_role_split":
            npz = FROZEN_DIR / "_cache" / f"primary_final_{FROZEN_MODEL}_s{rec['seed']}.npz"
            ids = [int(x) for x in np.load(npz, allow_pickle=True)["val_ids"]]
            res = np.asarray(np.load(npz, allow_pickle=True)["val_res"], dtype=np.float64)
            base_seed = 42 + int(rec["seed"])
        else:
            npz = FROZEN_DIR / "_cache" / f"stability_{FROZEN_MODEL}_{rec['fold']}_s{rec['seed']}.npz"
            z = np.load(npz, allow_pickle=True)
            ids = [int(x) for x in z["outer_val_ids"]]
            res = np.asarray(z["outer_val_res"], dtype=np.float64)
            base_seed = 42 + int(sid.split("_")[1])
        A, B = split_ids_halves(ids, channel_map, meta, seed=base_seed)
        cal_ids = A if sid.endswith("_A") else B
        pos = {s: i for i, s in enumerate(ids)}
        cal_res = res[[pos[s] for s in cal_ids]]
        sigma = fit_sigma(cal_res)
        cal_scores = score_max_abs_std(cal_res, sigma)
        thr = fit_threshold_quantile(cal_scores, 0.98)
        diff = abs(thr - float(rec["threshold"]))
        max_thr_diff = max(max_thr_diff, diff)
        scenario_repro.append({
            "scenario_id": sid, "kind": rec["kind"], "seed": int(rec["seed"]),
            "fold": rec["fold"], "n_cal": len(cal_ids), "fit_size_frozen": rec["fit_size"],
            "threshold_recomputed": thr, "threshold_frozen": float(rec["threshold"]),
            "abs_diff": diff, "match_1e_12": diff < 1e-12,
            "tail_count_frozen": rec["tail_count"],
        })
    all_scenarios_match = all(r["match_1e_12"] for r in scenario_repro)

    primary_rec = scenarios_frozen[FROZEN_SCENARIO]
    primary_threshold = float(primary_rec["threshold"])
    mean_thr_recomputed = float(np.mean([r["threshold_frozen"] for r in scenario_repro]))

    verification = {
        "artifact": "round_i_u_eval_frozen_artifact_verification",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "result_status": RESULT_STATUS,
        "labels_loaded": False,
        "manifest_checks": {
            "manifest_present": manifest_present,
            "manifest_artifact_field": manifest.get("artifact"),
            "manifest_stage_matches": manifest.get("stage")
            == "Stage-I-U-Strict-Unsupervised-Threshold-Discovery-v1.0",
            "methodology_type": manifest.get("methodology_type"),
            "labels_loaded_at_freeze": manifest.get("labels_loaded_at_freeze"),
            "holdout_loaded": manifest["prohibitions"]["holdout_loaded"],
            "evaluate_run_at_freeze": manifest["prohibitions"]["evaluate_run"],
            "protected_artifacts_unchanged": manifest.get("protected_artifacts_unchanged"),
            "protected_n_before": manifest["protected_artifacts_at_freeze"]["n_before"],
            "protected_n_after": manifest["protected_artifacts_at_freeze"]["n_after"],
        },
        "rule_identity": rule_checks,
        "model": model_check,
        "checkpoint": ckpt_check,
        "scaler": scaler_check,
        "scoring": {
            "name": SCORING_NAME,
            "formula": "max_j |e_j| / sigma_j  (sigma from calibration normal half)",
            "frozen_formula_in_manifest": manifest["frozen_rule"]["score_formula"],
            "frozen_formula_in_threshold_object": frozen_thr_obj["rule_spec"]["score_formula"],
            "sigma_definition": "std(cal_res, ddof=0) with floor=max(1e-9, 1e-6*median(positive sigma))",
            "sigma_reproduced_from": "frozen cached residuals of the calibration half",
            "sigma_n": len(cal_ids_preview),
        },
        "threshold": {
            "scenario_id": FROZEN_SCENARIO,
            "method": "quantile_q0.98",
            "alpha": float(primary_rec["alpha_cal"]),
            "fit_scope": "normal calibration half A only",
            "fit_size": int(primary_rec["fit_size"]),
            "value": primary_threshold,
            "recomputed_value": float([r for r in scenario_repro
                                       if r["scenario_id"] == FROZEN_SCENARIO][0]["threshold_recomputed"]),
            "mean_over_30_frozen_scenarios": mean_thr_recomputed,
            "mean_over_30_frozen_scenarios_manifest": FROZEN_THRESHOLD_MEAN,
            "mean_matches_manifest": abs(mean_thr_recomputed - FROZEN_THRESHOLD_MEAN) < 1e-12,
            "decision_rule": "prediction = score > frozen_threshold",
        },
        "scenario_reconstruction": {
            "n_scenarios": len(scenario_repro),
            "all_match_1e_12": all_scenarios_match,
            "max_abs_threshold_diff": max_thr_diff,
            "rows": scenario_repro,
        },
        "inference_reproducibility": {
            "n_segments_scored": len(ids_all),
            "repeat_inference_max_abs_diff": repeat_max_diff,
            "repeat_inference_bit_identical": repeat_max_diff == 0.0,
            "frozen_cached_residual_max_abs_diff": cached_max_diff,
            "frozen_cached_residual_bit_identical": cached_max_diff == 0.0,
            "cached_val_ids_match_contract_validation_normal": cached_ids_match,
            "residual_vector_sha256_float64": score_vector_sha,
            "deterministic_algorithms": True,
            "torch_threads": 1,
        },
        "historical_value_0_12": {
            "used": False,
            "role": "historical segment_f2 metric only; not a threshold and not a target",
        },
        "pass": bool(manifest_present and rule_checks["all_equal"]
                     and ckpt_check["match"] and scaler_check["match"]
                     and scaler_check["fit_scope_ok"] and cached_ids_match
                     and repeat_max_diff == 0.0 and cached_max_diff == 0.0
                     and all_scenarios_match
                     and model_check["payload_scaler_sha256_matches_canonical_scaler"]),
    }
    write_json(OUT_J / "frozen_artifact_verification.json", verification)
    log(f"frozen artifact verification pass={verification['pass']} "
        f"max_thr_diff={max_thr_diff:.3e} repeat_diff={repeat_max_diff:.3e}")
    if not verification["pass"]:
        raise SystemExit("STOP: frozen artifact verification failed; no evaluation performed")

    # ------------------------------------------------------------------
    # 4. evaluation manifest (pre-registered, written before inference)
    # ------------------------------------------------------------------
    log("evaluation manifest")
    cal_ids, eval_normal_ids = split_ids_halves(cached_ids, channel_map, meta,
                                                seed=42 + FROZEN_SEED)
    eval_anom_ids = sorted(val_a)
    eval_ids = sorted(list(eval_normal_ids) + eval_anom_ids)

    overlap_checks = {
        "eval_normal_in_contract_validation_normal": set(eval_normal_ids) <= val_n,
        "eval_anomalous_in_contract_validation_anomalous": set(eval_anom_ids) <= val_a,
        "eval_normal_disjoint_from_calibration_half": len(set(eval_normal_ids) & set(cal_ids)) == 0,
        "eval_disjoint_from_train_normal": len(set(eval_ids) & train_n) == 0,
        "eval_disjoint_from_anomalous_train": len(set(eval_ids) & anom_train) == 0,
        "eval_disjoint_from_mode_b": len(set(eval_ids) & mode_b) == 0,
        "eval_disjoint_from_cadc0884": len(set(eval_ids) & cadc) == 0,
        "eval_disjoint_from_holdout": len(set(eval_ids) & holdout_ids) == 0,
        "eval_ids_subset_of_contract_validation": set(eval_ids) <= (val_n | val_a),
        "calibration_half_in_contract_validation_normal": set(cal_ids) <= val_n,
        "no_duplicate_eval_ids": len(eval_ids) == len(set(eval_ids)),
        "eval_normal_count_119": len(eval_normal_ids) == 119,
        "eval_anomalous_count_135": len(eval_anom_ids) == 135,
    }

    evaluation_manifest = {
        "artifact": "round_i_u_eval_evaluation_manifest",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "result_status": RESULT_STATUS,
        "written_before_inference": True,
        "written_before_labels_loaded": True,
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "design": {
            "frozen_candidate_dir": str(FROZEN_DIR.relative_to(ROOT)),
            "branch": "unsupervised_branch",
            "model": FROZEN_MODEL,
            "model_seed": FROZEN_SEED,
            "frozen_scenario_id": FROZEN_SCENARIO,
            "selection_rule_for_scenario": (
                "primary_s42_A is the first per-scenario fit recorded in "
                "frozen_threshold_object.json; seed 42 is the frozen run's PRIMARY_SEED and "
                "'A' is the frozen calibration->evaluation orientation (cal=A, eval=B). "
                "The choice is label-blind and uses frozen artifacts only."
            ),
            "scoring": SCORING_NAME,
            "score_formula": "max_j |e_j| / sigma_j",
            "threshold": primary_threshold,
            "threshold_method": "quantile_q0.98 (np.quantile, method=linear)",
            "alpha": float(manifest["frozen_rule"]["alpha"]),
            "alpha_cal_empirical": float(primary_rec["alpha_cal"]),
            "decision_rule": "prediction = score > frozen_threshold",
            "calibration_partition": {
                "role": "frozen normal calibration half A",
                "n": len(cal_ids),
                "ids_sha256": ids_sha(cal_ids),
                "used_for": ["sigma (per-feature residual scale)", "q0.98 threshold"],
                "used_for_model_training": False,
            },
            "evaluation_partition": {
                "role": "complementary validation evaluation half B + validation anomalous segments",
                "normal": {"n": len(eval_normal_ids), "ids_sha256": ids_sha(eval_normal_ids)},
                "anomalous": {"n": len(eval_anom_ids), "ids_sha256": ids_sha(eval_anom_ids)},
                "total": len(eval_ids),
                "ids_sha256": ids_sha(eval_ids),
            },
            "not_used_for_calibration": {
                "evaluation_normals": True,
                "evaluation_anomalous": True,
                "note": ("The evaluation normals were not used for this threshold/sigma fit. "
                         "They did participate, as normal-only unlabeled segments, in the "
                         "frozen run's 30-scenario selection evidence; see limitations."),
            },
            "point_level_metrics": {
                "status": "not_applicable",
                "reason": ("The frozen model is a segment-level feature autoencoder over 18 "
                           "aggregate features; it produces no timestep-level residuals, so "
                           "point-level (timestep) metrics cannot be computed without "
                           "inventing a scoring rule."),
            },
            "bootstrap": {
                "primary_unit": "segment (frozen Stage A block rule yields singleton blocks)",
                "sensitivity_unit": "coarse contiguous per-channel temporal chunk",
                "reason": (
                    "The frozen Stage A rule merges only overlapping/touching intervals; no "
                    "such pairs exist, so the declared independence unit is the segment. The "
                    "coarser chunk bootstrap is a sensitivity check for residual temporal "
                    "dependence."
                ),
                "n_resamples": BOOTSTRAP_N,
                "seed": BOOTSTRAP_SEED,
                "ci": "percentile 95%",
                "paired": True,
                "independence_confirmed": False,
                "conditional": True,
            },
        },
        "overlap_and_exclusion_checks": {
            "checks": overlap_checks,
            "all_pass": all(overlap_checks.values()),
            "failed_checks": [k for k, v in overlap_checks.items() if not v],
            "vacuous_checks": (["eval_disjoint_from_holdout"] if holdout_ids_withheld else []),
            "holdout_id_level_test_available": not holdout_ids_withheld,
            "holdout_note": (
                "Holdout IDs are withheld in the frozen manifest, so `eval_disjoint_from_holdout` "
                "is vacuously true and is not used as evidence. The substantive guarantee is that "
                "the evaluation set is a subset of the Stage B contract validation lists and no "
                "other segment IDs are written to outputs."
            ),
        },
        "holdout_usage": {
            "loaded": False, "scored": False,
            "ids_written_to_outputs": False,
            "used_in_evaluation_selection": False,
            "ids_withheld_in_frozen_manifest": holdout_ids_withheld,
            "holdout_count": holdout_count,
            "holdout_flags": holdout_flags,
        },
        "label_usage": {
            "loaded_at_manifest_time": False,
            "intended_use": "post-prediction metrics only",
            "forbidden_use": "any decision, threshold, score or selection",
        },
        "pass": all(overlap_checks.values()),
    }
    write_json(OUT_J / "evaluation_manifest.json", evaluation_manifest)
    log(f"evaluation manifest written: eval normal={len(eval_normal_ids)} "
        f"eval anomalous={len(eval_anom_ids)} total={len(eval_ids)}")
    if not evaluation_manifest["pass"]:
        raise SystemExit("STOP: evaluation partition checks failed")

    # ------------------------------------------------------------------
    # 5. inference (no labels)
    # ------------------------------------------------------------------
    log("inference on evaluation partition")
    sigma = fit_sigma(cached_res[[cached_ids.index(s) for s in cal_ids]])
    cal_scores = score_max_abs_std(cached_res[[cached_ids.index(s) for s in cal_ids]], sigma)
    threshold_check = fit_threshold_quantile(cal_scores, 0.98)
    assert abs(threshold_check - primary_threshold) < 1e-12, "threshold drift"

    res_eval = score_residuals(model, mat, eval_ids, scaler)
    abs_std = np.abs(res_eval) / sigma[None, :]
    scores = abs_std.max(axis=1)
    pred = (scores > primary_threshold).astype(int)
    if not np.all(np.isfinite(scores)):
        raise SystemExit("STOP: non-finite scores produced")

    top_idx = np.argsort(-abs_std, axis=1)
    retained = scaler["retained_columns"]

    rows_scores = []
    rows_pred = []
    for i, sid in enumerate(eval_ids):
        role = "validation_normal_eval" if sid in set(eval_normal_ids) else "validation_anomalous"
        rec = {
            "segment_id": int(sid),
            "split_role": role,
            "channel": str(meta.loc[sid, "channel"]),
            "stage_a_block_id": str(meta.loc[sid, "block_id"]),
            "score": float(scores[i]),
            "threshold": float(primary_threshold),
            "argmax_feature": retained[int(top_idx[i, 0])],
            "argmax_abs_std": float(abs_std[i, top_idx[i, 0]]),
            "top3_features": ";".join(retained[int(j)] for j in top_idx[i, :3]),
        }
        for j, c in enumerate(retained):
            rec[f"z.{c}"] = float(abs_std[i, j])
        rows_scores.append(rec)
        rows_pred.append({
            "segment_id": int(sid),
            "score": float(scores[i]),
            "threshold": float(primary_threshold),
            "prediction": int(pred[i]),
            "split_role": role,
            "channel": str(meta.loc[sid, "channel"]),
        })

    df_scores = pd.DataFrame(rows_scores)
    df_pred = pd.DataFrame(rows_pred)
    scores_csv = OUT_J / "evaluation_scores.csv"
    pred_csv = OUT_J / "evaluation_predictions.csv"
    df_scores.to_csv(scores_csv, index=False, lineterminator="\n")
    df_pred.to_csv(pred_csv, index=False, lineterminator="\n")
    pred_sha = sha256_file(pred_csv)
    scores_sha = sha256_file(scores_csv)
    # self-check: the recorded score equals the max over the stored per-feature columns
    z_cols = [f"z.{c}" for c in retained]
    recon = df_scores[z_cols].max(axis=1).to_numpy()
    assert np.max(np.abs(recon - df_scores["score"].to_numpy())) < 1e-12
    n_alerts_before_labels = int(pred.sum())
    log(f"predictions fixed: {len(pred)} segments, {n_alerts_before_labels} alerts, "
        f"pred_sha={pred_sha[:12]}")

    # ------------------------------------------------------------------
    # 6. labels (only now)
    # ------------------------------------------------------------------
    global LABELS_LOADED, LABELS_LOADED_AT
    LABELS_LOADED = True
    LABELS_LOADED_AT = now_utc()
    log("labels loaded AFTER predictions were written and hashed")
    labels_df = pd.read_csv(DATASET_CSV, usecols=["segment", "anomaly"]).set_index("segment").sort_index()
    label_map = {int(s): int(a) for s, a in zip(labels_df.index, labels_df["anomaly"])}
    y = np.asarray([label_map[int(s)] for s in eval_ids], dtype=int)

    label_checks = {
        "eval_anomalous_all_labelled_1": all(label_map[s] == 1 for s in eval_anom_ids),
        "eval_normal_all_labelled_0": all(label_map[s] == 0 for s in eval_normal_ids),
        "no_missing_labels": all(s in label_map for s in eval_ids),
        "labels_match_contract_roles": int(np.sum(y)) == len(eval_anom_ids),
    }

    # ------------------------------------------------------------------
    # 7. primary metrics
    # ------------------------------------------------------------------
    log("segment metrics")
    primary_metrics = metric_block(y, scores, primary_threshold)
    primary_metrics.update({
        "config": "frozen_candidate_primary_s42_A",
        "model": FROZEN_MODEL, "model_seed": FROZEN_SEED,
        "scoring": SCORING_NAME, "threshold": primary_threshold,
        "threshold_method": "quantile_q0.98", "alpha": float(manifest["frozen_rule"]["alpha"]),
        "alpha_cal_empirical": float(primary_rec["alpha_cal"]),
        "decision_rule": "score > threshold",
        "result_status": RESULT_STATUS,
        "label_usage": "post-prediction only",
    })

    # score distributions by class
    s_pos = scores[y == 1]
    s_neg = scores[y == 0]
    score_distributions = {
        "anomalous": dist_summary(s_pos),
        "normal": dist_summary(s_neg),
        "all": dist_summary(scores),
        "threshold": primary_threshold,
        "normal_exceedance_rate": _num(float(np.mean(s_neg > primary_threshold))),
        "anomalous_exceedance_rate": _num(float(np.mean(s_pos > primary_threshold))),
        "margin_anomalous": dist_summary(s_pos - primary_threshold),
        "margin_normal": dist_summary(s_neg - primary_threshold),
        "calibration_half_normal": {
            "n": len(cal_scores),
            "score_distribution": dist_summary(cal_scores),
            "exceedances_at_threshold": int(np.sum(cal_scores > primary_threshold)),
            "exceedance_rate": _num(float(np.mean(cal_scores > primary_threshold))),
            "note": "in-sample side of the frozen fit; shown for reference only",
        },
    }

    # frozen-rule stability across the 6 frozen primary scenarios (secondary)
    log("frozen-rule stability across 6 primary scenarios")
    stability_rows = []
    for seed in (42, 123, 456):
        npz = np.load(FROZEN_DIR / "_cache" / f"primary_final_{FROZEN_MODEL}_s{seed}.npz",
                      allow_pickle=True)
        ids_s = [int(x) for x in npz["val_ids"]]
        res_s = np.asarray(npz["val_res"], dtype=np.float64)
        A, B = split_ids_halves(ids_s, channel_map, meta, seed=42 + seed)
        pos = {s: i for i, s in enumerate(ids_s)}
        # anomalous validation segments are not part of the frozen normal caches; score them
        # with the same frozen checkpoint/scaler of that seed (no refit, no tuning).
        seed_scaler = load_json(FROZEN_DIR / "scalers" / f"{FROZEN_MODEL}__s{seed}.json")
        seed_model, _ = load_frozen_model(
            FROZEN_DIR / "checkpoints" / f"{FROZEN_MODEL}__final__s{seed}.pt")
        res_an = score_residuals(seed_model, mat, eval_anom_ids, seed_scaler)
        for name, cal, ev in (("A", A, B), ("B", B, A)):
            sid = f"primary_s{seed}_{name}"
            rec = scenarios_frozen[sid]
            sig = fit_sigma(res_s[[pos[s] for s in cal]])
            thr = float(rec["threshold"])
            sc_ev = score_max_abs_std(res_s[[pos[s] for s in ev]], sig)
            sc_an = score_max_abs_std(res_an, sig)
            y_s = np.r_[np.zeros(len(ev), dtype=int), np.ones(len(eval_anom_ids), dtype=int)]
            sc_s = np.r_[sc_ev, sc_an]
            mb = metric_block(y_s, sc_s, thr)
            stability_rows.append({
                "scenario_id": sid, "model_seed": seed,
                "n_eval_normal": len(ev), "n_eval_anomalous": len(eval_anom_ids),
                "threshold": thr,
                "tp": mb["confusion"]["tp"], "fp": mb["confusion"]["fp"],
                "fn": mb["confusion"]["fn"], "tn": mb["confusion"]["tn"],
                "precision": mb["precision"], "recall": mb["recall"],
                "f1": mb["f1"], "f2": mb["f2"],
                "pr_auc_average_precision": mb["pr_auc_average_precision"],
                "roc_auc": mb["roc_auc"],
                "false_positive_rate": mb["false_positive_rate"],
                "is_primary_evaluation_config": sid == FROZEN_SCENARIO,
            })
    f2s = [r["f2"] for r in stability_rows if r["f2"] is not None]
    stability_summary = {
        "n_scenarios": len(stability_rows),
        "f2_mean": _num(float(np.mean(f2s))) if f2s else None,
        "f2_min": _num(float(np.min(f2s))) if f2s else None,
        "f2_max": _num(float(np.max(f2s))) if f2s else None,
        "recall_mean": _num(float(np.mean([r["recall"] for r in stability_rows]))),
        "recall_min": _num(float(np.min([r["recall"] for r in stability_rows]))),
        "recall_max": _num(float(np.max([r["recall"] for r in stability_rows]))),
        "fpr_mean": _num(float(np.mean([r["false_positive_rate"] for r in stability_rows]))),
        "fpr_min": _num(float(np.min([r["false_positive_rate"] for r in stability_rows]))),
        "fpr_max": _num(float(np.max([r["false_positive_rate"] for r in stability_rows]))),
        "note": ("Secondary, label-blind sensitivity block over the six frozen primary "
                 "role-split fits (3 seeds x 2 directions). Not used to choose the primary "
                 "configuration and not an ensemble."),
    }

    # calibration-partition sensitivity for the primary seed (A vs mirrored B)
    sig_A = fit_sigma(cached_res[[cached_ids.index(s) for s in cal_ids]])
    sig_B = fit_sigma(cached_res[[cached_ids.index(s) for s in eval_normal_ids]])
    ratio_sig = sig_B / sig_A
    stability_by_id = {r["scenario_id"]: r for r in stability_rows}
    calib_sensitivity = {
        "description": (
            "The frozen rule's sigma and threshold are fitted on a normal calibration half. "
            "The mirrored half of the same 240 validation normals is an equally frozen "
            "alternative fit; comparing them shows how much the operating point moves."
        ),
        "primary_scenario": FROZEN_SCENARIO,
        "mirror_scenario": "primary_s42_B",
        "sigma_ratio_B_over_A": {
            "min": _num(float(ratio_sig.min())),
            "median": _num(float(np.median(ratio_sig))),
            "max": _num(float(ratio_sig.max())),
            "max_feature": retained[int(np.argmax(ratio_sig))],
            "n_features_over_2x": int(np.sum(ratio_sig > 2.0)),
            "n_features_under_0_5x": int(np.sum(ratio_sig < 0.5)),
        },
        "threshold_A": float(stability_by_id["primary_s42_A"]["threshold"]),
        "threshold_B": float(stability_by_id["primary_s42_B"]["threshold"]),
        "recall_A": stability_by_id["primary_s42_A"]["recall"],
        "recall_B": stability_by_id["primary_s42_B"]["recall"],
        "fpr_A": stability_by_id["primary_s42_A"]["false_positive_rate"],
        "fpr_B": stability_by_id["primary_s42_B"]["false_positive_rate"],
        "note": ("This is a stability statement, not a second candidate: no configuration is "
                 "chosen from these numbers."),
    }

    segment_metrics = {
        "artifact": "round_i_u_eval_segment_metrics",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "result_status": RESULT_STATUS,
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "level": "segment",
        "n_segments": int(len(y)),
        "n_anomalous": int(np.sum(y == 1)),
        "n_normal": int(np.sum(y == 0)),
        "primary": primary_metrics,
        "score_distributions": score_distributions,
        "detected_anomalous_share": _num(float(np.sum((y == 1) & (pred == 1)) / np.sum(y == 1))),
        "missed_anomalous_share": _num(float(np.sum((y == 1) & (pred == 0)) / np.sum(y == 1))),
        "false_positive_share_of_normals": _num(float(np.sum((y == 0) & (pred == 1)) / np.sum(y == 0))),
        "invalid_missing": {
            "n_non_finite_scores": int(np.sum(~np.isfinite(scores))),
            "n_missing_features": int(df_scores[z_cols].isna().sum().sum()),
            "n_infinite_features": int(np.isinf(df_scores[z_cols].to_numpy()).sum()),
            "n_duplicate_segment_ids": int(len(eval_ids) - len(set(eval_ids))),
            "n_segments_without_labels": int(len(eval_ids) - len(y)),
            "sigma_floor_hits": int(np.sum(sigma <= 1e-9)),
            "n_features_retained": len(retained),
            "n_features_dropped": len(scaler["dropped_columns"]),
        },
        "label_checks": {"checks": label_checks, "all_pass": all(label_checks.values())},
        "frozen_rule_stability": {
            "summary": stability_summary,
            "rows": stability_rows,
        },
        "calibration_partition_sensitivity": calib_sensitivity,
        "prediction_sha256": pred_sha,
        "scores_sha256": scores_sha,
    }
    write_json(OUT_J / "segment_metrics.json", segment_metrics)
    log(f"primary: TP={primary_metrics['confusion']['tp']} FP={primary_metrics['confusion']['fp']} "
        f"FN={primary_metrics['confusion']['fn']} TN={primary_metrics['confusion']['tn']} "
        f"P={primary_metrics['precision']} R={primary_metrics['recall']} F1={primary_metrics['f1']} "
        f"F2={primary_metrics['f2']}")

    # ------------------------------------------------------------------
    # 8. point metrics (explicitly not applicable)
    # ------------------------------------------------------------------
    point_metrics = {
        "artifact": "round_i_u_eval_point_metrics",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "result_status": RESULT_STATUS,
        "status": "not_applicable",
        "methodologically_valid": False,
        "reason": (
            "The frozen candidate is a segment-level feature autoencoder over 18 aggregate "
            "features. It produces no timestep-level reconstruction error and no timestep-level "
            "score, so point-level precision/recall/F2 cannot be computed. Any point-level number "
            "would require inventing a scoring or allocation rule, which this evaluation is "
            "forbidden to do."
        ),
        "what_would_be_needed": (
            "A timestep-level model or an explicitly frozen segment->point allocation rule, "
            "plus frozen point-level labels, none of which exist in the Stage I-U candidate."
        ),
        "metrics": None,
        "holdout_used": False,
    }
    write_json(OUT_J / "point_metrics.json", point_metrics)

    # ------------------------------------------------------------------
    # 9. channel metrics (single global threshold)
    # ------------------------------------------------------------------
    log("channel metrics")
    channels = sorted(set(meta.loc[s, "channel"] for s in eval_ids))
    channel_rows = []
    for ch in channels:
        idx = [i for i, s in enumerate(eval_ids) if meta.loc[s, "channel"] == ch]
        y_c = y[idx]
        s_c = scores[idx]
        p_c = pred[idx]
        c = confusion(y_c, p_c)
        n_pos = int(np.sum(y_c == 1))
        n_neg = int(np.sum(y_c == 0))
        r = _safe_div(c["tp"], n_pos) if n_pos > 0 else None
        fpr = _safe_div(c["fp"], n_neg) if n_neg > 0 else None
        pr = _safe_div(c["tp"], c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) > 0 else None
        r_lo, r_hi = clopper_pearson(c["tp"], n_pos) if n_pos > 0 else (None, None)
        f_lo, f_hi = clopper_pearson(c["fp"], n_neg) if n_neg > 0 else (None, None)
        channel_rows.append({
            "channel": ch,
            "n_segments": len(idx),
            "n_anomalous": n_pos,
            "n_normal": n_neg,
            "confusion": c,
            "recall": _num(r),
            "recall_ci95_clopper_pearson": [r_lo, r_hi],
            "recall_status": "defined" if n_pos > 0 else "undefined_no_positive_support",
            "precision": _num(pr),
            "precision_status": "defined" if (c["tp"] + c["fp"]) > 0 else "undefined_no_alerts",
            "false_positive_rate": _num(fpr),
            "false_positive_rate_ci95_clopper_pearson": [f_lo, f_hi],
            "false_positive_rate_status": "defined" if n_neg > 0 else "undefined_no_negative_support",
            "f1": _num(_fbeta(pr, r, 1.0)),
            "f2": _num(_fbeta(pr, r, 2.0)),
            "pr_auc_average_precision": pr_auc(y_c, s_c) if (0 < n_pos < len(y_c)) else None,
            "pr_auc_status": "defined" if (0 < n_pos < len(y_c)) else "undefined_insufficient_class_support",
            "roc_auc": roc_auc(y_c, s_c),
            "roc_auc_status": "defined" if (n_pos > 0 and n_neg > 0) else "undefined_insufficient_class_support",
            "score_normal": dist_summary(s_c[y_c == 0]) if n_neg else {"n": 0},
            "score_anomalous": dist_summary(s_c[y_c == 1]) if n_pos else {"n": 0},
            "alerts": int(c["tp"] + c["fp"]),
            "share_of_all_alerts": _num(_safe_div(c["tp"] + c["fp"], int(pred.sum()))),
            "share_of_all_anomalous": _num(_safe_div(n_pos, int(np.sum(y == 1)))),
            "argmax_feature_counts": dict(Counter(
                df_scores.iloc[idx]["argmax_feature"].tolist()).most_common()),
        })
    channel_metrics = {
        "artifact": "round_i_u_eval_channel_metrics",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "result_status": RESULT_STATUS,
        "threshold_scope": "single global frozen threshold; no channel-specific threshold or correction",
        "threshold": primary_threshold,
        "n_channels": len(channel_rows),
        "channels": channel_rows,
        "channel_support_note": (
            "Channels with no anomalous (or no normal) evaluation segments have undefined "
            "recall (or FPR); they are reported as null, never as 0 or 1."
        ),
        "worst_recall_channels": sorted(
            [r for r in channel_rows if r["recall"] is not None], key=lambda r: r["recall"])[:3],
        "best_recall_channels": sorted(
            [r for r in channel_rows if r["recall"] is not None], key=lambda r: -r["recall"])[:3],
    }
    write_json(OUT_J / "channel_metrics.json", channel_metrics)
    log(f"channel metrics: {len(channel_rows)} channels")

    # ------------------------------------------------------------------
    # 10. baselines
    # ------------------------------------------------------------------
    log("baselines")
    baseline_entries = []

    # B1: frozen candidate itself (reference)
    baseline_entries.append({
        "baseline_id": "frozen_candidate_primary_s42_A",
        "kind": "reference",
        "description": "Frozen Stage I-U candidate (this evaluation).",
        "comparable": True,
        "comparable_reason": "same segments, same labels, same frozen scoring and threshold",
        "threshold": primary_threshold,
        "threshold_source": f"frozen per-scenario fit {FROZEN_SCENARIO}",
        "metrics": {k: primary_metrics[k] for k in
                    ("confusion", "precision", "recall", "f1", "f0_5", "f2",
                     "pr_auc_average_precision", "roc_auc", "false_positive_rate",
                     "alerts", "alert_rate")},
    })

    # B2: frozen alternative threshold q0.975 on the same calibration half
    thr_975 = fit_threshold_quantile(cal_scores, 0.975)
    m975 = metric_block(y, scores, thr_975)
    baseline_entries.append({
        "baseline_id": "frozen_rule_alt_quantile_q0.975",
        "kind": "frozen_alternative_rule",
        "description": ("Same frozen model, same frozen sigma, only the frozen alternative "
                        "quantile q0.975 (recorded as alternative #1 in "
                        "threshold_selection.json) refit on the same calibration half A."),
        "comparable": True,
        "comparable_reason": "identical scores, identical calibration partition, only the recorded alternative quantile differs",
        "threshold": thr_975,
        "metrics": {k: m975[k] for k in
                    ("confusion", "precision", "recall", "f1", "f0_5", "f2",
                     "pr_auc_average_precision", "roc_auc", "false_positive_rate",
                     "alerts", "alert_rate")},
    })

    # B3: historical strict baseline (q0.99 on mean squared error, 240 validation normals)
    hist_ckpt = audit_files["historical_baseline_checkpoint_s42"]
    hist_scaler = load_json(audit_files["historical_baseline_scaler_s42"])
    hist_model, hist_payload = load_frozen_model(hist_ckpt)
    hist_res_240 = score_residuals(hist_model, mat, cached_ids, hist_scaler)
    hist_scores_240 = (hist_res_240 ** 2).mean(axis=1)
    hist_thr_recomputed = float(np.quantile(hist_scores_240, 0.99, method="linear"))
    hist_rec = [r for r in baseline_repro["historical_baseline_runs"] if r["seed"] == 42][0]
    hist_res_eval = score_residuals(hist_model, mat, eval_ids, hist_scaler)
    hist_scores_eval = (hist_res_eval ** 2).mean(axis=1)
    hist_thr = float(hist_rec["q99_threshold_on_validation_normal"])
    mhist = metric_block(y, hist_scores_eval, hist_thr)
    baseline_entries.append({
        "baseline_id": "historical_strict_baseline_BASE-F0-MSE-Q99_s42",
        "kind": "recoverable_frozen_baseline",
        "description": ("Historical strict baseline reproduced inside the frozen Stage I-U run: "
                        "same F0/MSE architecture and 1014 train normals, early stopping and "
                        "q0.99 threshold on the 240 validation normals, score = mean squared "
                        "reconstruction error."),
        "comparable": True,
        "comparable_reason": "same evaluation segments and labels; frozen artifacts and recorded threshold recovered",
        "threshold": hist_thr,
        "threshold_recomputed_on_240_validation_normals": hist_thr_recomputed,
        "threshold_reproduction_match": abs(hist_thr_recomputed - hist_thr) < 1e-9,
        "checkpoint_sha256": sha256_file(hist_ckpt),
        "checkpoint_sha256_matches_record": sha256_file(hist_ckpt) == hist_rec["checkpoint_sha256"],
        "independence_caveat": (
            "This baseline's early stopping AND q0.99 threshold used all 240 validation "
            "normals, which include the 119 evaluation normals. Its FPR is therefore "
            "in-sample and optimistically biased; it is a reproduction control, not a "
            "fair-FPR competitor."
        ),
        "metrics": {k: mhist[k] for k in
                    ("confusion", "precision", "recall", "f1", "f0_5", "f2",
                     "pr_auc_average_precision", "roc_auc", "false_positive_rate",
                     "alerts", "alert_rate")},
    })

    not_comparable = [
        {"baseline_id": "stage_h_optimization_branch", "reason": "optimization branch; no frozen/recoverable artifact on the same config; transfer forbidden"},
        {"baseline_id": "lab5_reference_0.12", "reason": "0.12 is a historical segment-F2 metric, not a threshold; different protocol; comparable_to_lab5=false"},
        {"baseline_id": "variant_TRN-small-12-6-12", "reason": "different architecture selected post hoc inside the frozen run's variant screen; not the frozen candidate"},
        {"baseline_id": "variant_F0V-core11", "reason": "different feature set; not the frozen candidate"},
        {"baseline_id": "latent_or_hybrid_scoring", "reason": "different scoring families; not the frozen candidate"},
        {"baseline_id": "outer_stability_models", "reason": "trained on different fold partitions; segment coverage differs from the primary evaluation partition"},
    ]

    baseline_comparison = {
        "artifact": "round_i_u_eval_baseline_comparison",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "result_status": RESULT_STATUS,
        "comparison_scope": "only frozen/recoverable baselines on the same 254 evaluation segments and labels",
        "n_evaluation_segments": len(eval_ids),
        "baselines": baseline_entries,
        "not_comparable": not_comparable,
        "ranking_by_f2": sorted(
            [{"baseline_id": b["baseline_id"], "f2": b["metrics"]["f2"],
              "recall": b["metrics"]["recall"], "precision": b["metrics"]["precision"],
              "false_positive_rate": b["metrics"]["false_positive_rate"]}
             for b in baseline_entries], key=lambda r: -(r["f2"] or -1)),
        "no_ensembles": True,
        "note": ("The historical baseline has an in-sample threshold/FPR advantage and the "
                 "q0.975 variant trades recall for precision; neither is a tuned competitor. "
                 "The ordering above is descriptive only: the frozen q0.98 candidate remains the "
                 "pre-registered rule, and no baseline or alternative is promoted here."),
    }
    write_json(OUT_J / "baseline_comparison.json", baseline_comparison)
    log("baselines written")

    # ------------------------------------------------------------------
    # 11. paired bootstrap (primary: frozen Stage A unit; sensitivity: coarse chunks)
    # ------------------------------------------------------------------
    log("paired bootstrap")
    # Stage A's frozen block rule merges only overlapping/touching intervals; the population
    # contains no such pairs, so every frozen block is a singleton and the declared
    # independence unit is the segment.  Coarser per-channel chunks exist in the nested split
    # only as descriptive assignment units whose per-segment membership is not unambiguously
    # reconstructible from frozen artifacts, so no invented grouping is used here.
    stage_a_block = np.asarray([str(meta.loc[s, "block_id"]) for s in eval_ids])  # FB***** singletons

    candidates = {
        "frozen_candidate_primary_s42_A": (scores, primary_threshold),
        "frozen_rule_alt_quantile_q0.975": (scores, thr_975),
        "historical_strict_baseline_BASE-F0-MSE-Q99_s42": (hist_scores_eval, hist_thr),
    }
    METRIC_KEYS = ("f1", "f2", "recall", "precision", "fpr", "pr_auc", "roc_auc")
    FIELD = {"f1": "f1", "f2": "f2", "recall": "recall", "precision": "precision",
             "fpr": "false_positive_rate", "pr_auc": "pr_auc_average_precision",
             "roc_auc": "roc_auc"}

    def boot_metrics(score_vec: np.ndarray, thr: float) -> Dict[str, float]:
        mb = metric_block(y, score_vec, thr)
        return {k: mb[FIELD[k]] for k in METRIC_KEYS}

    point = {k: boot_metrics(s, t) for k, (s, t) in candidates.items()}

    def run_bootstrap(group_labels: np.ndarray) -> dict:
        groups = sorted(set(group_labels.tolist()))
        gidx = {g: i for i, g in enumerate(groups)}
        g_arr = np.asarray([gidx[g] for g in group_labels])
        members = [np.where(g_arr == i)[0] for i in range(len(groups))]
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        draws = {k: defaultdict(list) for k in candidates}
        n_eff = 0
        for _ in range(BOOTSTRAP_N):
            pick = rng.integers(0, len(groups), size=len(groups))
            seg_sel = np.concatenate([members[b] for b in pick]) if len(pick) else np.array([], dtype=int)
            if len(seg_sel) == 0:
                continue
            yb = y[seg_sel]
            if yb.sum() == 0 or yb.sum() == len(yb):
                continue
            n_eff += 1
            for k, (s, t) in candidates.items():
                mb = metric_block(yb, s[seg_sel], t)
                for mk in METRIC_KEYS:
                    draws[k][mk].append(mb[FIELD[mk]])

        def ci(vals: List[Optional[float]]) -> dict:
            arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
            if len(arr) == 0:
                return {"n_valid": 0}
            return {"n_valid": int(len(arr)),
                    "mean": _num(float(arr.mean())),
                    "ci95_low": _num(float(np.quantile(arr, 0.025))),
                    "ci95_high": _num(float(np.quantile(arr, 0.975)))}

        primary_ci = {mk: ci(draws["frozen_candidate_primary_s42_A"][mk]) for mk in METRIC_KEYS}
        deltas = {}
        for k in candidates:
            if k == "frozen_candidate_primary_s42_A":
                continue
            d = {}
            for mk in METRIC_KEYS:
                base_vals = np.asarray(draws["frozen_candidate_primary_s42_A"][mk], dtype=np.float64)
                other = np.asarray(draws[k][mk], dtype=np.float64)
                n = min(len(base_vals), len(other))
                diff = base_vals[:n] - other[:n]
                diff = diff[np.isfinite(diff)]
                pv = point["frozen_candidate_primary_s42_A"][mk]
                ov = point[k][mk]
                d[mk] = {
                    "point_delta": _num(None if (pv is None or ov is None) else pv - ov),
                    "mean_delta": _num(float(diff.mean())) if len(diff) else None,
                    "ci95_low": _num(float(np.quantile(diff, 0.025))) if len(diff) else None,
                    "ci95_high": _num(float(np.quantile(diff, 0.975))) if len(diff) else None,
                    "n_valid": int(len(diff)),
                    "direction": "candidate_minus_baseline",
                }
            deltas[k] = d
        sizes = [len(m) for m in members]
        return {
            "n_groups": len(groups),
            "group_size_min": int(min(sizes)),
            "group_size_max": int(max(sizes)),
            "group_size_mean": _num(float(np.mean(sizes))),
            "n_resamples_effective": n_eff,
            "primary_ci": primary_ci,
            "paired_deltas": deltas,
        }

    boot_primary = run_bootstrap(stage_a_block)
    n_blocks = boot_primary["n_groups"]

    bootstrap_comparison = {
        "artifact": "round_i_u_eval_bootstrap_comparison",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "result_status": RESULT_STATUS,
        "method": {
            "scheme": "paired bootstrap, percentile 95% CI",
            "independent_unit": "segment (frozen Stage A block rule yields singleton blocks)",
            "n_groups": n_blocks,
            "unit_rationale": (
                "The frozen Stage A rule merges only overlapping or touching intervals; the "
                "population contains no such pairs, so every frozen block is a singleton and "
                "the declared independence unit is the segment. Coarser per-channel chunks in "
                "the nested split are marked descriptive only, and their per-segment membership "
                "cannot be reconstructed unambiguously from frozen artifacts, so no invented "
                "grouping is used."
            ),
            "n_segments": int(len(eval_ids)),
            "n_resamples_requested": BOOTSTRAP_N,
            "seed": BOOTSTRAP_SEED,
            "resampling": "segments drawn with replacement",
            "paired": True,
            "conditional": True,
            "independence_confirmed": False,
            "independence_note": (
                "Stage A records temporal_independence_established=false and "
                "statistical_independence_established=false. All intervals here are conditional "
                "descriptive uncertainty, not valid inferential confidence intervals. "
                "Within-channel temporal dependence is not captured by this unit."
            ),
            "undefined_handling": "resamples with a single class are dropped; n_valid reported per metric",
        },
        "point_estimates": point,
        "primary_ci": boot_primary["primary_ci"],
        "paired_deltas": boot_primary["paired_deltas"],
        "group_structure": {
            "n_groups": boot_primary["n_groups"],
            "group_size_min": boot_primary["group_size_min"],
            "group_size_mean": boot_primary["group_size_mean"],
            "group_size_max": boot_primary["group_size_max"],
            "n_resamples_effective": boot_primary["n_resamples_effective"],
        },
        "holdout_used": False,
    }
    write_json(OUT_J / "bootstrap_comparison.json", bootstrap_comparison)
    log(f"bootstrap done: {boot_primary['n_resamples_effective']}/{BOOTSTRAP_N} effective "
        f"resamples over {n_blocks} singleton groups")

    # ------------------------------------------------------------------
    # 12. error analysis
    # ------------------------------------------------------------------
    log("error analysis")
    tp_idx = [i for i in range(len(y)) if y[i] == 1 and pred[i] == 1]
    fn_idx = [i for i in range(len(y)) if y[i] == 1 and pred[i] == 0]
    fp_idx = [i for i in range(len(y)) if y[i] == 0 and pred[i] == 1]
    tn_idx = [i for i in range(len(y)) if y[i] == 0 and pred[i] == 0]

    def seg_record(i: int) -> dict:
        return {
            "segment_id": int(eval_ids[i]),
            "channel": str(meta.loc[eval_ids[i], "channel"]),
            "block_id": str(meta.loc[eval_ids[i], "block_id"]),
            "outer_fold": str(meta.loc[eval_ids[i], "outer_fold"]),
            "score": _num(float(scores[i])),
            "threshold": primary_threshold,
            "margin": _num(float(scores[i] - primary_threshold)),
            "ratio_to_threshold": _num(float(scores[i] / primary_threshold)),
            "argmax_feature": retained[int(top_idx[i, 0])],
            "top3_features": [retained[int(j)] for j in top_idx[i, :3]],
            "top3_abs_std": [_num(float(abs_std[i, j])) for j in top_idx[i, :3]],
        }

    argmax_by_class = {}
    for name, idxs in (("tp", tp_idx), ("fn", fn_idx), ("fp", fp_idx), ("tn", tn_idx)):
        argmax_by_class[name] = {
            "n": len(idxs),
            "feature_counts": dict(Counter(
                df_scores.iloc[idxs]["argmax_feature"].tolist()).most_common()) if idxs else {},
        }
    # normalised feature-level excess for TP vs TN
    feat_excess = {}
    for j, c in enumerate(retained):
        feat_excess[c] = {
            "mean_abs_std_tp": _num(float(abs_std[tp_idx, j].mean())) if tp_idx else None,
            "mean_abs_std_fn": _num(float(abs_std[fn_idx, j].mean())) if fn_idx else None,
            "mean_abs_std_fp": _num(float(abs_std[fp_idx, j].mean())) if fp_idx else None,
            "mean_abs_std_tn": _num(float(abs_std[tn_idx, j].mean())) if tn_idx else None,
            "sigma": _num(float(sigma[j])),
        }

    # outer-fold level aggregation is not meaningful here: the segment meta records the last
    # cross-fitting fold a segment belongs to, so every evaluation segment maps to one fold.
    # Use score bands instead, which show where the missed anomalies sit relative to the
    # frozen threshold.
    band_edges = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, float("inf")]
    band_labels = ["<0.25x", "0.25-0.5x", "0.5-0.75x", "0.75-1.0x", "1.0-1.5x",
                   "1.5-2.0x", ">2.0x"]
    ratio = scores / primary_threshold
    band_rows = []
    for lo, hi, lab in zip(band_edges[:-1], band_edges[1:], band_labels):
        idxs = [i for i in range(len(y)) if lo <= ratio[i] < hi]
        if not idxs:
            continue
        yb = y[idxs]
        pb = pred[idxs]
        band_rows.append({
            "score_band_x_threshold": lab,
            "n_segments": len(idxs),
            "n_anomalous": int(yb.sum()),
            "n_normal": int((yb == 0).sum()),
            "alerts": int(pb.sum()),
            "tp": int(np.sum((yb == 1) & (pb == 1))),
            "fp": int(np.sum((yb == 0) & (pb == 1))),
            "fn": int(np.sum((yb == 1) & (pb == 0))),
            "share_of_anomalous": _num(_safe_div(int(yb.sum()), int(np.sum(y == 1)))),
        })
    block_rows = band_rows

    error_analysis = {
        "artifact": "round_i_u_eval_error_analysis",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "result_status": RESULT_STATUS,
        "threshold": primary_threshold,
        "counts": {"tp": len(tp_idx), "fp": len(fp_idx), "fn": len(fn_idx), "tn": len(tn_idx)},
        "missed_anomalous": [seg_record(i) for i in sorted(fn_idx, key=lambda i: -scores[i])],
        "detected_anomalous": [seg_record(i) for i in sorted(tp_idx, key=lambda i: -scores[i])],
        "false_positives": [seg_record(i) for i in sorted(fp_idx, key=lambda i: -scores[i])],
        "closest_to_threshold": {
            "anomalous_below": [seg_record(i) for i in
                                sorted(fn_idx, key=lambda i: -scores[i])[:10]],
            "normal_above": [seg_record(i) for i in
                             sorted(fp_idx, key=lambda i: scores[i])[:10]],
        },
        "argmax_feature_by_outcome": argmax_by_class,
        "feature_excess_by_outcome": feat_excess,
        "score_bands": {
            "unit": "score / frozen_threshold ratio band",
            "n_bands": len(block_rows),
            "note": ("Shows where missed anomalies sit relative to the frozen operating point; "
                     "bands are descriptive and do not define a second threshold."),
            "rows": block_rows,
        },
        "label_usage": "labels used only to partition post-hoc errors; predictions were fixed before labels were read",
        "holdout_used": False,
    }
    write_json(OUT_J / "error_analysis.json", error_analysis)

    # ------------------------------------------------------------------
    # 13. inventory after + audit report
    # ------------------------------------------------------------------
    log("inventory after")
    inv_after = inventory()
    inv_cmp = compare_inventory(inv_before, inv_after)
    log(f"inventory after: {inv_cmp['n_after']} files, unchanged={inv_cmp['unchanged']}")

    output_files = {}
    for p in sorted(OUT_J.glob("*")) + sorted(OUT_R.glob("*")):
        if p.is_file():
            output_files[str(p.relative_to(ROOT))] = {
                "size": int(p.stat().st_size), "sha256": sha256_file(p)}

    audit_report = {
        "artifact": "round_i_u_eval_audit_report",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "result_status": RESULT_STATUS,
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "status": None,  # filled below
        "audit": {
            "frozen_manifest_present": manifest_present,
            "input_audit_pass": input_audit["pass"],
            "frozen_artifact_verification_pass": verification["pass"],
            "evaluation_manifest_pass": evaluation_manifest["pass"],
            "model_checkpoint_sha256": ckpt_sha,
            "model_checkpoint_sha256_matches_stage_i_u_record": ckpt_check["match"],
            "scaler_sha256_lf_canonical": scaler_sha_lf,
            "scaler_sha256_matches_stage_i_u_record": scaler_check["match"],
            "rule_sha256": rule_sha_recomputed,
            "rule_sha256_matches_stage_i_u_manifest": rule_checks["all_equal"],
            "threshold_frozen": primary_threshold,
            "threshold_recomputed": verification["threshold"]["recomputed_value"],
            "threshold_reproduction_match": abs(verification["threshold"]["recomputed_value"]
                                                - primary_threshold) < 1e-12,
            "all_30_frozen_scenarios_reproduced": verification["scenario_reconstruction"]["all_match_1e_12"],
            "split_counts_match": input_audit["split_integrity"]["all_pass"],
            "segment_ids_match_frozen_split": (
                split_checks["validation_normal_ids_sha_match"]
                and split_checks["validation_anomalous_ids_sha_match"]
                and split_checks["train_normal_ids_sha_match"]),
            "no_holdout_in_evaluation_selection": bool(
                overlap_checks["eval_ids_subset_of_contract_validation"]
                and not (holdout_flags["used"] or holdout_flags["features_read"]
                         or holdout_flags["labels_read"])
            ),
            "no_holdout_in_evaluation_selection_note": (
                "Holdout IDs are withheld (`ids_included=[]`, count=392), so the ID-overlap test "
                "is vacuous. Evidence used instead: holdout.used/features_read/labels_read = "
                "false; the evaluation set is a subset of the Stage B contract validation lists; "
                "only the 254 evaluation IDs are written to outputs."
            ),
            "no_excluded_or_invalid_segments": (
                overlap_checks["eval_disjoint_from_mode_b"]
                and overlap_checks["eval_disjoint_from_cadc0884"]
                and overlap_checks["eval_disjoint_from_anomalous_train"]),
            "no_branch_mixing": True,
            "branch_mixing_evidence": {
                "loaded_from_unsupervised_branch_only": True,
                "stage_h_paths_loaded": [],
                "stage_i_u_clean_used": False,
                "stage_i_u_clean_note": clean_check["clean_run_note"],
            },
            "scores_reproducible": verification["inference_reproducibility"]["repeat_inference_bit_identical"]
            and verification["inference_reproducibility"]["frozen_cached_residual_bit_identical"],
            "prediction_sha256": pred_sha,
            "scores_sha256": scores_sha,
        },
        "label_and_holdout_usage": {
            "labels_loaded": True,
            "labels_loaded_at_utc": LABELS_LOADED_AT,
            "labels_loaded_after_predictions_written": True,
            "predictions_sha256_before_labels": pred_sha,
            "labels_used_for_decisions": False,
            "labels_used_for": "post-prediction metrics, error partitioning, channel metrics",
            "holdout_loaded": False,
            "holdout_scored": False,
            "holdout_used_in_selection": False,
            "holdout_ids_withheld_in_frozen_manifest": holdout_ids_withheld,
            "holdout_count": holdout_count,
        },
        "historical_artifact_inventory": {
            "before": inv_cmp["n_before"],
            "after": inv_cmp["n_after"],
            "changed": inv_cmp["changed"],
            "added": inv_cmp["added"],
            "unchanged": inv_cmp["unchanged"],
            "scope": ("json/opssat_ad_ae_optimization_v3/**, json/opssat_ad_ae_improvement/**, "
                      "reports/opssat_ad_ae_optimization_v3/**, split_assignment.json, "
                      "confirmed_normal_v2.json, final_summary.json, dataset.csv, segments.csv"),
        },
        "outputs": output_files,
        "limitations": [
            "development_diagnostic: the validation split participated in earlier development "
            "and in the frozen run's normal-only 30-scenario selection evidence, so this is not "
            "independent external validation.",
            "The evaluation normals are the complementary half of the frozen calibration split, "
            "not an untouched partition; they were never used for this threshold/sigma fit, but "
            "they were part of the label-blind selection evidence.",
            "Only one frozen configuration (seed 42, direction A) is the primary result; the six "
            "frozen primary scenarios are reported as a label-blind sensitivity block, not as a "
            "selection procedure.",
            "No point-level metrics: the candidate produces no timestep-level scores.",
            "Bootstrap intervals are conditional: temporal/statistical independence is not "
            "established in Stage A, and the bootstrap unit is the segment because the frozen "
            "block rule yields singleton blocks.",
            "The historical baseline has an in-sample threshold and early-stopping advantage on "
            "the same 240 validation normals.",
            "The 392-segment holdout remains closed; no unbiased final estimate exists.",
        ],
    }

    critical_ok = (input_audit["pass"] and verification["pass"]
                   and evaluation_manifest["pass"] and inv_cmp["unchanged"])
    audit_report["status"] = "pass_with_limitations" if critical_ok else "fail"
    audit_report["status_reason"] = (
        "All mandatory audits passed and historical artifacts are unchanged; the result is "
        "development_diagnostic because validation data participated in development."
        if critical_ok else "A critical audit or the historical-artifact inventory check failed."
    )
    write_json(OUT_J / "audit_report.json", audit_report)

    # ------------------------------------------------------------------
    # 14. reports
    # ------------------------------------------------------------------
    log("reports")
    md = build_report(
        audit_report=audit_report, input_audit=input_audit, verification=verification,
        evaluation_manifest=evaluation_manifest, segment_metrics=segment_metrics,
        channel_metrics=channel_metrics, baseline_comparison=baseline_comparison,
        bootstrap_comparison=bootstrap_comparison, error_analysis=error_analysis,
        point_metrics=point_metrics, log_lines=log_lines,
    )
    md_path = OUT_R / "stage_i_u_eval_final_report.md"
    with open(md_path, "w", encoding="utf-8", newline="") as f:
        f.write(md)
    html_path = OUT_R / "stage_i_u_eval_final_report.html"
    with open(html_path, "w", encoding="utf-8", newline="") as f:
        f.write(md_to_html(md, "Stage I-U-Eval v1.0 — diagnostic evaluation"))

    elapsed = time.perf_counter() - t_start
    log(f"{STAGE}: done in {elapsed:.1f}s status={audit_report['status']}")

    # refresh the audit report's output hashes now that the reports exist
    out2 = {}
    for p in sorted(OUT_J.glob("*")) + sorted(OUT_R.glob("*")):
        if p.is_file():
            out2[str(p.relative_to(ROOT))] = {"size": int(p.stat().st_size),
                                              "sha256": sha256_file(p)}
    audit_report["outputs"] = out2
    audit_report["runtime_sec"] = _num(elapsed, 3)
    write_json(OUT_J / "audit_report.json", audit_report)
    return audit_report


# ---------------------------------------------------------------------------
# report rendering
# ---------------------------------------------------------------------------
def _fmt(x: Any, nd: int = 4) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def build_report(**kw) -> str:
    a = kw["audit_report"]
    ia = kw["input_audit"]
    v = kw["verification"]
    em = kw["evaluation_manifest"]
    sm = kw["segment_metrics"]
    cm = kw["channel_metrics"]
    bc = kw["baseline_comparison"]
    bs = kw["bootstrap_comparison"]
    ea = kw["error_analysis"]
    pm = kw["point_metrics"]

    p = sm["primary"]
    conf = p["confusion"]
    L: List[str] = []
    L.append("# Stage I-U-Eval v1.0 — label-based diagnostic evaluation")
    L.append("")
    L.append(f"**Status: `{a['status']}`**  ·  result class: `{sm['result_status']}`  ·  "
             f"`comparable_to_lab5 = false`  ·  holdout: **closed**")
    L.append("")
    L.append(f"Generated {a['created_at_utc']} · frozen candidate "
             f"`{ia['frozen_candidate']['directory']}` · rule SHA-256 "
             f"`{v['rule_identity']['recomputed_rule_sha256']}`")
    L.append("")
    L.append("> This is a **development diagnostic**, not independent external validation. "
             "Validation data participated in earlier development and in the frozen run's "
             "normal-only selection evidence. Nothing here proves AE superiority over any "
             "other method, and the 392-segment holdout was never opened.")
    L.append("")

    L.append("## 0. Headline")
    L.append("")
    cs = sm["calibration_partition_sensitivity"]
    L.append(f"- On **{sm['n_segments']}** evaluation segments ({sm['n_normal']} normal / "
             f"{sm['n_anomalous']} anomalous) the frozen operating point raises "
             f"**{p['alerts']}** alerts: **{conf['tp']} TP, {conf['fp']} FP, {conf['fn']} FN**. "
             f"Recall **{_fmt(p['recall'])}**, precision **{_fmt(p['precision'])}**, "
             f"F2 **{_fmt(p['f2'])}**.")
    L.append(f"- Ranking is far better than the operating point: PR-AUC "
             f"**{_fmt(p['pr_auc_average_precision'])}**, ROC-AUC **{_fmt(p['roc_auc'])}**. "
             f"The frozen threshold ({v['threshold']['value']:.3f}) sits well above the highest "
             f"evaluation-normal score "
             f"({sm['score_distributions']['normal']['max']:.3f}), so almost all misses are "
             f"threshold placement, not ranking.")
    L.append(f"- The operating point is unstable across the frozen fits: the mirrored fit "
             f"`{cs['mirror_scenario']}` reaches recall {_fmt(cs['recall_B'])} at FPR "
             f"{_fmt(cs['fpr_B'])}, and across the six frozen primary fits recall spans "
             f"{_fmt(sm['frozen_rule_stability']['summary']['recall_min'])}–"
             f"{_fmt(sm['frozen_rule_stability']['summary']['recall_max'])}. "
             f"Per-feature sigma fitted on the mirrored half spans "
             f"{_fmt(cs['sigma_ratio_B_over_A']['min'],2)}–"
             f"{_fmt(cs['sigma_ratio_B_over_A']['max'],2)}x of the primary fit "
             f"(median {_fmt(cs['sigma_ratio_B_over_A']['median'],2)}x).")
    L.append(f"- Recoverable baselines on the same segments: historical q0.99 strict baseline "
             f"recall {_fmt(bc['baselines'][2]['metrics']['recall'])}, frozen q0.975 alternative "
             f"recall {_fmt(bc['baselines'][1]['metrics']['recall'])}.")
    L.append("")
    L.append("## 1. Audit")
    L.append("")
    L.append("| Check | Result |")
    L.append("| --- | --- |")
    rows = [
        ("Frozen candidate manifest present", a["audit"]["frozen_manifest_present"]),
        ("Input / split integrity audit", a["audit"]["input_audit_pass"]),
        ("Frozen artifact verification", a["audit"]["frozen_artifact_verification_pass"]),
        ("Evaluation manifest checks", a["audit"]["evaluation_manifest_pass"]),
        ("Model checkpoint SHA-256 matches Stage I-U record", a["audit"]["model_checkpoint_sha256_matches_stage_i_u_record"]),
        ("Scaler SHA-256 matches Stage I-U record", a["audit"]["scaler_sha256_matches_stage_i_u_record"]),
        ("Rule SHA-256 matches Stage I-U manifest", a["audit"]["rule_sha256_matches_stage_i_u_manifest"]),
        ("Frozen threshold reproduced exactly", a["audit"]["threshold_reproduction_match"]),
        ("All 30 frozen scenario thresholds reproduced", a["audit"]["all_30_frozen_scenarios_reproduced"]),
        ("Split counts and segment IDs match", a["audit"]["segment_ids_match_frozen_split"]),
        ("No holdout in evaluation selection", a["audit"]["no_holdout_in_evaluation_selection"]),
        ("No excluded / invalid segments", a["audit"]["no_excluded_or_invalid_segments"]),
        ("No branch mixing (unsupervised only)", a["audit"]["no_branch_mixing"]),
        ("Scores reproducible (bit-identical)", a["audit"]["scores_reproducible"]),
        ("Historical artifacts unchanged", a["historical_artifact_inventory"]["unchanged"]),
    ]
    for k, val in rows:
        L.append(f"| {k} | {'PASS' if val else '**FAIL**'} |")
    L.append("")
    L.append(f"Historical artifact inventory: **{a['historical_artifact_inventory']['before']} → "
             f"{a['historical_artifact_inventory']['after']}** files, "
             f"changed={len(a['historical_artifact_inventory']['changed'])}, "
             f"added={len(a['historical_artifact_inventory']['added'])}.")
    L.append("")
    if ia["split_integrity"]["holdout_closure_evidence"]["holdout_ids_withheld"]:
        L.append("Holdout closure: the frozen manifest withholds the 392 holdout segment IDs "
                 "(`ids_included = []`), so ID-level overlap is **not testable** and is reported "
                 "as vacuous. Closure rests on `used=false`, `features_read=false`, "
                 "`labels_read=false`, the evaluation set being a subset of the Stage B contract "
                 "validation lists, and no non-evaluation IDs being written to outputs.")
        L.append("")

    L.append("## 2. Frozen artifacts")
    L.append("")
    L.append("| Artifact | SHA-256 | Note |")
    L.append("| --- | --- | --- |")
    L.append(f"| checkpoint `{FROZEN_MODEL}__final__s{FROZEN_SEED}.pt` | `{v['checkpoint']['sha256_file']}` | matches Stage I-U record |")
    L.append(f"| scaler `{FROZEN_MODEL}__s{FROZEN_SEED}.json` | `{v['scaler']['sha256_lf_canonical']}` | LF-canonical hash matches record; on-disk CRLF only |")
    L.append(f"| frozen rule spec | `{v['rule_identity']['recomputed_rule_sha256']}` | canonical JSON hash |")
    L.append("")
    L.append(f"- Architecture `{v['model']['architecture_hidden']}`, loss `{v['model']['loss']}`, "
             f"parameters `{v['model']['n_parameters']}`, epochs `{v['model']['extra']['epochs']}`.")
    L.append(f"- Scaler fit on **{v['scaler']['n_fit']} train-normal** segments "
             f"(ids SHA-256 `{v['scaler']['fit_ids_sha256']}`), {len(v['scaler']['retained_columns'])} features retained.")
    L.append(f"- Threshold `{v['threshold']['value']:.12f}` = q0.98 of `{SCORING_NAME}` on the "
             f"**{v['threshold']['fit_size']} calibration-half** normals (scenario `{FROZEN_SCENARIO}`).")
    L.append(f"- Mean threshold over the 30 frozen scenarios: `{v['threshold']['mean_over_30_frozen_scenarios']:.6f}` "
             f"(manifest `{FROZEN_THRESHOLD_MEAN:.6f}`) — the mean is a summary statistic and is **not** used as the decision threshold.")
    L.append(f"- Repeated inference: max |Δ| = `{v['inference_reproducibility']['repeat_inference_max_abs_diff']}`; "
             f"against frozen cached residuals: `{v['inference_reproducibility']['frozen_cached_residual_max_abs_diff']}`.")
    L.append("")

    L.append("## 3. Evaluation set")
    L.append("")
    L.append("| Partition | Role | Segments |")
    L.append("| --- | --- | --- |")
    L.append(f"| Frozen calibration half A | sigma + q0.98 threshold fit | {em['design']['calibration_partition']['n']} normals |")
    L.append(f"| Complementary evaluation half B | evaluation (normal) | {em['design']['evaluation_partition']['normal']['n']} |")
    L.append(f"| Validation anomalous | evaluation (anomalous) | {em['design']['evaluation_partition']['anomalous']['n']} |")
    L.append(f"| **Total evaluated** | | **{em['design']['evaluation_partition']['total']}** |")
    L.append("")
    L.append(f"Decision rule: `prediction = score > {v['threshold']['value']:.12f}` "
             f"(strict). No label, refit, recalibration, alpha change, or channel correction.")
    L.append("")
    L.append(f"Exclusion checks (mode_b=53, cadc0884=158, anomalous_train=153, holdout=392): "
             f"all {'PASS' if em['overlap_and_exclusion_checks']['all_pass'] else 'FAIL'}.")
    L.append("")

    L.append("## 4. Segment metrics (primary frozen configuration)")
    L.append("")
    L.append("| TP | FP | TN | FN | Precision | Recall | F1 | F0.5 | F2 | PR-AUC | ROC-AUC |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    L.append(f"| {conf['tp']} | {conf['fp']} | {conf['tn']} | {conf['fn']} | "
             f"{_fmt(p['precision'])} | {_fmt(p['recall'])} | {_fmt(p['f1'])} | "
             f"{_fmt(p['f0_5'])} | {_fmt(p['f2'])} | {_fmt(p['pr_auc_average_precision'])} | "
             f"{_fmt(p['roc_auc'])} |")
    L.append("")
    L.append(f"- Detected anomalous share: **{_fmt(sm['detected_anomalous_share'])}** "
             f"({conf['tp']}/{sm['n_anomalous']}); missed: {_fmt(sm['missed_anomalous_share'])}.")
    L.append(f"- False positives on normal: **{conf['fp']}/{sm['n_normal']}** "
             f"(FPR {_fmt(p['false_positive_rate'])}, 95% CP CI "
             f"{p['false_positive_rate_ci95_clopper_pearson']}).")
    L.append(f"- Recall 95% CP CI: {p['recall_ci95_clopper_pearson']}; "
             f"precision 95% CP CI: {p['precision_ci95_clopper_pearson']}.")
    L.append(f"- Alerts: {p['alerts']} of {p['n']} segments (alert rate {_fmt(p['alert_rate'])}).")
    L.append("")
    L.append("Score distributions:")
    L.append("")
    L.append("| Class | n | median | mean | IQR | p05 | p95 | min | max |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for cls in ("normal", "anomalous", "all"):
        d = sm["score_distributions"][cls]
        L.append(f"| {cls} | {d['n']} | {_fmt(d['median'])} | {_fmt(d['mean'])} | {_fmt(d['iqr'])} | "
                 f"{_fmt(d['quantiles']['0.05'])} | {_fmt(d['quantiles']['0.95'])} | "
                 f"{_fmt(d['min'])} | {_fmt(d['max'])} |")
    L.append("")
    L.append(f"Calibration-half in-sample exceedances at the frozen threshold: "
             f"{sm['score_distributions']['calibration_half_normal']['exceedances_at_threshold']}"
             f"/{sm['score_distributions']['calibration_half_normal']['n']}.")
    L.append("")
    L.append("### Frozen-rule stability (secondary, label-blind)")
    L.append("")
    L.append("| Scenario | seed | thr | TP | FP | FN | TN | Recall | FPR | F2 |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in sm["frozen_rule_stability"]["rows"]:
        tag = " **(primary)**" if r["is_primary_evaluation_config"] else ""
        L.append(f"| {r['scenario_id']}{tag} | {r['model_seed']} | {_fmt(r['threshold'],3)} | "
                 f"{r['tp']} | {r['fp']} | {r['fn']} | {r['tn']} | {_fmt(r['recall'])} | "
                 f"{_fmt(r['false_positive_rate'])} | {_fmt(r['f2'])} |")
    L.append("")
    s = sm["frozen_rule_stability"]["summary"]
    L.append(f"Across the 6 frozen primary fits: F2 {_fmt(s['f2_min'])}–{_fmt(s['f2_max'])} "
             f"(mean {_fmt(s['f2_mean'])}), recall {_fmt(s['recall_min'])}–{_fmt(s['recall_max'])}, "
             f"FPR {_fmt(s['fpr_min'])}–{_fmt(s['fpr_max'])}. "
             "These are not ensembles and were not used to pick the primary configuration.")
    L.append("")

    L.append("## 5. Point-level metrics")
    L.append("")
    L.append(f"`{pm['status']}` — {pm['reason']}")
    L.append("")

    L.append("## 6. Per-channel metrics (single global threshold)")
    L.append("")
    L.append("| Channel | n | anom | TP | FP | FN | Recall | FPR | Precision | F2 |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in cm["channels"]:
        L.append(f"| {r['channel']} | {r['n_segments']} | {r['n_anomalous']} | {r['confusion']['tp']} | "
                 f"{r['confusion']['fp']} | {r['confusion']['fn']} | "
                 f"{_fmt(r['recall'])} | {_fmt(r['false_positive_rate'])} | "
                 f"{_fmt(r['precision'])} | {_fmt(r['f2'])} |")
    L.append("")
    L.append("Channels without positive (or negative) support report `n/a`, never 0 or 1. "
             "No channel-specific threshold, weight, or correction is applied.")
    L.append("")

    L.append("## 7. Baseline comparison")
    L.append("")
    L.append("| Baseline | TP | FP | FN | Precision | Recall | F1 | F2 | PR-AUC | FPR | Comparable |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for b in bc["baselines"]:
        m = b["metrics"]
        L.append(f"| `{b['baseline_id']}` | {m['confusion']['tp']} | {m['confusion']['fp']} | "
                 f"{m['confusion']['fn']} | {_fmt(m['precision'])} | {_fmt(m['recall'])} | "
                 f"{_fmt(m['f1'])} | {_fmt(m['f2'])} | {_fmt(m['pr_auc_average_precision'])} | "
                 f"{_fmt(m['false_positive_rate'])} | {'yes' if b['comparable'] else 'no'} |")
    L.append("")
    L.append("Not comparable: " + "; ".join(f"`{x['baseline_id']}`" for x in bc["not_comparable"]) + ".")
    L.append("")
    L.append("The historical baseline's threshold and early stopping used all 240 validation "
             "normals (including the evaluation half), so its FPR is in-sample and optimistic.")
    L.append("")
    L.append("The q0.975 alternative has a slightly higher F2 descriptively, but the frozen "
             "q0.98 candidate remains the pre-registered rule: nothing is switched, promoted, "
             "or re-selected on the basis of these labels.")
    L.append("")

    L.append("## 8. Paired bootstrap")
    L.append("")
    bm = bs["method"]
    L.append(f"{bs['group_structure']['n_resamples_effective']}/"
             f"{bm['n_resamples_requested']} effective resamples over "
             f"{bs['group_structure']['n_groups']} groups "
             f"(unit: {bm['independent_unit']}), seed {bm['seed']}, "
             "percentile 95% CI. **Conditional**: independence is not established "
             "(Stage A records `temporal_independence_established=false`).")
    L.append("")
    L.append(bm["unit_rationale"])
    L.append("")
    L.append("| Metric | Point | Bootstrap mean | 95% CI |")
    L.append("| --- | --- | --- | --- |")
    for mk in ("recall", "precision", "f1", "f2", "fpr", "pr_auc", "roc_auc"):
        c = bs["primary_ci"][mk]
        L.append(f"| {mk} | {_fmt(bs['point_estimates']['frozen_candidate_primary_s42_A'][mk])} | "
                 f"{_fmt(c.get('mean'))} | [{_fmt(c.get('ci95_low'))}, {_fmt(c.get('ci95_high'))}] |")
    L.append("")
    L.append("Paired deltas (candidate − baseline):")
    L.append("")
    L.append("| Baseline | ΔF2 [95% CI] | ΔRecall [95% CI] | ΔFPR [95% CI] |")
    L.append("| --- | --- | --- | --- |")
    for k, d in bs["paired_deltas"].items():
        L.append(f"| `{k}` | {_fmt(d['f2']['point_delta'])} "
                 f"[{_fmt(d['f2']['ci95_low'])}, {_fmt(d['f2']['ci95_high'])}] | "
                 f"{_fmt(d['recall']['point_delta'])} "
                 f"[{_fmt(d['recall']['ci95_low'])}, {_fmt(d['recall']['ci95_high'])}] | "
                 f"{_fmt(d['fpr']['point_delta'])} "
                 f"[{_fmt(d['fpr']['ci95_low'])}, {_fmt(d['fpr']['ci95_high'])}] |")
    L.append("")
    L.append("Within-channel temporal dependence is not captured by this unit; the intervals "
             "should be read as conditional descriptive uncertainty.")
    L.append("")

    L.append("## 9. Error analysis")
    L.append("")
    L.append(f"- Missed anomalous: **{ea['counts']['fn']}** of {sm['n_anomalous']}; "
             f"false positives: **{ea['counts']['fp']}** of {sm['n_normal']}.")
    L.append(f"- Score bands (score / threshold): " +
             ", ".join(f"{r['score_band_x_threshold']}: {r['n_anomalous']} anom / "
                       f"{r['n_normal']} norm" for r in ea["score_bands"]["rows"]) + ".")
    L.append("")
    L.append("Ten highest-scoring missed anomalies (closest to the threshold):")
    L.append("")
    L.append("| Segment | Channel | Score | Margin | Ratio | Top feature |")
    L.append("| --- | --- | --- | --- | --- | --- |")
    for r in ea["missed_anomalous"][:10]:
        L.append(f"| {r['segment_id']} | {r['channel']} | {_fmt(r['score'],3)} | "
                 f"{_fmt(r['margin'],3)} | {_fmt(r['ratio_to_threshold'],3)} | {r['argmax_feature']} |")
    L.append("")
    L.append("Argmax-feature profile by outcome:")
    L.append("")
    L.append("| Outcome | n | Most frequent argmax features |")
    L.append("| --- | --- | --- |")
    for k in ("tp", "fn", "fp", "tn"):
        d = ea["argmax_feature_by_outcome"][k]
        top = ", ".join(f"{f} ({c})" for f, c in list(d["feature_counts"].items())[:4])
        L.append(f"| {k} | {d['n']} | {top} |")
    L.append("")

    L.append("## 10. Invalid / missing data")
    L.append("")
    im = sm["invalid_missing"]
    L.append(f"- Non-finite scores: {im['n_non_finite_scores']}; missing feature values: "
             f"{im['n_missing_features']}; infinite feature values: {im['n_infinite_features']}; "
             f"duplicate segment IDs: {im['n_duplicate_segment_ids']}.")
    L.append(f"- Features retained: {im['n_features_retained']}, dropped: {im['n_features_dropped']}; "
             f"sigma floor hits: {im['sigma_floor_hits']}.")
    L.append("")

    L.append("## 11. Limitations")
    L.append("")
    for lim in a["limitations"]:
        L.append(f"- {lim}")
    L.append("")

    L.append("## 12. Artifacts")
    L.append("")
    L.append("| File | SHA-256 |")
    L.append("| --- | --- |")
    for path, meta_ in sorted(a["outputs"].items()):
        L.append(f"| `{path}` | `{meta_['sha256'][:16]}…` |")
    L.append("")
    L.append("Full hashes are in `json/round_i_u_eval/audit_report.json`.")
    L.append("")
    return "\n".join(L)


def md_to_html(md: str, title: str) -> str:
    import html as _html
    out: List[str] = []
    in_ul = False
    in_table = False
    for line in md.splitlines():
        s = line.rstrip()
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if set("".join(cells)) <= set("-: "):
                continue
            if not in_table:
                out.append("<table>")
                in_table = True
                out.append("<tr>" + "".join(f"<th>{_html.escape(c)}</th>" for c in cells) + "</tr>")
            else:
                out.append("<tr>" + "".join(f"<td>{_html.escape(c)}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</table>")
            in_table = False
        if s.startswith("- "):
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{_html.escape(s[2:])}</li>")
            continue
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if s.startswith("### "):
            out.append(f"<h3>{_html.escape(s[4:])}</h3>")
        elif s.startswith("## "):
            out.append(f"<h2>{_html.escape(s[3:])}</h2>")
        elif s.startswith("# "):
            out.append(f"<h1>{_html.escape(s[2:])}</h1>")
        elif s.startswith("> "):
            out.append(f"<blockquote>{_html.escape(s[2:])}</blockquote>")
        elif s == "":
            out.append("")
        else:
            txt = _html.escape(s)
            # inline code
            parts = txt.split("`")
            txt = "".join(f"<code>{p}</code>" if i % 2 else p for i, p in enumerate(parts))
            txt = txt.replace("**", "")
            out.append(f"<p>{txt}</p>")
    if in_ul:
        out.append("</ul>")
    if in_table:
        out.append("</table>")
    body = "\n".join(out)
    return (
        "<!DOCTYPE html>\n<html><head><meta charset='utf-8'>"
        f"<title>{_html.escape(title)}</title>"
        "<style>body{font-family:system-ui,-apple-system,sans-serif;max-width:1150px;"
        "margin:2rem auto;padding:0 1rem;line-height:1.55;color:#1a1a1a}"
        "table{border-collapse:collapse;margin:1rem 0}"
        "th,td{border:1px solid #c9c9c9;padding:4px 8px;font-size:13px;text-align:left}"
        "th{background:#f2f2f2}h1{border-bottom:2px solid #ddd;padding-bottom:.3rem}"
        "blockquote{border-left:4px solid #d9b310;background:#fdf8e3;margin:1rem 0;"
        "padding:.6rem 1rem;color:#3a3a3a}"
        "code{background:#f5f5f5;padding:1px 4px}</style></head><body>\n"
        f"{body}\n</body></html>"
    )


if __name__ == "__main__":
    main()
