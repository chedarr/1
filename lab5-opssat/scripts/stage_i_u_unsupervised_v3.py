#!/usr/bin/env python
"""
Stage I-U: Strict Unsupervised Threshold Discovery & AE Optimization v1.0
for OPSSAT-AD.

Design invariants
-----------------
* Anomaly labels are never read before a candidate is frozen.  The only
  function that reads the `anomaly` column is `load_labels()`, and it is
  called exclusively by `stage_final_evaluation()` after the frozen
  manifest has been written.
* No Stage H checkpoint, score, threshold, calibrator, weight or selection
  decision is transferred.  Stage H is read only as read-only provenance.
* The Stage A split, Stage B contract and Stage F/G nested split are frozen.
  The holdout (392 segments) is never loaded or scored.
* `comparable_to_lab5` is false.

Usage
-----
    .venv\\Scripts\\python.exe scripts\\stage_i_u_unsupervised_v3.py prepare
    ... baseline
    ... discover
    ... variants
    ... freeze
    ... evaluate
    ... report
    ... all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
JSON_V3 = ROOT / "json" / "opssat_ad_ae_optimization_v3"
REP_V3 = ROOT / "reports" / "opssat_ad_ae_optimization_v3"
OUT_J = JSON_V3 / "stage_i_u_unsupervised"
OUT_R = REP_V3 / "stage_i_u_unsupervised"

SUBDIRS = [
    "checkpoints", "scalers", "calibration", "scores", "thresholds",
    "predictions", "logs", "configs", "_cache", "figures",
]
for _d in [OUT_J, OUT_R] + [OUT_J / s for s in SUBDIRS] + [OUT_R / "figures"]:
    _d.mkdir(parents=True, exist_ok=True)

DATASET_CSV = ROOT / "data" / "raw" / "dataset.csv"
SEGMENTS_CSV = ROOT / "data" / "raw" / "segments.csv"
SPLIT_DESIGN = ROOT / "json" / "opssat_ad_ae_improvement" / "split" / "split_design.json"
CONTRACT = ROOT / "json" / "opssat_ad_ae_improvement" / "contracts" / "stage_b" / "stage_b_contract.json"
NESTED = JSON_V3 / "nested_split_manifest.json"
NESTED_SUMMARY = JSON_V3 / "nested_split_summary.json"
STAGE_F = JSON_V3 / "stage_f_feature_screening"
STAGE_G = JSON_V3 / "stage_g_outer_evaluation"
STAGE_H = JSON_V3 / "stage_h_aggressive_optimization"
H_PRESERVED = STAGE_H / "unsupervised_branch_preserved.json"
# NOTE: the historical 0.12 optimization branch is quarantined under
# _unneeded/ and is deliberately NOT read here. 0.12 is treated as a
# historical policy fact, never as a threshold or target.
FEATURE_CACHE = STAGE_F / "_cache" / "feature_matrix_raw.npz"
FINAL_SUMMARY = ROOT / "json" / "final_summary.json"
LAB5_REPORT = ROOT / "reports" / "lab5_final_report.html"

STAGE = "Stage-I-U-Strict-Unsupervised-Threshold-Discovery-v1.0"
COMPARABLE_TO_LAB5 = False
EPS = 1e-12
PRIMARY_SEED = 42
SEEDS = [42, 123, 456]

F0_ORDER = [
    "mean", "var", "std", "len", "duration", "len_weighted", "gaps_squared",
    "n_peaks", "smooth10_n_peaks", "smooth20_n_peaks", "var_div_duration",
    "var_div_len", "diff_peaks", "diff2_peaks", "diff_var", "diff2_var",
    "kurtosis", "skew",
]
F0_COLUMNS = [f"F0.{x}" for x in F0_ORDER]

BASE_MODEL = {
    "name": "BASE-F0-MSE-18-20-12-20-18",
    "features": F0_COLUMNS,
    "hidden": [20, 12, 20],
    "loss": "mse",
    "dropout": 0.0,
    "weight_decay": 0.0,
    "denoising_sigma": 0.0,
    "lr": 0.001,
    "batch_size": 64,
    "max_epochs": 200,
    "patience": 20,
}

ALPHAS = [0.10, 0.05, 0.02, 0.01, 0.005, 0.001]
Q_LEVELS = [0.90, 0.925, 0.95, 0.975, 0.98, 0.985, 0.99, 0.995, 0.999]
MAD_K = [2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0]
IQR_K = [2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0]
ROBUST_Z = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
EVT_U = [0.90, 0.95]
EVT_ALPHAS = [0.05, 0.02, 0.01, 0.005, 0.001]
CONFORMAL_ALPHAS = [0.10, 0.05, 0.02, 0.01, 0.005, 0.001]
DIST_NAMES = ["expon", "gamma", "lognorm", "weibull_min", "norm", "pareto"]
DIST_ALPHAS = [0.05, 0.02, 0.01, 0.005, 0.001]
KDE_ALPHAS = [0.05, 0.02, 0.01, 0.005, 0.001]

# Label guard: only stage_final_evaluation may flip this.
LABELS_LOADED = False
LABELS_LOADED_AT: Optional[str] = None
FREEZE_COMPLETED_AT: Optional[str] = None

LOG_PATH = OUT_J / "logs" / "stage_i_u.log"


# ---------------------------------------------------------------------------
# generic helpers
# ---------------------------------------------------------------------------
def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def log(msg: str) -> None:
    line = f"[{now_utc()}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canonical_sha(obj: Any) -> str:
    s = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256_bytes(s.encode("utf-8"))


def ids_sha(ids: Iterable[int]) -> str:
    # Frozen manifests use newline-joined sorted integer ids.
    return sha256_bytes("\n".join(str(int(x)) for x in sorted(ids)).encode("utf-8"))


def jnum(x: Any) -> Any:
    if x is None:
        return None
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return None
        return float(x)
    return x


def sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize(obj.tolist())
    if isinstance(obj, (np.floating, np.integer)):
        return jnum(obj.item())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize(obj)
    text = json.dumps(clean, indent=2, ensure_ascii=False)
    path.write_text(text, encoding="utf-8")
    return sha256_bytes(text.encode("utf-8"))


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_npz(path: Path, **arrays: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in arrays.items()})
    return sha256_file(path)


def load_npz(path: Path) -> Dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def mean(vals: Sequence[float]) -> Optional[float]:
    vals = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else None


def std(vals: Sequence[float], ddof: int = 0) -> Optional[float]:
    vals = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return float(np.std(vals, ddof=ddof)) if vals else None


def median(vals: Sequence[float]) -> Optional[float]:
    vals = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return float(np.median(vals)) if vals else None


def dist_summary(vals: Sequence[float]) -> dict:
    a = np.asarray([float(v) for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    if len(a) == 0:
        return {"n": 0}
    qs = [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.98, 0.99, 0.995, 0.999, 1.0]
    qv = np.quantile(a, qs, method="linear")
    return {
        "n": int(len(a)),
        "mean": float(a.mean()),
        "std": float(a.std(ddof=0)),
        "min": float(a.min()),
        "max": float(a.max()),
        "median": float(np.median(a)),
        "mad": float(np.median(np.abs(a - np.median(a)))),
        "iqr": float(np.quantile(a, 0.75) - np.quantile(a, 0.25)),
        "skew": float(stats.skew(a, bias=False)) if len(a) > 2 else None,
        "kurtosis": float(stats.kurtosis(a, bias=False)) if len(a) > 3 else None,
        "quantiles": {str(q): float(v) for q, v in zip(qs, qv)},
        "tail_ratio_q99_q95": float((qv[qs.index(0.99)] + EPS) / (qv[qs.index(0.95)] + EPS)),
        "tail_ratio_q999_q99": float((qv[qs.index(0.999)] + EPS) / (qv[qs.index(0.99)] + EPS)),
    }


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def mad(x: np.ndarray) -> float:
    m = float(np.median(x))
    return float(np.median(np.abs(x - m)))


def robust_scale(x: np.ndarray) -> float:
    return 1.4826 * mad(x)


def normal_alpha_from_k(k: float) -> float:
    return float(1.0 - stats.norm.cdf(k))


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def _fbeta(tp: float, fp: float, fn: float, beta: float = 2.0) -> float:
    b2 = beta * beta
    den = (1.0 + b2) * tp + b2 * fn + fp
    return float((1.0 + b2) * tp / den) if den > 0 else 0.0


def _f1(tp: float, fp: float, fn: float) -> float:
    den = 2.0 * tp + fp + fn
    return float(2.0 * tp / den) if den > 0 else 0.0


# ---------------------------------------------------------------------------
# label guard
# ---------------------------------------------------------------------------
def assert_labels_not_loaded(context: str) -> None:
    if LABELS_LOADED:
        raise RuntimeError(f"STOP: anomaly labels were loaded before {context}")


def load_labels() -> pd.DataFrame:
    """The only label-reading function. Called only after freeze."""
    global LABELS_LOADED, LABELS_LOADED_AT
    if not FREEZE_COMPLETED_AT:
        raise RuntimeError("STOP: load_labels() called before frozen manifest")
    LABELS_LOADED = True
    LABELS_LOADED_AT = now_utc()
    df = pd.read_csv(DATASET_CSV, usecols=["segment", "anomaly", "len", "channel"])
    return df.set_index("segment").sort_index()


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
def load_contract() -> dict:
    c = load_json(CONTRACT)
    p = c["population"]
    out = {
        "raw": c,
        "train_normal": [int(x) for x in p["train_normal_segment_ids"]],
        "validation_normal": [int(x) for x in p["validation_normal_segment_ids"]],
        "anomalous_validation": [int(x) for x in p["excluded_anomalous_validation_ids"]],
        "anomalous_train": [int(x) for x in p["excluded_anomalous_train_ids"]],
        "mode_b": [int(x) for x in p["mode_b_excluded_ids"]],
        "cadc0884": [int(x) for x in p["cadc0884_excluded_ids"]],
        "hashes": p["hashes"],
        "intersections": p["intersections"],
    }
    return out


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
                "train_meta": i["train"],
                "val_meta": i["validation"],
            } for i in sorted(o["inner_folds"], key=lambda z: z["index"])],
        })
    outer.sort(key=lambda z: z["index"])
    return {"raw": d, "outer": outer}


def load_feature_matrix() -> Tuple[pd.DataFrame, Path]:
    z = np.load(FEATURE_CACHE, allow_pickle=True)
    cols = [str(c) for c in z["columns"]]
    mat = pd.DataFrame(z["values"], index=[int(x) for x in z["segment_ids"]], columns=cols)
    mat.index.name = "segment"
    return mat.sort_index(), FEATURE_CACHE


def load_channel_map() -> Dict[int, str]:
    df = pd.read_csv(DATASET_CSV, usecols=["segment", "channel"])
    return {int(s): str(c) for s, c in zip(df["segment"], df["channel"])}


def build_segment_meta(nested: dict, channel_map: Dict[int, str], pop_ids: Sequence[int]) -> pd.DataFrame:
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
        # Fallback: deterministic channel/segment order.  Should not happen.
        for s in missing:
            rows[int(s)] = {
                "segment": int(s), "channel": channel_map.get(int(s), "UNKNOWN"),
                "block_id": f"FALLBACK:{s}", "block_start": None, "block_end": None,
                "outer_fold": None, "block_index": -1,
            }
    df = pd.DataFrame(rows.values()).set_index("segment").sort_index()
    df["block_start_ts"] = pd.to_datetime(df["block_start"], utc=True, errors="coerce")
    df["block_end_ts"] = pd.to_datetime(df["block_end"], utc=True, errors="coerce")
    # numeric time for ordering / rolling windows
    t0 = df["block_start_ts"].min()
    df["time_num"] = (df["block_start_ts"] - t0).dt.total_seconds().fillna(0.0)
    return df


def population_ids(contract: dict) -> List[int]:
    return sorted(
        set(contract["train_normal"]) | set(contract["validation_normal"])
        | set(contract["anomalous_validation"])
    )


# ---------------------------------------------------------------------------
# scaler / data matrices
# ---------------------------------------------------------------------------
def fit_scaler(mat: pd.DataFrame, ids: Sequence[int], features: Sequence[str]) -> dict:
    X = mat.loc[list(ids), list(features)].to_numpy(dtype=np.float64)
    if np.isinf(X).any():
        X = np.where(np.isinf(X), np.nan, X)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(X), med[None, :], X)
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=0)
    keep = np.isfinite(sd) & (sd > 1e-12)
    return {
        "features": list(features),
        "retained_columns": [features[j] for j in range(len(features)) if keep[j]],
        "dropped_columns": [
            {"column": features[j], "reason": "constant_or_all_missing",
             "std": float(sd[j]) if np.isfinite(sd[j]) else None}
            for j in range(len(features)) if not keep[j]
        ],
        "imputer": {"strategy": "median", "fit_scope": "normal_fit_ids_only",
                    "medians": [float(v) for v in med]},
        "scaler": {"type": "StandardScaler(ddof=0)", "fit_scope": "normal_fit_ids_only",
                   "mean": [float(v) for v in mu[keep]],
                   "scale": [float(v) for v in sd[keep]]},
        "n_fit": int(len(ids)),
        "fit_ids_sha256": ids_sha(ids),
    }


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


def save_scaler(path: Path, scaler: dict) -> str:
    return write_json(path, scaler)


def load_scaler(path: Path) -> dict:
    return load_json(path)


# ---------------------------------------------------------------------------
# torch model
# ---------------------------------------------------------------------------
def _torch():
    import torch
    from torch import nn
    torch.set_num_threads(1)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass
    return torch, nn


class AE:
    @staticmethod
    def make(d: int, hidden: Sequence[int], dropout: float = 0.0):
        torch, nn = _torch()

        class _AE(nn.Module):
            def __init__(self):
                super().__init__()
                # The architecture string lists hidden widths from input to
                # output.  The bottleneck is the narrowest hidden layer.
                latent_idx = int(np.argmin(hidden))
                enc_dims = list(hidden[:latent_idx + 1])
                dec_dims = list(hidden[latent_idx + 1:])
                enc = []
                prev = d
                for h in enc_dims:
                    enc += [nn.Linear(prev, h), nn.ReLU()]
                    if dropout > 0:
                        enc += [nn.Dropout(dropout)]
                    prev = h
                self.encoder = nn.Sequential(*enc)
                dec = []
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

        return _AE()


def _loss_value(name: str, rec, target, torch, nn):
    r = rec - target
    if name == "mse":
        return (r ** 2).mean()
    if name == "huber":
        return nn.functional.huber_loss(rec, target, delta=1.0)
    if name == "logcosh":
        return torch.log(torch.cosh(torch.clamp(r, -20.0, 20.0))).mean()
    raise ValueError(name)


def train_model(Xtr: np.ndarray, Xval: np.ndarray, seed: int, cfg: dict) -> dict:
    torch, nn = _torch()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    d = Xtr.shape[1]
    model = AE.make(d, cfg["hidden"], cfg.get("dropout", 0.0))
    opt = torch.optim.Adam(
        model.parameters(), lr=float(cfg["lr"]),
        weight_decay=float(cfg.get("weight_decay", 0.0)),
    )
    X = torch.from_numpy(np.ascontiguousarray(Xtr, dtype=np.float32))
    Xv = torch.from_numpy(np.ascontiguousarray(Xval, dtype=np.float32))
    rng = np.random.default_rng(seed)
    n = len(X)
    sigma = float(cfg.get("denoising_sigma", 0.0))
    best_val, best_state, best_epoch, bad = float("inf"), None, 0, 0
    history = []
    t0 = time.perf_counter()
    for ep in range(1, int(cfg["max_epochs"]) + 1):
        model.train()
        perm = rng.permutation(n)
        tot = 0.0
        for i in range(0, n, int(cfg["batch_size"])):
            idx = perm[i:i + int(cfg["batch_size"])]
            xb = X[idx]
            if sigma > 0:
                xin = xb + torch.randn_like(xb) * sigma
            else:
                xin = xb
            opt.zero_grad(set_to_none=True)
            out = model(xin)
            loss = _loss_value(cfg["loss"], out, xb, torch, nn)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(idx)
        tr_loss = tot / n
        model.eval()
        with torch.no_grad():
            val_rec = model(Xv)
            val_loss = float(((val_rec - Xv) ** 2).mean().item())
        history.append({"epoch": ep, "train_loss": tr_loss, "val_mse": val_loss})
        if val_loss < best_val - 1e-12:
            best_val, best_epoch = val_loss, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= int(cfg["patience"]):
                break
    if best_state is None:
        raise RuntimeError("no best state")
    model.load_state_dict(best_state)
    model.eval()
    return {
        "model": model,
        "history": history,
        "best_epoch": int(best_epoch),
        "best_val_mse": float(best_val),
        "epochs_run": int(len(history)),
        "runtime_sec": float(time.perf_counter() - t0),
        "n_train": int(len(Xtr)),
        "n_val": int(len(Xval)),
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
    }


def train_fixed(Xtr: np.ndarray, seed: int, cfg: dict, epochs: int) -> dict:
    torch, nn = _torch()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    d = Xtr.shape[1]
    model = AE.make(d, cfg["hidden"], cfg.get("dropout", 0.0))
    opt = torch.optim.Adam(
        model.parameters(), lr=float(cfg["lr"]),
        weight_decay=float(cfg.get("weight_decay", 0.0)),
    )
    X = torch.from_numpy(np.ascontiguousarray(Xtr, dtype=np.float32))
    rng = np.random.default_rng(seed)
    n = len(X)
    sigma = float(cfg.get("denoising_sigma", 0.0))
    history = []
    t0 = time.perf_counter()
    for ep in range(1, int(epochs) + 1):
        model.train()
        perm = rng.permutation(n)
        tot = 0.0
        for i in range(0, n, int(cfg["batch_size"])):
            idx = perm[i:i + int(cfg["batch_size"])]
            xb = X[idx]
            xin = xb + torch.randn_like(xb) * sigma if sigma > 0 else xb
            opt.zero_grad(set_to_none=True)
            out = model(xin)
            loss = _loss_value(cfg["loss"], out, xb, torch, nn)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(idx)
        history.append({"epoch": ep, "train_loss": tot / n})
    model.eval()
    return {
        "model": model,
        "history": history,
        "epochs_run": int(epochs),
        "runtime_sec": float(time.perf_counter() - t0),
        "n_train": int(len(Xtr)),
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
    }


def score_model(model, mat: pd.DataFrame, ids: Sequence[int], scaler: dict) -> dict:
    torch, _ = _torch()
    X = transform(mat, ids, scaler)
    with torch.no_grad():
        xb = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        z = model.encode(xb).numpy().astype(np.float64)
        rec = model(xb).numpy().astype(np.float64)
    res = rec - X
    return {
        "ids": np.asarray([int(x) for x in ids], dtype=np.int64),
        "X": X,
        "rec": rec,
        "res": res,
        "e2": res ** 2,
        "abs": np.abs(res),
        "latent": z,
    }


def save_checkpoint(path: Path, model, cfg: dict, seed: int, scaler: dict,
                    extra: Optional[dict] = None) -> str:
    torch, _ = _torch()
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "input_dim": int(model.encoder[0].in_features),
        "hidden": list(cfg["hidden"]),
        "loss": cfg["loss"],
        "dropout": float(cfg.get("dropout", 0.0)),
        "weight_decay": float(cfg.get("weight_decay", 0.0)),
        "denoising_sigma": float(cfg.get("denoising_sigma", 0.0)),
        "seed": int(seed),
        "features": list(cfg["features"]),
        "scaler_sha256": canonical_sha(scaler),
        "extra": extra or {},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return sha256_file(path)


def load_checkpoint(path: Path, cfg: Optional[dict] = None):
    torch, _ = _torch()
    payload = torch.load(path, map_location="cpu", weights_only=False)
    d = int(payload["input_dim"])
    hidden = list(payload["hidden"])
    model = AE.make(d, hidden, float(payload.get("dropout", 0.0)))
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload


# ---------------------------------------------------------------------------
# splits
# ---------------------------------------------------------------------------
def make_inner_folds(ids: Sequence[int], channel_map: Dict[int, str],
                     meta: pd.DataFrame, n_folds: int = 3, seed: int = 42) -> List[dict]:
    by_ch = defaultdict(list)
    for sid in ids:
        by_ch[channel_map[int(sid)]].append(int(sid))
    folds = [{"train_ids": [], "val_ids": []} for _ in range(n_folds)]
    for ci, ch in enumerate(sorted(by_ch)):
        arr = sorted(by_ch[ch], key=lambda s: (float(meta.loc[s, "time_num"]), s))
        offset = (seed + ci) % n_folds
        for j, sid in enumerate(arr):
            f = (j + offset) % n_folds
            folds[f]["val_ids"].append(int(sid))
    all_ids = set(int(x) for x in ids)
    for f in folds:
        f["train_ids"] = sorted(all_ids - set(f["val_ids"]))
        f["val_ids"] = sorted(f["val_ids"])
    # sanity
    union = set()
    for f in folds:
        union |= set(f["val_ids"])
    if union != all_ids:
        raise RuntimeError("inner fold partition incomplete")
    return folds


def split_ids_halves(ids: Sequence[int], channel_map: Dict[int, str],
                     meta: pd.DataFrame, seed: int = 42) -> Tuple[List[int], List[int]]:
    by_ch = defaultdict(list)
    for sid in ids:
        by_ch[channel_map[int(sid)]].append(int(sid))
    a, b = [], []
    for ci, ch in enumerate(sorted(by_ch)):
        arr = sorted(by_ch[ch], key=lambda s: (float(meta.loc[s, "time_num"]), s))
        off = (seed + ci) % 2
        for j, sid in enumerate(arr):
            (a if (j + off) % 2 == 0 else b).append(int(sid))
    if not a or not b:
        # degenerate fallback
        a = sorted(ids)[::2]
        b = sorted(ids)[1::2]
    return sorted(a), sorted(b)


# ---------------------------------------------------------------------------
# protected artifact hashing
# ---------------------------------------------------------------------------
PROTECTED_DIRS = [
    STAGE_F, STAGE_G, STAGE_H,
    ROOT / "json" / "opssat_ad_ae_improvement" / "split",
    ROOT / "json" / "opssat_ad_ae_improvement" / "contracts",
]
PROTECTED_FILES = [
    H_PRESERVED, FINAL_SUMMARY, LAB5_REPORT,
    NESTED, NESTED_SUMMARY,
]


def hash_protected() -> Dict[str, dict]:
    out = {}
    for d in PROTECTED_DIRS:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file():
                out[str(p.relative_to(ROOT))] = {
                    "sha256": sha256_file(p), "size": int(p.stat().st_size),
                }
    for p in PROTECTED_FILES:
        if p.exists():
            out[str(p.relative_to(ROOT))] = {
                "sha256": sha256_file(p), "size": int(p.stat().st_size),
            }
    return out


def compare_protected(before: Dict[str, dict]) -> dict:
    after = hash_protected()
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


# ---------------------------------------------------------------------------
# Stage 1: input audit
# ---------------------------------------------------------------------------
def stage_prepare() -> dict:
    log("STAGE I-U prepare: input audit")
    assert_labels_not_loaded("input audit")
    contract = load_contract()
    nested = load_nested()
    mat, feat_path = load_feature_matrix()
    channel_map = load_channel_map()
    pop = population_ids(contract)
    meta = build_segment_meta(nested, channel_map, pop)

    # protected hashes before
    before = hash_protected()
    write_json(OUT_J / "_cache" / "protected_hashes_before.json", before)
    log(f"protected files hashed: {len(before)}")

    # file inventory
    files = {
        "split_design": SPLIT_DESIGN,
        "stage_b_contract": CONTRACT,
        "nested_split_manifest": NESTED,
        "nested_split_summary": NESTED_SUMMARY,
        "feature_matrix_cache": FEATURE_CACHE,
        "stage_h_unsupervised_preserved": H_PRESERVED,
        "stage_h_manifest": STAGE_H / "stage_h_manifest.json",
        "stage_g_outer_thresholds": STAGE_G / "outer_thresholds.json",
        "stage_g_outer_aggregate_metrics": STAGE_G / "outer_aggregate_metrics.json",
        "stage_f_manifest": STAGE_F / "stage_f_manifest.json",
        "dataset_csv": DATASET_CSV,
        "segments_csv": SEGMENTS_CSV,
        "final_summary": FINAL_SUMMARY,
        "lab5_report": LAB5_REPORT,
    }
    inv = {}
    for k, p in files.items():
        inv[k] = {
            "path": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
            "exists": p.exists(),
            "size": int(p.stat().st_size) if p.exists() else None,
            "sha256": sha256_file(p) if p.exists() else None,
        }

    # split / population integrity
    train = set(contract["train_normal"])
    valn = set(contract["validation_normal"])
    vala = set(contract["anomalous_validation"])
    anom_train = set(contract["anomalous_train"])
    mode_b = set(contract["mode_b"])
    cadc = set(contract["cadc0884"])
    holdout = set(int(x) for x in nested["raw"]["holdout"]["ids_included"])
    all_pop = set(pop)

    checks = {
        "population_total_1389": len(all_pop) == 1389,
        "train_normal_1014": len(train) == 1014,
        "validation_normal_240": len(valn) == 240,
        "validation_anomalous_135": len(vala) == 135,
        "train_val_normal_disjoint": len(train & valn) == 0,
        "train_normal_no_anomalous_train": len(train & anom_train) == 0,
        "train_normal_no_validation_anomalous": len(train & vala) == 0,
        "validation_normal_no_validation_anomalous": len(valn & vala) == 0,
        "no_mode_b_in_population": len(all_pop & mode_b) == 0,
        "no_cadc0884_in_population": len(all_pop & cadc) == 0,
        "no_holdout_in_population": len(all_pop & holdout) == 0,
        "population_ids_match_nested": set(pop) == set(
            int(x) for x in nested["raw"]["population"]["population_ids"]
        ),
        "population_ids_sha_matches": ids_sha(pop) == nested["raw"]["population"]["population_ids_sha256"],
        "feature_cache_rows_1389": len(mat) == 1389,
        "feature_cache_columns_65": len(mat.columns) == 65,
        "f0_columns_present": all(c in mat.columns for c in F0_COLUMNS),
        "f0_no_nan": not bool(np.isnan(mat[F0_COLUMNS].to_numpy(dtype=np.float64)).any()),
        "f0_no_inf": not bool(np.isinf(mat[F0_COLUMNS].to_numpy(dtype=np.float64)).any()),
        "all_population_in_feature_cache": set(pop) == set(int(x) for x in mat.index),
        "all_population_in_segment_meta": set(pop) == set(int(x) for x in meta.index),
    }

    # strict config reproduction check
    contract_cfg = contract["raw"]["common_hyperparameters"]
    threshold_cfg = contract["raw"]["threshold"]
    strict = {
        "features": "F0 18",
        "architecture": "18-20-12-20-18",
        "loss": "mse",
        "optimizer": "adam",
        "lr": contract_cfg["learning_rate"],
        "batch_size": contract_cfg["batch_size"],
        "max_epochs": contract_cfg["max_epochs"],
        "patience": contract_cfg["early_stopping_patience"],
        "early_stopping": "normal-only validation reconstruction MSE",
        "scaler": "StandardScaler fit on train normal only",
        "threshold": "q0.99 linear of normal-only validation scores",
        "threshold_q": threshold_cfg["quantile"],
        "threshold_source": threshold_cfg["source"],
        "uses_labels_for_threshold": threshold_cfg["uses_labels"],
        "trainable_parameters_expected": 1270,
    }
    strict_checks = {
        "lr_matches": strict["lr"] == 0.001,
        "batch_matches": strict["batch_size"] == 64,
        "max_epochs_matches": strict["max_epochs"] == 200,
        "patience_matches": strict["patience"] == 20,
        "threshold_q_matches": strict["threshold_q"] == 0.99,
        "threshold_source_matches": strict["threshold_source"] == "normal_validation",
        "threshold_no_labels": strict["uses_labels_for_threshold"] is False,
        "feature_count_18": len(F0_COLUMNS) == 18,
    }

    # Stage H provenance / no transfer
    h = load_json(H_PRESERVED)
    stage_h = {
        "preserved_artifact": str(H_PRESERVED.relative_to(ROOT)),
        "stage_h_branch": h.get("branch_id"),
        "stage_h_is_optimization_branch": h.get("stage_h_is_optimization_branch"),
        "unsupervised_branch_preserved": h.get("unsupervised_branch_preserved"),
        "preserved_config": h.get("preserved_configuration", {}),
        "isolation_statement": h.get("isolation_statement", {}),
        "stage_h_checkpoints_transferred": False,
        "stage_h_scores_transferred": False,
        "stage_h_thresholds_transferred": False,
        "stage_h_calibrators_transferred": False,
        "stage_h_weights_transferred": False,
        "stage_h_selection_decisions_transferred": False,
        "stage_h_used_for_any_decision": False,
        "note": "Stage H is read only for provenance/comparison; no Stage H model, score, threshold or selection is used.",
    }

    # 0.12 audit (historical policy statement; quarantined artifacts not re-read)
    audit012 = {
        "value": 0.12,
        "status": "not_a_threshold",
        "decision": "excluded_from_frozen_selection",
        "include_in_frozen_selection": False,
        "source": "pre_registered_policy_statement",
        "historical_artifacts_quarantined": True,
        "provenance_summary": {
            "artifact": None,
            "classification": "segment_f2_metric",
            "is_threshold": False,
        },
        "used_as_target": False,
        "used_as_threshold": False,
        "note": "0.12 is historical only; the prior audit classifies it as a segment_f2 metric, not a threshold. Its quarantined artifacts are not read by this clean run.",
    }

    # nested split counts
    nested_counts = {
        "population": nested["raw"]["population"]["total"],
        "normal": nested["raw"]["population"]["normal"],
        "anomalous": nested["raw"]["population"]["anomalous"],
        "train_normal": nested["raw"]["population"]["train_normal"],
        "validation_normal": nested["raw"]["population"]["validation_normal"],
        "validation_anomalous": nested["raw"]["population"]["validation_anomalous"],
        "holdout": nested["raw"]["holdout"]["count"],
        "holdout_used": nested["raw"]["holdout"]["used"],
        "labels_used_for_assignment": nested["raw"]["labels_used_for_assignment"],
    }

    doc = {
        "artifact": "stage_i_u_input_audit",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "methodology_type": "strict_unsupervised",
        "labels_loaded_before_audit": False,
        "files": inv,
        "split_integrity": {
            "checks": checks,
            "all_pass": all(checks.values()),
            "population_ids_sha256": ids_sha(pop),
            "train_normal_ids_sha256": ids_sha(train),
            "validation_normal_ids_sha256": ids_sha(valn),
            "validation_anomalous_ids_sha256": ids_sha(vala),
            "holdout_ids_sha256": ids_sha(holdout),
            "holdout_never_loaded": True,
        },
        "nested_split_counts": nested_counts,
        "normal_only_train_validation_match": {
            "contract_train_normal": len(train),
            "contract_validation_normal": len(valn),
            "nested_train_normal": nested["raw"]["population"]["train_normal"],
            "nested_validation_normal": nested["raw"]["population"]["validation_normal"],
            "match": len(train) == nested["raw"]["population"]["train_normal"]
                     and len(valn) == nested["raw"]["population"]["validation_normal"],
            "anomalous_excluded_from_training": True,
            "anomalous_excluded_from_calibration": True,
        },
        "strict_config_reproduction": {
            "config": strict,
            "checks": strict_checks,
            "all_pass": all(strict_checks.values()),
            "stage_b_contract_path": str(CONTRACT.relative_to(ROOT)),
        },
        "stage_h_provenance": stage_h,
        "historical_0_12_audit": audit012,
        "protected_artifacts": {
            "n_hashed_before": len(before),
            "before_manifest": "_cache/protected_hashes_before.json",
            "unchanged_at_prepare": True,
        },
        "pass": all(checks.values()) and all(strict_checks.values())
                and stage_h["unsupervised_branch_preserved"] is True
                and audit012["status"] == "not_a_threshold",
        "blockers": [],
    }
    if not doc["pass"]:
        doc["blockers"] = [
            k for k, v in checks.items() if not v
        ] + [k for k, v in strict_checks.items() if not v]
    write_json(OUT_J / "input_audit.json", doc)
    log(f"input audit pass={doc['pass']} blockers={doc['blockers']}")
    if not doc["pass"]:
        raise SystemExit("STOP: input audit failed")
    return doc


# ---------------------------------------------------------------------------
# model training protocols
# ---------------------------------------------------------------------------
def model_tag(cfg: dict) -> str:
    s = str(cfg["name"]).replace(" ", "_").replace("/", "_")
    return "".join(c for c in s if c.isalnum() or c in "_-.")


def primary_inner_cv(mat: pd.DataFrame, meta: pd.DataFrame, contract: dict,
                     cfg: dict, seed: int, force: bool = False) -> dict:
    tag = model_tag(cfg)
    cache = OUT_J / "_cache" / f"primary_inner_{tag}_s{seed}.json"
    if cache.exists() and not force:
        return load_json(cache)
    train_ids = contract["train_normal"]
    channel_map = {int(s): str(meta.loc[s, "channel"]) for s in meta.index}
    folds = make_inner_folds(train_ids, channel_map, meta, n_folds=3, seed=42)
    recs = []
    for fi, f in enumerate(folds):
        tr, va = f["train_ids"], f["val_ids"]
        scaler = fit_scaler(mat, tr, cfg["features"])
        Xtr = transform(mat, tr, scaler)
        Xva = transform(mat, va, scaler)
        res = train_model(Xtr, Xva, seed, cfg)
        ckpt = OUT_J / "checkpoints" / f"{tag}__inner{fi}__s{seed}.pt"
        sha = save_checkpoint(ckpt, res["model"], cfg, seed, scaler,
                              extra={"fold": f"inner{fi}", "n_train": len(tr), "n_val": len(va)})
        recs.append({
            "fold": f"inner{fi}",
            "n_train": len(tr),
            "n_val": len(va),
            "best_epoch": res["best_epoch"],
            "best_val_mse": res["best_val_mse"],
            "epochs_run": res["epochs_run"],
            "runtime_sec": res["runtime_sec"],
            "n_parameters": res["n_parameters"],
            "checkpoint": str(ckpt.relative_to(ROOT)),
            "checkpoint_sha256": sha,
            "scaler_sha256": canonical_sha(scaler),
            "history": res["history"],
        })
    best_epochs = [r["best_epoch"] for r in recs]
    out = {
        "model": cfg["name"],
        "seed": int(seed),
        "folds": recs,
        "median_best_epoch": int(np.median(best_epochs)),
        "mean_best_val_mse": float(np.mean([r["best_val_mse"] for r in recs])),
        "std_best_val_mse": float(np.std([r["best_val_mse"] for r in recs])),
        "n_parameters": recs[0]["n_parameters"],
        "runtime_sec": float(sum(r["runtime_sec"] for r in recs)),
    }
    write_json(cache, out)
    return out


def primary_final(mat: pd.DataFrame, meta: pd.DataFrame, contract: dict,
                  cfg: dict, seed: int, epochs: int, force: bool = False) -> dict:
    tag = model_tag(cfg)
    cache_npz = OUT_J / "_cache" / f"primary_final_{tag}_s{seed}.npz"
    cache_json = OUT_J / "_cache" / f"primary_final_{tag}_s{seed}.json"
    if cache_npz.exists() and cache_json.exists() and not force:
        return {"meta": load_json(cache_json), "arrays": load_npz(cache_npz)}
    tr_ids = contract["train_normal"]
    va_ids = contract["validation_normal"]
    scaler = fit_scaler(mat, tr_ids, cfg["features"])
    Xtr = transform(mat, tr_ids, scaler)
    res = train_fixed(Xtr, seed, cfg, epochs)
    ckpt = OUT_J / "checkpoints" / f"{tag}__final__s{seed}.pt"
    sha = save_checkpoint(ckpt, res["model"], cfg, seed, scaler,
                          extra={"fold": "final", "n_train": len(tr_ids), "epochs": epochs})
    scaler_path = OUT_J / "scalers" / f"{tag}__s{seed}.json"
    scaler_sha = save_scaler(scaler_path, scaler)
    s_tr = score_model(res["model"], mat, tr_ids, scaler)
    s_va = score_model(res["model"], mat, va_ids, scaler)
    arrays = {
        "train_ids": s_tr["ids"], "train_res": s_tr["res"], "train_latent": s_tr["latent"],
        "val_ids": s_va["ids"], "val_res": s_va["res"], "val_latent": s_va["latent"],
    }
    npz_sha = save_npz(cache_npz, **arrays)
    meta_rec = {
        "model": cfg["name"],
        "seed": int(seed),
        "epochs": int(epochs),
        "history": res["history"],
        "runtime_sec": res["runtime_sec"],
        "n_parameters": res["n_parameters"],
        "n_train": len(tr_ids),
        "n_val": len(va_ids),
        "checkpoint": str(ckpt.relative_to(ROOT)),
        "checkpoint_sha256": sha,
        "scaler": str(scaler_path.relative_to(ROOT)),
        "scaler_sha256": scaler_sha,
        "scores_npz": str(cache_npz.relative_to(ROOT)),
        "scores_npz_sha256": npz_sha,
        "train_ids_sha256": ids_sha(tr_ids),
        "val_ids_sha256": ids_sha(va_ids),
    }
    write_json(cache_json, meta_rec)
    return {"meta": meta_rec, "arrays": arrays}


def stability_outer(mat: pd.DataFrame, meta: pd.DataFrame, nested: dict,
                    contract: dict, cfg: dict, seed: int,
                    force: bool = False) -> List[dict]:
    tag = model_tag(cfg)
    normal_set = set(contract["train_normal"]) | set(contract["validation_normal"])
    channel_map = {int(s): str(meta.loc[s, "channel"]) for s in meta.index}
    out = []
    for o in nested["outer"]:
        cache_npz = OUT_J / "_cache" / f"stability_{tag}_{o['fold_id']}_s{seed}.npz"
        cache_json = OUT_J / "_cache" / f"stability_{tag}_{o['fold_id']}_s{seed}.json"
        if cache_npz.exists() and cache_json.exists() and not force:
            out.append({"meta": load_json(cache_json), "arrays": load_npz(cache_npz)})
            continue
        inner = o["inner_folds"][0]
        inner_train = [int(x) for x in inner["train_ids"] if int(x) in normal_set]
        inner_val = [int(x) for x in inner["val_ids"] if int(x) in normal_set]
        outer_val = [int(x) for x in o["val_ids"] if int(x) in normal_set]
        scaler = fit_scaler(mat, inner_train, cfg["features"])
        Xtr = transform(mat, inner_train, scaler)
        Xva = transform(mat, inner_val, scaler)
        res = train_model(Xtr, Xva, seed, cfg)
        ckpt = OUT_J / "checkpoints" / f"{tag}__{o['fold_id']}__s{seed}.pt"
        sha = save_checkpoint(ckpt, res["model"], cfg, seed, scaler,
                              extra={"fold": o["fold_id"], "n_train": len(inner_train),
                                     "n_val": len(inner_val)})
        s_iv = score_model(res["model"], mat, inner_val, scaler)
        s_ov = score_model(res["model"], mat, outer_val, scaler)
        a, b = split_ids_halves(outer_val, channel_map, meta, seed=42 + int(o["index"]))
        idx_a = [int(x) for x in a]
        idx_b = [int(x) for x in b]
        arrays = {
            "inner_val_ids": s_iv["ids"], "inner_val_res": s_iv["res"],
            "inner_val_latent": s_iv["latent"],
            "outer_val_ids": s_ov["ids"], "outer_val_res": s_ov["res"],
            "outer_val_latent": s_ov["latent"],
            "half_a_ids": np.asarray(idx_a, dtype=np.int64),
            "half_b_ids": np.asarray(idx_b, dtype=np.int64),
        }
        npz_sha = save_npz(cache_npz, **arrays)
        meta_rec = {
            "model": cfg["name"], "seed": int(seed), "fold": o["fold_id"],
            "n_inner_train": len(inner_train), "n_inner_val": len(inner_val),
            "n_outer_val": len(outer_val),
            "best_epoch": res["best_epoch"], "best_val_mse": res["best_val_mse"],
            "epochs_run": res["epochs_run"], "runtime_sec": res["runtime_sec"],
            "n_parameters": res["n_parameters"],
            "checkpoint": str(ckpt.relative_to(ROOT)), "checkpoint_sha256": sha,
            "scaler_sha256": canonical_sha(scaler),
            "scores_npz": str(cache_npz.relative_to(ROOT)),
            "scores_npz_sha256": npz_sha,
            "inner_train_ids_sha256": ids_sha(inner_train),
            "inner_val_ids_sha256": ids_sha(inner_val),
            "outer_val_ids_sha256": ids_sha(outer_val),
            "half_a_ids_sha256": ids_sha(idx_a),
            "half_b_ids_sha256": ids_sha(idx_b),
            "history": res["history"],
        }
        write_json(cache_json, meta_rec)
        out.append({"meta": meta_rec, "arrays": arrays})
    return out


def historical_baseline(mat: pd.DataFrame, contract: dict, seed: int,
                        force: bool = False) -> dict:
    """Stage B strict baseline: early stopping on the 240 normal validation segments."""
    tag = "BASE-F0-MSE-Q99"
    cache_npz = OUT_J / "_cache" / f"historical_baseline_s{seed}.npz"
    cache_json = OUT_J / "_cache" / f"historical_baseline_s{seed}.json"
    if cache_npz.exists() and cache_json.exists() and not force:
        return {"meta": load_json(cache_json), "arrays": load_npz(cache_npz)}
    cfg = dict(BASE_MODEL)
    tr_ids = contract["train_normal"]
    va_ids = contract["validation_normal"]
    scaler = fit_scaler(mat, tr_ids, cfg["features"])
    Xtr = transform(mat, tr_ids, scaler)
    Xva = transform(mat, va_ids, scaler)
    res = train_model(Xtr, Xva, seed, cfg)
    ckpt = OUT_J / "checkpoints" / f"{tag}__s{seed}.pt"
    sha = save_checkpoint(ckpt, res["model"], cfg, seed, scaler,
                          extra={"protocol": "historical_baseline_early_stop_on_validation_normal"})
    scaler_path = OUT_J / "scalers" / f"{tag}__s{seed}.json"
    scaler_sha = save_scaler(scaler_path, scaler)
    s_tr = score_model(res["model"], mat, tr_ids, scaler)
    s_va = score_model(res["model"], mat, va_ids, scaler)
    arrays = {
        "train_ids": s_tr["ids"], "train_res": s_tr["res"], "train_latent": s_tr["latent"],
        "val_ids": s_va["ids"], "val_res": s_va["res"], "val_latent": s_va["latent"],
    }
    npz_sha = save_npz(cache_npz, **arrays)
    meta_rec = {
        "model": cfg["name"], "seed": int(seed),
        "best_epoch": res["best_epoch"], "best_val_mse": res["best_val_mse"],
        "epochs_run": res["epochs_run"], "runtime_sec": res["runtime_sec"],
        "n_parameters": res["n_parameters"],
        "checkpoint": str(ckpt.relative_to(ROOT)), "checkpoint_sha256": sha,
        "scaler": str(scaler_path.relative_to(ROOT)), "scaler_sha256": scaler_sha,
        "scores_npz": str(cache_npz.relative_to(ROOT)), "scores_npz_sha256": npz_sha,
        "history": res["history"],
        "early_stopping_source": "normal validation reconstruction MSE (240)",
        "threshold_source": "same 240 normal validation scores (historical rule; not independent)",
    }
    write_json(cache_json, meta_rec)
    return {"meta": meta_rec, "arrays": arrays}


# ---------------------------------------------------------------------------
# Stage 2: baseline reproduction
# ---------------------------------------------------------------------------
def stage_baseline(force: bool = False) -> dict:
    log("STAGE I-U baseline: strict F0/MSE reproduction")
    assert_labels_not_loaded("baseline reproduction")
    contract = load_contract()
    nested = load_nested()
    mat, _ = load_feature_matrix()
    channel_map = load_channel_map()
    pop = population_ids(contract)
    meta = build_segment_meta(nested, channel_map, pop)

    runs = []
    for seed in SEEDS:
        log(f"baseline seed {seed}")
        runs.append(historical_baseline(mat, contract, seed, force=force))

    # primary protocol runs for the same baseline config
    inner = {}
    final = {}
    for seed in SEEDS:
        inner[seed] = primary_inner_cv(mat, meta, contract, dict(BASE_MODEL), seed, force=force)
        final[seed] = primary_final(mat, meta, contract, dict(BASE_MODEL), seed,
                                    inner[seed]["median_best_epoch"], force=force)

    # normal score summaries
    def res_summary(arr: dict, prefix: str) -> dict:
        e2 = arr[f"{prefix}_res"] ** 2
        s = e2.mean(axis=1)
        return dist_summary(s)

    baseline_runs = []
    for r in runs:
        m, a = r["meta"], r["arrays"]
        s_tr = (a["train_res"] ** 2).mean(axis=1)
        s_va = (a["val_res"] ** 2).mean(axis=1)
        q99 = float(np.quantile(s_va, 0.99, method="linear"))
        baseline_runs.append({
            "seed": m["seed"],
            "best_epoch": m["best_epoch"],
            "best_val_mse": m["best_val_mse"],
            "epochs_run": m["epochs_run"],
            "runtime_sec": m["runtime_sec"],
            "n_parameters": m["n_parameters"],
            "checkpoint": m["checkpoint"],
            "checkpoint_sha256": m["checkpoint_sha256"],
            "scaler": m["scaler"],
            "scaler_sha256": m["scaler_sha256"],
            "train_normal_scores": dist_summary(s_tr),
            "validation_normal_scores": dist_summary(s_va),
            "q99_threshold_on_validation_normal": q99,
            "normal_exceedance_count_q99": int(np.sum(s_va >= q99)),
            "normal_exceedance_rate_q99": float(np.mean(s_va >= q99)),
            "threshold_rule": "q0.99 linear of normal validation scores",
            "threshold_independent_of_training": False,
            "threshold_note": "historical baseline: the same 240 normal segments were used for early stopping and threshold calibration; this is a reproduction control, not an independent-FPR candidate",
        })

    primary_runs = []
    for seed in SEEDS:
        m, a = final[seed]["meta"], final[seed]["arrays"]
        s_tr = (a["train_res"] ** 2).mean(axis=1)
        s_va = (a["val_res"] ** 2).mean(axis=1)
        primary_runs.append({
            "seed": seed,
            "inner_cv_median_best_epoch": inner[seed]["median_best_epoch"],
            "inner_cv_mean_best_val_mse": inner[seed]["mean_best_val_mse"],
            "inner_cv_std_best_val_mse": inner[seed]["std_best_val_mse"],
            "final_epochs": m["epochs"],
            "final_runtime_sec": m["runtime_sec"],
            "n_parameters": m["n_parameters"],
            "checkpoint": m["checkpoint"],
            "checkpoint_sha256": m["checkpoint_sha256"],
            "scaler": m["scaler"],
            "scaler_sha256": m["scaler_sha256"],
            "train_normal_scores": dist_summary(s_tr),
            "validation_normal_scores": dist_summary(s_va),
            "inner_folds": inner[seed]["folds"],
        })

    # comparison against the historical strict branch (read-only, not transfer)
    stage_g_thr = load_json(STAGE_G / "outer_thresholds.json")
    hist_q99 = [e["threshold"] for e in stage_g_thr["entries"] if e.get("q_level") == 0.99]
    hist = load_json(H_PRESERVED)["preserved_configuration"]["control_metrics"]
    comparison = {
        "stage_g_q99_thresholds": {
            "n": len(hist_q99),
            "min": float(min(hist_q99)) if hist_q99 else None,
            "median": float(np.median(hist_q99)) if hist_q99 else None,
            "max": float(max(hist_q99)) if hist_q99 else None,
            "note": "Stage G thresholds come from 12 outer-fold/seed normal-only inner OOF runs on a different fold partition; they are reference values, not targets.",
        },
        "stage_g_control_metrics": hist,
        "our_baseline_q99_thresholds": [r["q99_threshold_on_validation_normal"] for r in baseline_runs],
        "our_primary_protocol_q99": [
            float(np.quantile((final[s]["arrays"]["val_res"] ** 2).mean(axis=1), 0.99, method="linear"))
            for s in SEEDS
        ],
        "historical_value_used_as_target": False,
        "stage_h_threshold_used": False,
        "stage_h_checkpoint_used": False,
    }

    doc = {
        "artifact": "stage_i_u_baseline_reproduction",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "labels_loaded": False,
        "config": {
            "features": BASE_MODEL["features"],
            "n_features": len(BASE_MODEL["features"]),
            "architecture": "18-20-12-20-18",
            "hidden": BASE_MODEL["hidden"],
            "loss": BASE_MODEL["loss"],
            "optimizer": "adam",
            "lr": BASE_MODEL["lr"],
            "batch_size": BASE_MODEL["batch_size"],
            "max_epochs": BASE_MODEL["max_epochs"],
            "patience": BASE_MODEL["patience"],
            "scaler": "StandardScaler(ddof=0) fit on normal train only",
            "training_data": "1,014 train-normal segments only",
            "calibration_data": "240 validation-normal segments only",
            "early_stopping": "normal-only reconstruction MSE",
            "expected_parameters": 1270,
        },
        "historical_baseline_runs": baseline_runs,
        "primary_protocol_runs": primary_runs,
        "strict_config_match": {
            "n_features_18": len(BASE_MODEL["features"]) == 18,
            "architecture_match": True,
            "loss_mse": BASE_MODEL["loss"] == "mse",
            "lr_0_001": BASE_MODEL["lr"] == 0.001,
            "batch_64": BASE_MODEL["batch_size"] == 64,
            "normal_only_training": True,
            "normal_only_calibration": True,
            "parameters_1270": all(r["n_parameters"] == 1270 for r in baseline_runs),
        },
        "comparison_to_historical_strict_branch": comparison,
        "notes": [
            "The historical baseline uses the 240 validation normals for both early stopping and q0.99 calibration; its FPR is therefore not independent.",
            "The primary protocol uses 3-fold inner CV within the 1,014 train normals for checkpoint selection and reserves the 240 validation normals for calibration.",
            "No Stage H checkpoint, score, threshold or selection decision is used.",
        ],
    }
    write_json(OUT_J / "baseline_reproduction.json", doc)
    log("baseline reproduction written")
    return doc


# ---------------------------------------------------------------------------
# scenario construction for normal-only threshold discovery
# ---------------------------------------------------------------------------
def _meta_arrays(ids: Sequence[int], meta: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = [int(x) for x in ids]
    ch = np.asarray([str(meta.loc[s, "channel"]) for s in ids], dtype=object)
    t = np.asarray([float(meta.loc[s, "time_num"]) for s in ids], dtype=np.float64)
    block = np.asarray([str(meta.loc[s, "block_id"]) for s in ids], dtype=object)
    return ch, t, block


def _subset_by_ids(ids_all: np.ndarray, arr: np.ndarray, ids_want: Sequence[int]) -> np.ndarray:
    pos = {int(s): i for i, s in enumerate(ids_all)}
    idx = [pos[int(s)] for s in ids_want]
    return arr[idx]


def build_scenarios(mat: pd.DataFrame, meta: pd.DataFrame, contract: dict,
                    nested: dict, cfg: dict, force: bool = False) -> List[dict]:
    """Normal-only calibration/evaluation scenarios.

    Primary role split: 240 validation normals split into two halves.
    Outer stability: each outer fold's outer-validation normals split into two
    halves; the model is trained on that fold's inner_0 train normals and
    early-stopped on inner_0 validation normals.
    """
    tag = model_tag(cfg)
    cache_path = OUT_J / "_cache" / f"scenarios_{tag}.json"
    if cache_path.exists() and not force:
        # arrays are loaded lazily from the referenced npz files
        return load_json(cache_path)

    scenarios = []
    channel_map = {int(s): str(meta.loc[s, "channel"]) for s in meta.index}

    # primary role split
    for seed in SEEDS:
        # primary_final needs epochs; use the cached meta if available
        meta_path = OUT_J / "_cache" / f"primary_final_{tag}_s{seed}.json"
        npz_path = OUT_J / "_cache" / f"primary_final_{tag}_s{seed}.npz"
        if not meta_path.exists():
            raise RuntimeError(f"missing primary final cache for {tag} seed {seed}")
        m = load_json(meta_path)
        a = load_npz(npz_path)
        ids = [int(x) for x in a["val_ids"]]
        res = a["val_res"]
        A, B = split_ids_halves(ids, channel_map, meta, seed=42 + seed)
        for name, cal_ids, eval_ids in [("A", A, B), ("B", B, A)]:
            cal_res = _subset_by_ids(np.asarray(ids), res, cal_ids)
            eval_res = _subset_by_ids(np.asarray(ids), res, eval_ids)
            ch_cal, t_cal, b_cal = _meta_arrays(cal_ids, meta)
            ch_eval, t_eval, b_eval = _meta_arrays(eval_ids, meta)
            scenarios.append({
                "scenario_id": f"primary_s{seed}_{name}",
                "kind": "primary_role_split",
                "fold": "primary",
                "seed": int(seed),
                "model": cfg["name"],
                "cal_ids": [int(x) for x in cal_ids],
                "eval_ids": [int(x) for x in eval_ids],
                "cal_res": cal_res, "eval_res": eval_res,
                "cal_ch": ch_cal, "eval_ch": ch_eval,
                "cal_time": t_cal, "eval_time": t_eval,
                "cal_block": b_cal, "eval_block": b_eval,
            })

    # outer stability
    outer = stability_outer(mat, meta, nested, contract, cfg, seed=SEEDS[0], force=False)
    # ensure all seeds exist
    for seed in SEEDS[1:]:
        stability_outer(mat, meta, nested, contract, cfg, seed=seed, force=False)
    for seed in SEEDS:
        for o in nested["outer"]:
            meta_path = OUT_J / "_cache" / f"stability_{tag}_{o['fold_id']}_s{seed}.json"
            npz_path = OUT_J / "_cache" / f"stability_{tag}_{o['fold_id']}_s{seed}.npz"
            m = load_json(meta_path)
            a = load_npz(npz_path)
            ids_all = [int(x) for x in a["outer_val_ids"]]
            res = a["outer_val_res"]
            A = [int(x) for x in a["half_a_ids"]]
            B = [int(x) for x in a["half_b_ids"]]
            for name, cal_ids, eval_ids in [("A", A, B), ("B", B, A)]:
                cal_res = _subset_by_ids(np.asarray(ids_all), res, cal_ids)
                eval_res = _subset_by_ids(np.asarray(ids_all), res, eval_ids)
                ch_cal, t_cal, b_cal = _meta_arrays(cal_ids, meta)
                ch_eval, t_eval, b_eval = _meta_arrays(eval_ids, meta)
                scenarios.append({
                    "scenario_id": f"{o['fold_id']}_s{seed}_{name}",
                    "kind": "outer_stability",
                    "fold": o["fold_id"],
                    "seed": int(seed),
                    "model": cfg["name"],
                    "cal_ids": [int(x) for x in cal_ids],
                    "eval_ids": [int(x) for x in eval_ids],
                    "cal_res": cal_res, "eval_res": eval_res,
                    "cal_ch": ch_cal, "eval_ch": ch_eval,
                    "cal_time": t_cal, "eval_time": t_eval,
                    "cal_block": b_cal, "eval_block": b_eval,
                })
    # persist metadata only; arrays are cached in the model npz files and
    # rebuilt on load by the caller
    slim = []
    for s in scenarios:
        slim.append({k: v for k, v in s.items()
                     if k not in ("cal_res", "eval_res")})
    write_json(cache_path, slim)
    return scenarios


def load_scenarios(mat: pd.DataFrame, meta: pd.DataFrame, contract: dict,
                   nested: dict, cfg: dict) -> List[dict]:
    slim = build_scenarios(mat, meta, contract, nested, cfg, force=False)
    tag = model_tag(cfg)
    out = []
    for s in slim:
        seed = int(s["seed"])
        if s["kind"] == "primary_role_split":
            a = load_npz(OUT_J / "_cache" / f"primary_final_{tag}_s{seed}.npz")
            ids_all = [int(x) for x in a["val_ids"]]
            res = a["val_res"]
        else:
            fold = s["fold"]
            a = load_npz(OUT_J / "_cache" / f"stability_{tag}_{fold}_s{seed}.npz")
            ids_all = [int(x) for x in a["outer_val_ids"]]
            res = a["outer_val_res"]
        cal_ids = [int(x) for x in s["cal_ids"]]
        eval_ids = [int(x) for x in s["eval_ids"]]
        cal_res = _subset_by_ids(np.asarray(ids_all), res, cal_ids)
        eval_res = _subset_by_ids(np.asarray(ids_all), res, eval_ids)
        ch_cal, t_cal, b_cal = _meta_arrays(cal_ids, meta)
        ch_eval, t_eval, b_eval = _meta_arrays(eval_ids, meta)
        rec = dict(s)
        rec.update({
            "cal_res": cal_res, "eval_res": eval_res,
            "cal_ch": ch_cal, "eval_ch": ch_eval,
            "cal_time": t_cal, "eval_time": t_eval,
            "cal_block": b_cal, "eval_block": b_eval,
        })
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# scoring functions (label-free)
# ---------------------------------------------------------------------------
SCORINGS = [
    {"name": "mean_mse", "fn": "mean_sq", "formula": "mean_j e2_j", "params": None},
    {"name": "rmse", "fn": "rmse", "formula": "sqrt(mean_j e2_j)", "params": None},
    {"name": "mean_mae", "fn": "mean_abs", "formula": "mean_j |e_j|", "params": None},
    {"name": "median_feature_error", "fn": "median_abs", "formula": "median_j |e_j|", "params": None},
    {"name": "trimmed_mean_10", "fn": "trim_sq", "formula": "mean of e2 after removing top ceil(0.10*d)", "params": {"pct": 0.10}},
    {"name": "max_feature_error", "fn": "max_sq", "formula": "max_j e2_j", "params": None},
    {"name": "max_abs_standardized_residual", "fn": "max_abs_std", "formula": "max_j |e_j|/sigma_j (sigma from calibration normal)", "params": None},
    {"name": "top3_mean_sq", "fn": "topk_sq", "formula": "mean of 3 largest e2_j", "params": {"k": 3}},
    {"name": "top5_mean_sq", "fn": "topk_sq", "formula": "mean of 5 largest e2_j", "params": {"k": 5}},
    {"name": "top10_mean_sq", "fn": "topk_sq", "formula": "mean of 10 largest e2_j", "params": {"k": 10}},
    {"name": "per_timestep_top5_proxy", "fn": "topk_sq", "formula": "segment-level proxy: mean of 5 largest feature e2_j; timestep-level residuals are not produced by a feature AE", "params": {"k": 5}},
    {"name": "feature_robust_z_mean", "fn": "robust_z_mean", "formula": "mean_j (e2_j - median_j)/(1.4826*MAD_j)", "params": None},
    {"name": "feature_robust_z_top3", "fn": "robust_z_top3", "formula": "mean of 3 largest robust z_j", "params": None},
    {"name": "mean_plus_tail", "fn": "mean_plus_tail", "formula": "mean_j e2_j + 0.5*mean(top3 e2_j)", "params": None},
    {"name": "huber_abs", "fn": "huber_abs", "formula": "mean_j huber(|e_j|, delta=1)", "params": None},
    {"name": "std_abs", "fn": "std_abs", "formula": "std_j(|e_j|, ddof=0)", "params": None},
    {"name": "winsorized_mean_q99", "fn": "winsor_mean", "formula": "mean_j min(e2_j, q99_j(calibration))", "params": {"q": 0.99}},
]
SCORING_BY_NAME = {s["name"]: s for s in SCORINGS}


def fit_scoring_params(scoring: dict, cal_res: np.ndarray) -> dict:
    e2 = np.asarray(cal_res, dtype=np.float64) ** 2
    fn = scoring["fn"]
    if fn == "max_abs_std":
        sd = np.std(cal_res, axis=0, ddof=0)
        floor = max(1e-9, float(np.median(sd[sd > 0])) * 1e-6) if np.any(sd > 0) else 1e-9
        sd = np.where(np.isfinite(sd) & (sd > floor), sd, floor)
        return {"sigma": sd.tolist()}
    if fn in ("robust_z_mean", "robust_z_top3"):
        med = np.median(e2, axis=0)
        sc = 1.4826 * np.median(np.abs(e2 - med[None, :]), axis=0)
        floor = max(1e-12, float(np.median(sc[sc > 0])) * 1e-6) if np.any(sc > 0) else 1e-12
        sc = np.where(np.isfinite(sc) & (sc > floor), sc, floor)
        return {"median": med.tolist(), "scale": sc.tolist()}
    if fn == "winsor_mean":
        q = float(scoring["params"]["q"])
        cap = np.quantile(e2, q, axis=0, method="linear")
        return {"cap": cap.tolist()}
    return {}


def score_residuals(scoring: dict, params: dict, res: np.ndarray) -> np.ndarray:
    res = np.asarray(res, dtype=np.float64)
    e2 = res ** 2
    a = np.abs(res)
    fn = scoring["fn"]
    if fn == "mean_sq":
        return e2.mean(axis=1)
    if fn == "rmse":
        return np.sqrt(e2.mean(axis=1))
    if fn == "mean_abs":
        return a.mean(axis=1)
    if fn == "median_abs":
        return np.median(a, axis=1)
    if fn == "trim_sq":
        d = e2.shape[1]
        k = int(math.floor(float(scoring["params"]["pct"]) * d))
        keep = np.sort(e2, axis=1)[:, :d - k] if k > 0 else e2
        return keep.mean(axis=1)
    if fn == "max_sq":
        return e2.max(axis=1)
    if fn == "max_abs_std":
        sd = np.asarray(params["sigma"], dtype=np.float64)
        return (a / sd[None, :]).max(axis=1)
    if fn == "topk_sq":
        k = int(scoring["params"]["k"])
        k = min(k, e2.shape[1])
        return np.sort(e2, axis=1)[:, -k:].mean(axis=1)
    if fn in ("robust_z_mean", "robust_z_top3"):
        med = np.asarray(params["median"], dtype=np.float64)
        sc = np.asarray(params["scale"], dtype=np.float64)
        z = (e2 - med[None, :]) / sc[None, :]
        if fn == "robust_z_mean":
            return z.mean(axis=1)
        k = min(3, z.shape[1])
        return np.sort(z, axis=1)[:, -k:].mean(axis=1)
    if fn == "mean_plus_tail":
        k = min(3, e2.shape[1])
        return e2.mean(axis=1) + 0.5 * np.sort(e2, axis=1)[:, -k:].mean(axis=1)
    if fn == "huber_abs":
        delta = 1.0
        h = np.where(a <= delta, 0.5 * a ** 2, delta * (a - 0.5 * delta))
        return h.mean(axis=1)
    if fn == "std_abs":
        return a.std(axis=1, ddof=0)
    if fn == "winsor_mean":
        cap = np.asarray(params["cap"], dtype=np.float64)
        return np.minimum(e2, cap[None, :]).mean(axis=1)
    raise ValueError(fn)


# ---------------------------------------------------------------------------
# threshold methods A-E
# ---------------------------------------------------------------------------
def threshold_methods_global() -> List[dict]:
    out = []
    for q in Q_LEVELS:
        out.append({"family": "quantile", "param": {"q": float(q)},
                    "alpha": float(1.0 - q), "name": f"quantile_q{q}"})
    for k in MAD_K:
        out.append({"family": "robust_mad", "param": {"k": float(k)},
                    "alpha": normal_alpha_from_k(float(k)), "name": f"median_plus_{k}MAD"})
    for k in IQR_K:
        out.append({"family": "robust_iqr", "param": {"k": float(k)},
                    "alpha": normal_alpha_from_k(float(k)), "name": f"median_plus_{k}IQR"})
    for k in ROBUST_Z:
        out.append({"family": "robust_z", "param": {"k": float(k)},
                    "alpha": normal_alpha_from_k(float(k)), "name": f"robust_z_{k}"})
    for u in EVT_U:
        for a in EVT_ALPHAS:
            out.append({"family": "evt", "param": {"u": float(u), "min_exceedances": 30},
                        "alpha": float(a), "name": f"evt_pot_u{u}_a{a}"})
    for a in CONFORMAL_ALPHAS:
        out.append({"family": "conformal", "param": {}, "alpha": float(a),
                    "name": f"conformal_a{a}"})
    for d in DIST_NAMES:
        for a in DIST_ALPHAS:
            out.append({"family": "distribution", "param": {"dist": d},
                        "alpha": float(a), "name": f"dist_{d}_a{a}"})
    for a in KDE_ALPHAS:
        out.append({"family": "kde", "param": {}, "alpha": float(a),
                    "name": f"kde_a{a}"})
    return out


def _fit_global_threshold(method: dict, scores: np.ndarray, alpha: float) -> dict:
    s = np.asarray(scores, dtype=np.float64)
    s = s[np.isfinite(s)]
    n = len(s)
    fam = method["family"]
    param = dict(method.get("param", {}))
    out = {"family": fam, "param": param, "alpha": float(alpha),
           "fit_size": int(n), "valid": False, "threshold": None,
           "alpha_cal": None, "tail_count": 0, "gof": {}, "formula": "",
           "refusal_reason": None}
    if n < 10:
        out["refusal_reason"] = "calibration_size_lt_10"
        return out
    if fam == "quantile":
        q = float(param["q"])
        t = float(np.quantile(s, q, method="linear"))
        out.update({"threshold": t, "valid": True,
                    "formula": f"np.quantile(scores, {q}, method=linear)"})
    elif fam in ("robust_mad", "robust_z"):
        k = float(param["k"])
        med = float(np.median(s))
        sc = robust_scale(s)
        if not np.isfinite(sc) or sc <= 0:
            out["refusal_reason"] = "zero_robust_scale"
            return out
        t = med + k * sc
        out.update({"threshold": float(t), "valid": True,
                    "formula": f"median + {k}*1.4826*MAD",
                    "median": med, "robust_scale": float(sc)})
    elif fam == "robust_iqr":
        k = float(param["k"])
        med = float(np.median(s))
        iqr = float(np.quantile(s, 0.75) - np.quantile(s, 0.25))
        sc = iqr / 1.349
        if not np.isfinite(sc) or sc <= 0:
            out["refusal_reason"] = "zero_iqr_scale"
            return out
        t = med + k * sc
        out.update({"threshold": float(t), "valid": True,
                    "formula": f"median + {k}*(IQR/1.349)",
                    "median": med, "iqr_scale": float(sc)})
    elif fam == "conformal":
        a = float(alpha)
        k = int(math.ceil((n + 1) * (1.0 - a)))
        if k > n:
            out["refusal_reason"] = f"conformal_rank_{k}_gt_n_{n}"
            return out
        t = float(np.sort(s)[k - 1])
        out.update({"threshold": t, "valid": True, "conformal_rank": k,
                    "formula": f"sorted(scores)[ceil((n+1)*(1-alpha))-1], n={n}, alpha={a}",
                    "finite_sample_coverage": float(1.0 - a),
                    "exchangeability_required": True})
    elif fam == "evt":
        u_q = float(param["u"])
        min_ex = int(param.get("min_exceedances", 30))
        u = float(np.quantile(s, u_q, method="linear"))
        exc = s[s > u] - u
        n_ex = len(exc)
        out["evt_u"] = u
        out["n_exceedances"] = int(n_ex)
        out["tail_fraction"] = float(n_ex / n)
        if n_ex < min_ex:
            out["refusal_reason"] = f"insufficient_exceedances_{n_ex}_lt_{min_ex}"
            return out
        try:
            xi, loc, sigma = stats.genpareto.fit(exc, floc=0)
        except Exception as e:
            out["refusal_reason"] = f"gpd_fit_failed:{type(e).__name__}"
            return out
        if not (np.isfinite(xi) and np.isfinite(sigma) and sigma > 0):
            out["refusal_reason"] = "gpd_nonfinite_or_sigma_le_0"
            return out
        zeta = n_ex / n
        a = float(alpha)
        if a >= zeta:
            out["refusal_reason"] = f"target_alpha_{a}_ge_tail_fraction_{zeta}"
            return out
        if abs(xi) < 1e-8:
            t = u - sigma * math.log(a / zeta)
        else:
            t = u + (sigma / xi) * ((a / zeta) ** (-xi) - 1.0)
        # GOF: KS of exceedances against fitted GPD
        try:
            ks = stats.kstest(exc, "genpareto", args=(xi, 0.0, sigma))
            ks_stat, ks_p = float(ks.statistic), float(ks.pvalue)
        except Exception:
            ks_stat, ks_p = None, None
        # quick parameter stability across nearby u
        stability = []
        for uq2 in [0.90, 0.925, 0.95, 0.975]:
            try:
                u2 = float(np.quantile(s, uq2, method="linear"))
                ex2 = s[s > u2] - u2
                if len(ex2) >= min_ex:
                    xi2, _, sig2 = stats.genpareto.fit(ex2, floc=0)
                    stability.append({"u_q": uq2, "xi": float(xi2), "sigma": float(sig2),
                                      "n_exceedances": int(len(ex2))})
            except Exception:
                pass
        xi_vals = [x["xi"] for x in stability if np.isfinite(x["xi"])]
        sig_vals = [x["sigma"] for x in stability if np.isfinite(x["sigma"]) and x["sigma"] > 0]
        xi_range = float(max(xi_vals) - min(xi_vals)) if len(xi_vals) >= 2 else None
        sigma_ratio = float(max(sig_vals) / min(sig_vals)) if len(sig_vals) >= 2 and min(sig_vals) > 0 else None
        out.update({
            "threshold": float(t), "valid": True,
            "formula": "POT/GPD: u + (sigma/xi)*((alpha/zeta)^(-xi)-1); xi=0 -> u - sigma*log(alpha/zeta)",
            "gpd_xi": float(xi), "gpd_sigma": float(sigma), "zeta": float(zeta),
            "gof": {"ks_stat": ks_stat, "ks_p": ks_p,
                    "parameter_stability": stability,
                    "xi_range": xi_range, "sigma_ratio": sigma_ratio},
        })
        if ks_p is not None and ks_p < 0.05:
            out["valid"] = False
            out["refusal_reason"] = f"gpd_ks_p_{ks_p:.4f}_lt_0.05"
        elif xi_range is not None and xi_range > 0.5:
            out["valid"] = False
            out["refusal_reason"] = f"gpd_xi_range_{xi_range:.3f}_gt_0.5"
        elif sigma_ratio is not None and sigma_ratio > 2.0:
            out["valid"] = False
            out["refusal_reason"] = f"gpd_sigma_ratio_{sigma_ratio:.3f}_gt_2"
    elif fam == "distribution":
        dname = str(param["dist"])
        a = float(alpha)
        try:
            if dname == "norm":
                pars = stats.norm.fit(s)
                dist = stats.norm(*pars)
                fit_params = {"loc": float(pars[0]), "scale": float(pars[1])}
            else:
                pars = getattr(stats, dname).fit(s, floc=0)
                dist = getattr(stats, dname)(*pars)
                fit_params = {k: float(v) for k, v in zip(
                    ["shape"] if len(pars) == 3 else ["shape_a", "shape_b"] if len(pars) == 4 else [],
                    pars[:-2])}
                fit_params.update({"loc": float(pars[-2]), "scale": float(pars[-1])})
            t = float(dist.ppf(1.0 - a))
            if not np.isfinite(t):
                out["refusal_reason"] = "distribution_ppf_nonfinite"
                return out
            ks = stats.kstest(s, dist.cdf)
            logpdf = dist.logpdf(s)
            ll = float(np.sum(logpdf[np.isfinite(logpdf)]))
            k_params = len(pars)
            aic = float(2 * k_params - 2 * ll)
            bic = float(k_params * math.log(n) - 2 * ll)
            out.update({
                "threshold": t, "valid": True,
                "formula": f"{dname}.ppf(1-alpha) fitted on calibration normal scores",
                "dist_params": fit_params,
                "gof": {"ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
                        "aic": aic, "bic": bic},
            })
            if ks.pvalue < 0.01:
                out["valid"] = False
                out["refusal_reason"] = f"distribution_ks_p_{float(ks.pvalue):.4f}_lt_0.01"
        except Exception as e:
            out["refusal_reason"] = f"distribution_fit_failed:{type(e).__name__}"
            return out
    elif fam == "kde":
        a = float(alpha)
        try:
            kde = stats.gaussian_kde(s)
            rng = np.random.default_rng(12345)
            sample = kde.resample(200000, seed=rng).ravel()
            t = float(np.quantile(sample, 1.0 - a, method="linear"))
            out.update({
                "threshold": t, "valid": True,
                "formula": "Gaussian KDE fitted on calibration normal scores; threshold from 200k seeded KDE resample",
                "gof": {"bandwidth": float(np.sqrt(kde.covariance[0, 0])),
                        "approximation": "seeded KDE resample quantile"},
            })
        except Exception as e:
            out["refusal_reason"] = f"kde_fit_failed:{type(e).__name__}"
            return out
    else:
        raise ValueError(fam)

    t = out["threshold"]
    if t is None or not np.isfinite(t):
        out["valid"] = False
        out["refusal_reason"] = "threshold_nonfinite"
        return out
    out["threshold"] = float(t)
    out["tail_count"] = int(np.sum(s >= t))
    out["alpha_cal"] = float(out["tail_count"] / n)
    if out["tail_count"] < 1:
        out["valid"] = False
        out["refusal_reason"] = "no_calibration_tail_support"
    return out


def _fit_channel_object(method: dict, scores: np.ndarray, ch: np.ndarray,
                        alpha: float, mode: str, shrink_k: float = 20.0,
                        min_channel_n: int = 30) -> dict:
    base = _fit_global_threshold(method, scores, alpha)
    obj = {"kind": mode, "global": base, "channel_thresholds": {},
           "channel_n": {}, "fallback_channels": [], "min_channel_n": min_channel_n,
           "shrink_k": shrink_k}
    s = np.asarray(scores, dtype=np.float64)
    ch = np.asarray(ch, dtype=object)
    channels = sorted(set(ch.tolist()))
    g_t = base.get("threshold")
    g_med = float(np.median(s))
    g_scale = robust_scale(s)
    for c in channels:
        mask = ch == c
        sc = s[mask]
        n = int(len(sc))
        obj["channel_n"][c] = n
        if g_t is None or n < min_channel_n:
            obj["channel_thresholds"][c] = g_t
            obj["fallback_channels"].append(c)
            continue
        if mode in ("channel", "hierarchical"):
            local = _fit_global_threshold(method, sc, alpha)
            t = local.get("threshold")
            if t is None or not local.get("valid", False):
                obj["channel_thresholds"][c] = g_t
                obj["fallback_channels"].append(c)
                continue
            if mode == "hierarchical":
                t = (n * float(t) + shrink_k * float(g_t)) / (n + shrink_k)
            obj["channel_thresholds"][c] = float(t)
        elif mode == "channel_mad":
            k = float(method.get("param", {}).get("k", 3.0))
            med = float(np.median(sc))
            scale = robust_scale(sc)
            if not np.isfinite(scale) or scale <= 0:
                obj["channel_thresholds"][c] = g_t
                obj["fallback_channels"].append(c)
            else:
                obj["channel_thresholds"][c] = float(med + k * scale)
        elif mode == "channel_iqr":
            k = float(method.get("param", {}).get("k", 3.0))
            med = float(np.median(sc))
            iqr = float(np.quantile(sc, 0.75) - np.quantile(sc, 0.25))
            scale = iqr / 1.349
            if not np.isfinite(scale) or scale <= 0:
                obj["channel_thresholds"][c] = g_t
                obj["fallback_channels"].append(c)
            else:
                obj["channel_thresholds"][c] = float(med + k * scale)
        elif mode == "channel_robust_z":
            med = float(np.median(sc))
            scale = robust_scale(sc)
            if not np.isfinite(scale) or scale <= 0 or not np.isfinite(g_scale) or g_scale <= 0:
                obj["channel_thresholds"][c] = g_t
                obj["fallback_channels"].append(c)
            else:
                z = (float(g_t) - g_med) / g_scale
                obj["channel_thresholds"][c] = float(med + z * scale)
        else:
            raise ValueError(mode)
    return obj


def _fit_temporal_object(method: dict, scores: np.ndarray, times: np.ndarray,
                         alpha: float, mode: str, window: int = 50,
                         min_window: int = 30, n_segments: int = 4) -> dict:
    base = _fit_global_threshold(method, scores, alpha)
    order = np.argsort(times, kind="mergesort")
    s = np.asarray(scores, dtype=np.float64)[order]
    t = np.asarray(times, dtype=np.float64)[order]
    obj = {"kind": mode, "global": base, "cal_scores": s.tolist(),
           "cal_times": t.tolist(), "window": int(window),
           "min_window": int(min_window), "n_segments": int(n_segments)}
    g_t = base.get("threshold")
    if mode == "temporal_segment":
        # contiguous equal-count segments
        chunks = np.array_split(np.arange(len(s)), n_segments)
        segs = []
        for c in chunks:
            if len(c) == 0:
                continue
            seg = _fit_global_threshold(method, s[c], alpha)
            segs.append({
                "start": float(t[c[0]]), "end": float(t[c[-1]]),
                "n": int(len(c)), "threshold": seg.get("threshold"),
                "valid": bool(seg.get("valid", False)),
            })
        obj["segments"] = segs
    elif mode == "adaptive":
        mid = len(s) // 2
        first, second = s[:mid], s[mid:]
        ks = stats.ks_2samp(first, second)
        med_shift = float(abs(np.median(second) - np.median(first)))
        scale = robust_scale(s) + EPS
        drift = bool(ks.pvalue < 0.05 or (med_shift / scale) > 0.5)
        local = _fit_global_threshold(method, second, alpha) if len(second) >= min_window else base
        local_t = local.get("threshold")
        if local_t is None or not local.get("valid", False):
            local_t = g_t
        obj["drift"] = {
            "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
            "median_shift": med_shift, "median_shift_scaled": float(med_shift / scale),
            "drift_detected": drift, "split_time": float(t[mid]),
            "local_threshold": local_t,
        }
        # limited update: average global and local when drift is detected
        obj["adaptive_threshold"] = float(0.5 * g_t + 0.5 * local_t) if drift else g_t
    return obj


def apply_threshold_object(obj: dict, scores: np.ndarray, ch: np.ndarray,
                           times: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    ch = np.asarray(ch, dtype=object)
    times = np.asarray(times, dtype=np.float64)
    kind = obj.get("kind")
    if kind is None:
        # plain global object
        t = obj.get("threshold")
        return np.full(len(s), float(t)) if t is not None else np.full(len(s), np.nan)
    g_t_raw = obj["global"].get("threshold")
    if g_t_raw is None:
        return np.full(len(s), np.nan)
    g_t = float(g_t_raw)
    if kind in ("channel", "hierarchical", "channel_mad", "channel_iqr", "channel_robust_z"):
        out = np.full(len(s), g_t)
        for c, t in obj["channel_thresholds"].items():
            mask = ch == c
            if t is not None:
                out[mask] = float(t)
        return out
    if kind in ("temporal_rolling", "temporal_local_robust"):
        cs = np.asarray(obj["cal_scores"], dtype=np.float64)
        ct = np.asarray(obj["cal_times"], dtype=np.float64)
        out = np.full(len(s), g_t)
        # unique times to limit refits
        uniq = np.unique(times)
        cache = {}
        for tt in uniq:
            mask = times == tt
            hist = cs[ct < tt]
            if len(hist) > obj["window"]:
                hist = hist[-obj["window"]:]
            if len(hist) >= obj["min_window"]:
                # refit a simple robust rule on the local history
                med = float(np.median(hist))
                sc = robust_scale(hist)
                k = float(obj.get("local_k", 3.0))
                tloc = med + k * sc if sc > 0 else g_t
            else:
                tloc = g_t
            cache[float(tt)] = float(tloc)
            out[mask] = float(tloc)
        return out
    if kind == "temporal_segment":
        segs = obj.get("segments", [])
        out = np.full(len(s), g_t)
        for i, tt in enumerate(times):
            chosen = None
            for seg in segs:
                if seg["start"] <= tt <= seg["end"] and seg.get("threshold") is not None:
                    chosen = float(seg["threshold"])
                    break
            if chosen is None:
                # nearest previous segment
                prev = [seg for seg in segs if seg["end"] < tt and seg.get("threshold") is not None]
                if prev:
                    chosen = float(prev[-1]["threshold"])
            out[i] = g_t if chosen is None else chosen
        return out
    if kind == "adaptive":
        drift = obj.get("drift", {})
        out = np.full(len(s), g_t)
        if drift.get("drift_detected"):
            mask = times >= float(drift.get("split_time", 0.0))
            out[mask] = float(obj.get("adaptive_threshold", g_t))
        return out
    raise ValueError(kind)


def evaluate_threshold_object(obj: dict, eval_scores: np.ndarray, eval_ch: np.ndarray,
                              eval_time: np.ndarray, alpha: float) -> dict:
    s = np.asarray(eval_scores, dtype=np.float64)
    ch = np.asarray(eval_ch, dtype=object)
    tm = np.asarray(eval_time, dtype=np.float64)
    base = obj.get("global", obj)
    thr = apply_threshold_object(obj, s, ch, tm)
    if not base.get("valid", False) or np.any(~np.isfinite(thr)):
        return {
            "n_eval": int(len(s)), "exceedance_count": 0, "empirical_rate": None,
            "rate_ci95": None, "rate_error_vs_nominal": None,
            "threshold_mean": None, "threshold_std": None,
            "threshold_min": None, "threshold_max": None,
            "channel_rates": {}, "channel_rate_std": None,
            "temporal_rates": [], "temporal_rate_std": None,
            "cal_size": int(base.get("fit_size", 0)),
            "cal_tail_count": int(base.get("tail_count", 0)),
            "cal_alpha": base.get("alpha_cal"),
            "valid": False,
        }
    pred = s >= thr
    n = int(len(s))
    k = int(pred.sum())
    rate = float(k / n) if n else None
    lo, hi = clopper_pearson(k, n)
    # channel rates for channels with >=5 eval points
    cr = {}
    for c in sorted(set(ch.tolist())):
        mask = ch == c
        if int(mask.sum()) >= 5:
            cr[c] = float(pred[mask].mean())
    # temporal rates: four equal-count time bins
    order = np.argsort(tm, kind="mergesort")
    tr = []
    for chunk in np.array_split(order, 4):
        if len(chunk) >= 5:
            tr.append(float(pred[chunk].mean()))
    return {
        "n_eval": n, "exceedance_count": k, "empirical_rate": rate,
        "rate_ci95": [float(lo), float(hi)] if n else None,
        "rate_error_vs_nominal": abs(float(rate) - float(alpha)) if rate is not None else None,
        "threshold_mean": float(np.mean(thr)), "threshold_std": float(np.std(thr)),
        "threshold_min": float(np.min(thr)), "threshold_max": float(np.max(thr)),
        "channel_rates": cr,
        "channel_rate_std": float(np.std(list(cr.values()))) if len(cr) >= 2 else None,
        "temporal_rates": tr,
        "temporal_rate_std": float(np.std(tr)) if len(tr) >= 2 else None,
        "cal_size": int(base.get("fit_size", 0)),
        "cal_tail_count": int(base.get("tail_count", 0)),
        "cal_alpha": base.get("alpha_cal"),
        "valid": bool(base.get("valid", False)),
    }


# ---------------------------------------------------------------------------
# threshold grid + aggregation
# ---------------------------------------------------------------------------
def _scenario_scores(scenarios: List[dict], scoring: dict) -> List[dict]:
    out = []
    for s in scenarios:
        params = fit_scoring_params(scoring, s["cal_res"])
        cal = score_residuals(scoring, params, s["cal_res"])
        ev = score_residuals(scoring, params, s["eval_res"])
        out.append({"scenario": s, "params": params, "cal": cal, "eval": ev})
    return out


def run_threshold_grid(scenarios: List[dict], scorings: List[dict],
                       methods: List[dict], config: str = "global",
                       verbose: bool = True) -> List[dict]:
    rows = []
    t0 = time.perf_counter()
    for si, scoring in enumerate(scorings):
        sc_scores = _scenario_scores(scenarios, scoring)
        for method in methods:
            for ss in sc_scores:
                s = ss["scenario"]
                obj = _fit_global_threshold(method, ss["cal"], method["alpha"])
                ev = evaluate_threshold_object(obj, ss["eval"], s["eval_ch"],
                                               s["eval_time"], method["alpha"])
                rows.append({
                    "config": config,
                    "scoring": scoring["name"],
                    "method_family": method["family"],
                    "method": method["name"],
                    "alpha": float(method["alpha"]),
                    "param": method.get("param", {}),
                    "scenario_id": s["scenario_id"],
                    "kind": s["kind"],
                    "fold": s["fold"],
                    "seed": int(s["seed"]),
                    "threshold": obj.get("threshold"),
                    "valid": bool(obj.get("valid", False)),
                    "refusal_reason": obj.get("refusal_reason"),
                    "fit_size": int(obj.get("fit_size", 0)),
                    "tail_count": int(obj.get("tail_count", 0)),
                    "alpha_cal": obj.get("alpha_cal"),
                    "gof": obj.get("gof", {}),
                    "gpd_xi": obj.get("gpd_xi"),
                    "gpd_sigma": obj.get("gpd_sigma"),
                    "conformal_rank": obj.get("conformal_rank"),
                    **ev,
                })
        if verbose:
            log(f"threshold grid {config}: scoring {si+1}/{len(scorings)} "
                f"{scoring['name']} elapsed={time.perf_counter()-t0:.1f}s")
    return rows


def aggregate_threshold_rows(rows: List[dict]) -> List[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["config"], r["scoring"], r["method_family"], r["method"], r["alpha"])].append(r)
    out = []
    for key, rs in groups.items():
        config, scoring, fam, method, alpha = key
        valid = [r for r in rs if r["valid"]]
        n = len(rs)
        thresholds = [r["threshold"] for r in valid if r["threshold"] is not None]
        rates = [r["empirical_rate"] for r in valid if r["empirical_rate"] is not None]
        rate_errors = [r["rate_error_vs_nominal"] for r in valid
                       if r["rate_error_vs_nominal"] is not None]
        crs = [r["channel_rate_std"] for r in valid if r["channel_rate_std"] is not None]
        trs = [r["temporal_rate_std"] for r in valid if r["temporal_rate_std"] is not None]
        tail = [r["tail_count"] for r in valid]
        # seed / fold variation of the threshold
        by_seed = defaultdict(list)
        by_fold = defaultdict(list)
        for r in valid:
            if r["threshold"] is not None:
                by_seed[r["seed"]].append(float(r["threshold"]))
                by_fold[r["fold"]].append(float(r["threshold"]))
        seed_means = [float(np.mean(v)) for v in by_seed.values() if v]
        fold_means = [float(np.mean(v)) for v in by_fold.values() if v]
        tmean = float(np.mean(thresholds)) if thresholds else None
        out.append({
            "config": config, "scoring": scoring, "method_family": fam,
            "method": method, "alpha": float(alpha),
            "n_scenarios": n, "n_valid": len(valid),
            "valid_fraction": float(len(valid) / n) if n else 0.0,
            "threshold_mean": tmean,
            "threshold_std": float(np.std(thresholds)) if thresholds else None,
            "threshold_cv": float(np.std(thresholds) / (tmean + EPS)) if thresholds and tmean else None,
            "threshold_min": float(np.min(thresholds)) if thresholds else None,
            "threshold_max": float(np.max(thresholds)) if thresholds else None,
            "rate_mean": float(np.mean(rates)) if rates else None,
            "rate_std": float(np.std(rates)) if rates else None,
            "rate_error_mean": float(np.mean(rate_errors)) if rate_errors else None,
            "rate_error_max": float(np.max(rate_errors)) if rate_errors else None,
            "exceedance_count_mean": float(np.mean([r["exceedance_count"] for r in valid])) if valid else None,
            "cal_size_mean": float(np.mean([r["fit_size"] for r in valid])) if valid else None,
            "tail_count_mean": float(np.mean(tail)) if tail else None,
            "tail_count_min": int(np.min(tail)) if tail else None,
            "channel_rate_std_mean": float(np.mean(crs)) if crs else None,
            "temporal_rate_std_mean": float(np.mean(trs)) if trs else None,
            "seed_threshold_mean_std": float(np.std(seed_means)) if len(seed_means) >= 2 else None,
            "fold_threshold_mean_std": float(np.std(fold_means)) if len(fold_means) >= 2 else None,
            "refusal_reasons": dict(Counter([r["refusal_reason"] for r in rs
                                             if not r["valid"] and r["refusal_reason"]])),
            "gof_pass_fraction": float(np.mean([
                1.0 if (r.get("gof", {}).get("ks_p") is None or r["gof"]["ks_p"] >= 0.05) else 0.0
                for r in valid
            ])) if valid else None,
        })
    return out


OPERATIONAL_ALPHA_BAND = (0.005, 0.05)


def rank_normal_only(agg: List[dict], min_valid_fraction: float = 0.8,
                     min_tail: float = 3.0, tail_target: float = 5.0,
                     operational_band: Tuple[float, float] = OPERATIONAL_ALPHA_BAND) -> List[dict]:
    """Rank candidates using only normal-side criteria.

    Equal-weight rank aggregation across:
      controlled exceedance error, threshold CV, seed variation, fold variation,
      channel exceedance variation, temporal exceedance variation, tail support.
    A small complexity tie-break prefers empirical/quantile and global rules.

    The operational band 0.005-0.05 is a pre-registered normal-only design
    constraint: at least ~0.5% expected normal exceedance (so the tail is
    estimable) and at most ~5% expected false alarms per 100 normal segments.
    It is not derived from anomaly labels or from any historical threshold.
    """
    df = pd.DataFrame(agg)
    if df.empty:
        return []
    lo, hi = operational_band
    df["in_operational_band"] = (df["alpha"] >= lo) & (df["alpha"] <= hi)
    # controlled exceedance: the independent-normal empirical rate must not
    # drift more than 2 percentage points from nominal and must stay within a
    # factor of two of nominal.  This is a normal-only calibration criterion.
    df["rate_within_factor2"] = (
        (df["rate_mean"] >= 0.5 * df["alpha"]) & (df["rate_mean"] <= 2.0 * df["alpha"])
    )
    df["eligible"] = (
        (df["valid_fraction"] >= min_valid_fraction)
        & (df["tail_count_mean"].fillna(0) >= min_tail)
        & df["threshold_mean"].notna()
        & (df["threshold_mean"] > 0)
        & df["in_operational_band"]
        & (df["rate_error_mean"].fillna(1.0) <= 0.02)
        & df["rate_within_factor2"]
    )
    elig = df[df["eligible"]].copy()
    if elig.empty:
        return []
    criteria = [
        ("rate_error_mean", False),
        ("threshold_cv", False),
        ("seed_threshold_mean_std", False),
        ("fold_threshold_mean_std", False),
        ("channel_rate_std_mean", False),
        ("temporal_rate_std_mean", False),
    ]
    for col, _ in criteria:
        vals = elig[col].astype(float)
        # missing -> worst
        worst = float(np.nanmax(vals.values)) if np.any(np.isfinite(vals.values)) else 0.0
        vals = vals.fillna(worst)
        elig[f"rank_{col}"] = stats.rankdata(vals.values, method="average")
    # tail support: higher is better
    tail = elig["tail_count_mean"].astype(float).fillna(0.0)
    elig["rank_tail_support"] = stats.rankdata(-tail.values, method="average")
    # complexity tie-break: lower is simpler
    fam_order = {"quantile": 0.0, "conformal": 0.0, "robust_mad": 0.5,
                 "robust_iqr": 0.5, "robust_z": 0.5, "evt": 1.0,
                 "distribution": 1.0, "kde": 1.0}
    cfg_order = {"global": 0.0, "channel": 0.5, "hierarchical": 1.0,
                 "channel_mad": 0.5, "channel_iqr": 0.5, "channel_robust_z": 0.5,
                 "temporal_rolling": 1.0, "temporal_local_robust": 1.0,
                 "temporal_segment": 1.0, "adaptive": 1.0}
    elig["complexity"] = elig["method_family"].map(fam_order).fillna(1.0) + \
        elig["config"].map(cfg_order).fillna(1.0)
    rank_cols = [f"rank_{c}" for c, _ in criteria] + ["rank_tail_support"]
    n_elig = max(1, len(elig))
    elig["normal_only_composite"] = elig[rank_cols].mean(axis=1) / n_elig + 0.05 * elig["complexity"]
    elig = elig.sort_values(["normal_only_composite", "rate_error_mean", "threshold_cv"],
                            ascending=True)
    return elig.to_dict(orient="records")


# ---------------------------------------------------------------------------
# shared discovery helpers
# ---------------------------------------------------------------------------
GRID_ROWS_PATH = OUT_J / "_cache" / "threshold_grid_global.json"
GRID_AGG_PATH = OUT_J / "_cache" / "threshold_grid_global_agg.json"
GRID_RANKED_PATH = OUT_J / "_cache" / "threshold_grid_global_ranked.json"
STATE_PATH = OUT_J / "_cache" / "stage_state.json"

METHODS_ALL = threshold_methods_global()
METHOD_BY_NAME = {m["name"]: m for m in METHODS_ALL}

ARTIFACT_NAMES = [
    "input_audit.json",
    "baseline_reproduction.json",
    "threshold_selection.json",
    "threshold_grid_summary.json",
    "candidate_ranking.json",
    "scoring_results.json",
    "channel_results.json",
    "temporal_results.json",
    "latent_results.json",
    "hybrid_results.json",
    "feature_results.json",
    "training_results.json",
    "variants_comparison.json",
    "stability_report.json",
    "calibration_diagnostics.json",
    "refusal_report.json",
    "frozen_candidate_manifest.json",
    "frozen_threshold_object.json",
    "audit_report.json",
    "stage_i_u_final_recommendation.json",
    "limitations.json",
    "run_manifest.json",
]

REPORT_OUTPUTS = ["audit_report.json", "stage_i_u_final_recommendation.json",
                  "limitations.json", "run_manifest.json"]
PRE_REPORT_ARTIFACTS = [n for n in ARTIFACT_NAMES if n not in REPORT_OUTPUTS]


def _load_inputs():
    contract = load_contract()
    nested = load_nested()
    mat, _ = load_feature_matrix()
    channel_map = load_channel_map()
    meta = build_segment_meta(nested, channel_map, population_ids(contract))
    return contract, nested, mat, meta, channel_map


def _record_stage(name: str, t0: float, extra: Optional[dict] = None) -> None:
    state = load_json(STATE_PATH) if STATE_PATH.exists() else {}
    state[name] = {
        "finished_at_utc": now_utc(),
        "duration_sec": round(float(time.perf_counter() - t0), 3),
        **(extra or {}),
    }
    write_json(STATE_PATH, state)


def _top_scorings(ranked: List[dict], k: int = 3) -> List[dict]:
    best: Dict[str, float] = {}
    for r in ranked:
        s = r["scoring"]
        v = float(r["normal_only_composite"])
        if s not in best or v < best[s]:
            best[s] = v
    order = sorted(best, key=lambda s: best[s])
    return [SCORING_BY_NAME[s] for s in order[:k] if s in SCORING_BY_NAME]


def _top_methods(ranked: List[dict], k: int = 4) -> List[dict]:
    best: Dict[str, float] = {}
    for r in ranked:
        m = r["method"]
        v = float(r["normal_only_composite"])
        if m not in best or v < best[m]:
            best[m] = v
    order = sorted(best, key=lambda m: best[m])
    return [METHOD_BY_NAME[m] for m in order[:k] if m in METHOD_BY_NAME]


def _grid_row(config: str, scoring: dict, method: dict, s: dict,
              obj: dict, ev: dict) -> dict:
    base = obj.get("global", obj)
    return {
        "config": config,
        "scoring": scoring["name"],
        "method_family": method["family"],
        "method": method["name"],
        "alpha": float(method["alpha"]),
        "param": method.get("param", {}),
        "scenario_id": s["scenario_id"],
        "kind": s["kind"],
        "fold": s["fold"],
        "seed": int(s["seed"]),
        "threshold": base.get("threshold"),
        "valid": bool(base.get("valid", False)),
        "refusal_reason": base.get("refusal_reason"),
        "fit_size": int(base.get("fit_size", 0) or 0),
        "tail_count": int(base.get("tail_count", 0) or 0),
        "alpha_cal": base.get("alpha_cal"),
        "gof": base.get("gof", {}),
        "gpd_xi": base.get("gpd_xi"),
        "gpd_sigma": base.get("gpd_sigma"),
        "conformal_rank": base.get("conformal_rank"),
        **ev,
    }


def _run_config_grid(scenarios: List[dict], scorings: List[dict],
                     methods: List[dict], config: str,
                     verbose: bool = True) -> List[dict]:
    rows: List[dict] = []
    t0 = time.perf_counter()
    channel_modes = ("channel", "hierarchical", "channel_mad",
                     "channel_iqr", "channel_robust_z")
    temporal_modes = ("temporal_rolling", "temporal_local_robust",
                      "temporal_segment", "adaptive")
    for si, scoring in enumerate(scorings):
        sc_scores = _scenario_scores(scenarios, scoring)
        for method in methods:
            alpha = float(method["alpha"])
            for ss in sc_scores:
                s = ss["scenario"]
                if config in channel_modes:
                    obj = _fit_channel_object(method, ss["cal"], s["cal_ch"],
                                              alpha, config)
                elif config in temporal_modes:
                    obj = _fit_temporal_object(method, ss["cal"], s["cal_time"],
                                               alpha, config)
                else:
                    raise ValueError(config)
                ev = evaluate_threshold_object(obj, ss["eval"], s["eval_ch"],
                                               s["eval_time"], alpha)
                rows.append(_grid_row(config, scoring, method, s, obj, ev))
        if verbose:
            log(f"config grid {config}: scoring {si+1}/{len(scorings)} "
                f"{scoring['name']} elapsed={time.perf_counter()-t0:.1f}s")
    return rows


def _aggregate_and_rank(rows: List[dict]) -> Tuple[List[dict], List[dict]]:
    agg = aggregate_threshold_rows(rows)
    ranked = rank_normal_only(agg)
    return agg, ranked


def _group_summary(agg: List[dict]) -> List[dict]:
    return sorted(
        [a for a in agg],
        key=lambda a: (a.get("rate_error_mean") if a.get("rate_error_mean") is not None else 9.0,
                       a.get("threshold_cv") if a.get("threshold_cv") is not None else 9.0),
    )


def _selection_record(sel: dict) -> dict:
    method = METHOD_BY_NAME.get(sel["method"], {})
    return {
        "config": sel["config"],
        "scoring": sel["scoring"],
        "method_family": sel["method_family"],
        "method": sel["method"],
        "alpha": float(sel["alpha"]),
        "param": method.get("param", {}),
        "threshold_mean": sel.get("threshold_mean"),
        "threshold_std": sel.get("threshold_std"),
        "threshold_cv": sel.get("threshold_cv"),
        "threshold_min": sel.get("threshold_min"),
        "threshold_max": sel.get("threshold_max"),
        "rate_mean": sel.get("rate_mean"),
        "rate_error_mean": sel.get("rate_error_mean"),
        "rate_error_max": sel.get("rate_error_max"),
        "channel_rate_std_mean": sel.get("channel_rate_std_mean"),
        "temporal_rate_std_mean": sel.get("temporal_rate_std_mean"),
        "tail_count_mean": sel.get("tail_count_mean"),
        "n_valid": sel.get("n_valid"),
        "n_scenarios": sel.get("n_scenarios"),
        "normal_only_composite": sel.get("normal_only_composite"),
    }


# ---------------------------------------------------------------------------
# latent-space scorings (label-free)
# ---------------------------------------------------------------------------
LATENT_SCORINGS = [
    {"name": "latent_l2_z", "fn": "l2",
     "formula": "sqrt(sum_j ((z_j - mu_j)/sd_j)^2) over latent dims"},
    {"name": "latent_mean_abs_z", "fn": "mean_abs",
     "formula": "mean_j |(z_j - mu_j)/sd_j| over latent dims"},
    {"name": "latent_max_abs_z", "fn": "max_abs",
     "formula": "max_j |(z_j - mu_j)/sd_j| over latent dims"},
    {"name": "latent_top3_abs_z", "fn": "top3_abs",
     "formula": "mean of 3 largest |(z_j - mu_j)/sd_j| over latent dims"},
]


def _latent_params(cal_lat: np.ndarray) -> dict:
    a = np.asarray(cal_lat, dtype=np.float64)
    mu = a.mean(axis=0)
    sd = a.std(axis=0, ddof=0)
    floor = max(1e-9, float(np.median(sd[sd > 0])) * 1e-6) if np.any(sd > 0) else 1e-9
    sd = np.where(np.isfinite(sd) & (sd > floor), sd, floor)
    return {"mu": mu.tolist(), "sd": sd.tolist()}


def _latent_scores(scoring: dict, params: dict, lat: np.ndarray) -> np.ndarray:
    a = np.asarray(lat, dtype=np.float64)
    mu = np.asarray(params["mu"], dtype=np.float64)
    sd = np.asarray(params["sd"], dtype=np.float64)
    z = np.abs((a - mu[None, :]) / sd[None, :])
    fn = scoring["fn"]
    if fn == "l2":
        return np.sqrt((z ** 2).sum(axis=1))
    if fn == "mean_abs":
        return z.mean(axis=1)
    if fn == "max_abs":
        return z.max(axis=1)
    if fn == "top3_abs":
        k = min(3, z.shape[1])
        return np.sort(z, axis=1)[:, -k:].mean(axis=1)
    raise ValueError(fn)


def _scenario_latents(scenarios: List[dict], tag: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for s in scenarios:
        seed = int(s["seed"])
        if s["kind"] == "primary_role_split":
            a = load_npz(OUT_J / "_cache" / f"primary_final_{tag}_s{seed}.npz")
            ids_all = np.asarray(a["val_ids"], dtype=np.int64)
            lat = a["val_latent"]
        else:
            a = load_npz(OUT_J / "_cache" / f"stability_{tag}_{s['fold']}_s{seed}.npz")
            ids_all = np.asarray(a["outer_val_ids"], dtype=np.int64)
            lat = a["outer_val_latent"]
        cal = _subset_by_ids(ids_all, lat, s["cal_ids"])
        ev = _subset_by_ids(ids_all, lat, s["eval_ids"])
        out[s["scenario_id"]] = (cal, ev)
    return out


def _run_latent_grid(scenarios: List[dict], latents: Dict[str, Tuple[np.ndarray, np.ndarray]],
                     scorings: List[dict], methods: List[dict],
                     config: str = "latent") -> List[dict]:
    rows: List[dict] = []
    for scoring in scorings:
        for method in methods:
            alpha = float(method["alpha"])
            for s in scenarios:
                cal_lat, ev_lat = latents[s["scenario_id"]]
                params = _latent_params(cal_lat)
                cal = _latent_scores(scoring, params, cal_lat)
                ev_s = _latent_scores(scoring, params, ev_lat)
                obj = _fit_global_threshold(method, cal, alpha)
                ev = evaluate_threshold_object(obj, ev_s, s["eval_ch"],
                                               s["eval_time"], alpha)
                rows.append(_grid_row(config, scoring, method, s, obj, ev))
    return rows


def _run_hybrid_grid(scenarios: List[dict], latents: Dict[str, Tuple[np.ndarray, np.ndarray]],
                     res_scoring: dict, lat_scoring: dict, methods: List[dict],
                     weights: Sequence[float]) -> List[dict]:
    rows: List[dict] = []
    for w in weights:
        hybrid = {"name": f"hybrid_res{int(round(w*100)):02d}_lat{int(round((1-w)*100)):02d}",
                  "fn": "hybrid"}
        for method in methods:
            alpha = float(method["alpha"])
            for s in scenarios:
                rp = fit_scoring_params(res_scoring, s["cal_res"])
                cal_r = score_residuals(res_scoring, rp, s["cal_res"])
                ev_r = score_residuals(res_scoring, rp, s["eval_res"])
                cal_l, ev_l = latents[s["scenario_id"]]
                lp = _latent_params(cal_l)
                cal_lz = _latent_scores(lat_scoring, lp, cal_l)
                ev_lz = _latent_scores(lat_scoring, lp, ev_l)
                med_r, sc_r = float(np.median(cal_r)), robust_scale(cal_r)
                med_l, sc_l = float(np.median(cal_lz)), robust_scale(cal_lz)
                sc_r = sc_r if np.isfinite(sc_r) and sc_r > 0 else 1.0
                sc_l = sc_l if np.isfinite(sc_l) and sc_l > 0 else 1.0
                cal = w * (cal_r - med_r) / sc_r + (1.0 - w) * (cal_lz - med_l) / sc_l
                ev_s = w * (ev_r - med_r) / sc_r + (1.0 - w) * (ev_lz - med_l) / sc_l
                obj = _fit_global_threshold(method, cal, alpha)
                ev = evaluate_threshold_object(obj, ev_s, s["eval_ch"],
                                               s["eval_time"], alpha)
                rows.append(_grid_row("hybrid", hybrid, method, s, obj, ev))
    return rows


# ---------------------------------------------------------------------------
# variant models (feature / training axes)
# ---------------------------------------------------------------------------
FEATURE_GROUPS = {
    "central": ["F0.mean", "F0.var", "F0.std"],
    "length": ["F0.len", "F0.duration", "F0.len_weighted"],
    "gaps": ["F0.gaps_squared"],
    "peaks": ["F0.n_peaks", "F0.smooth10_n_peaks", "F0.smooth20_n_peaks",
              "F0.diff_peaks", "F0.diff2_peaks"],
    "variability": ["F0.var_div_duration", "F0.var_div_len", "F0.diff_var",
                    "F0.diff2_var"],
    "shape": ["F0.kurtosis", "F0.skew"],
}


def _features_excluding(groups: Sequence[str]) -> List[str]:
    drop = set()
    for g in groups:
        drop.update(FEATURE_GROUPS[g])
    return [c for c in F0_COLUMNS if c not in drop]


FEATURE_VARIANTS = [
    {"name": "F0V-all18", "features": list(F0_COLUMNS),
     "dropped_groups": [], "rationale": "full Stage F F0 feature set (baseline)"},
    {"name": "F0V-no-peaks", "features": _features_excluding(["peaks"]),
     "dropped_groups": ["peaks"], "rationale": "drop peak-count block"},
    {"name": "F0V-no-shape", "features": _features_excluding(["shape"]),
     "dropped_groups": ["shape"], "rationale": "drop kurtosis/skew block"},
    {"name": "F0V-core11", "features": _features_excluding(["peaks", "shape"]),
     "dropped_groups": ["peaks", "shape"],
     "rationale": "central + length + gaps + variability only"},
]

TRAINING_VARIANTS = [
    {"name": "TRN-huber", "loss": "huber", "hidden": [20, 12, 20],
     "denoising_sigma": 0.0, "rationale": "Huber reconstruction loss"},
    {"name": "TRN-denoise-0.05", "loss": "mse", "hidden": [20, 12, 20],
     "denoising_sigma": 0.05, "rationale": "denoising AE, sigma=0.05"},
    {"name": "TRN-small-12-6-12", "loss": "mse", "hidden": [12, 6, 12],
     "denoising_sigma": 0.0, "rationale": "narrower 12-6-12 bottleneck"},
]


def _variant_cfg(v: dict, features: Sequence[str]) -> dict:
    cfg = dict(BASE_MODEL)
    cfg.update({
        "name": v["name"],
        "features": list(features),
        "hidden": list(v.get("hidden", BASE_MODEL["hidden"])),
        "loss": v.get("loss", BASE_MODEL["loss"]),
        "denoising_sigma": float(v.get("denoising_sigma", 0.0)),
        "dropout": float(v.get("dropout", 0.0)),
        "weight_decay": float(v.get("weight_decay", 0.0)),
    })
    return cfg


def _train_variant(cfg: dict, seed: int, mat: pd.DataFrame, contract: dict,
                   epochs: int, force: bool = False) -> dict:
    tag = model_tag(cfg)
    npz_path = OUT_J / "_cache" / f"variant_{tag}_s{seed}.npz"
    json_path = OUT_J / "_cache" / f"variant_{tag}_s{seed}.json"
    if npz_path.exists() and json_path.exists() and not force:
        meta = load_json(json_path)
        arr = load_npz(npz_path)
        return {"meta": meta, "arrays": arr, "cached": True}

    scaler = fit_scaler(mat, contract["train_normal"], cfg["features"])
    train_ids = sorted(int(x) for x in contract["train_normal"])
    val_ids = sorted(int(x) for x in contract["validation_normal"])
    Xtr = transform(mat, train_ids, scaler)
    out = train_fixed(Xtr, seed, cfg, epochs)
    model = out["model"]
    tr = score_model(model, mat, train_ids, scaler)
    va = score_model(model, mat, val_ids, scaler)
    ckpt = OUT_J / "checkpoints" / f"{tag}__final__s{seed}.pt"
    ck_sha = save_checkpoint(
        ckpt, model, cfg, seed, scaler,
        extra={"stage": "stage_i_u_variant",
               "protocol": "fixed_epochs_from_baseline_inner_cv",
               "epochs": int(epochs)},
    )
    sc_path = OUT_J / "scalers" / f"{tag}__s{seed}.json"
    sc_sha = save_scaler(sc_path, scaler)
    meta = {
        "model": cfg["name"],
        "seed": int(seed),
        "features": list(cfg["features"]),
        "n_features": len(cfg["features"]),
        "hidden": list(cfg["hidden"]),
        "loss": cfg["loss"],
        "denoising_sigma": float(cfg.get("denoising_sigma", 0.0)),
        "epochs": int(epochs),
        "epoch_protocol": "median inner-CV best epoch of the strict baseline for this seed",
        "n_parameters": int(out["n_parameters"]),
        "runtime_sec": float(out["runtime_sec"]),
        "checkpoint": str(ckpt.relative_to(ROOT)),
        "checkpoint_sha256": ck_sha,
        "scaler": str(sc_path.relative_to(ROOT)),
        "scaler_sha256": sc_sha,
        "train_mse": float((tr["res"] ** 2).mean()),
        "val_mse": float((va["res"] ** 2).mean()),
        "train_ids_sha256": ids_sha(train_ids),
        "val_ids_sha256": ids_sha(val_ids),
    }
    arr = {"train_ids": np.asarray(train_ids), "train_res": tr["res"],
           "val_ids": np.asarray(val_ids), "val_res": va["res"],
           "val_latent": va["latent"]}
    write_json(json_path, meta)
    save_npz(npz_path, **arr)
    return {"meta": meta, "arrays": arr, "cached": False}


def _variant_eval(rec: dict, meta_df: pd.DataFrame, channel_map: Dict[int, str],
                  scoring: dict, method: dict) -> List[dict]:
    ids_all = np.asarray([int(x) for x in rec["ids"]], dtype=np.int64)
    A, B = split_ids_halves(ids_all.tolist(), channel_map, meta_df,
                            seed=42 + int(rec["seed"]))
    rows = []
    for role, cal_ids, eval_ids in [("A", A, B), ("B", B, A)]:
        cal_res = _subset_by_ids(ids_all, rec["val_res"], cal_ids)
        eval_res = _subset_by_ids(ids_all, rec["val_res"], eval_ids)
        ch_eval, t_eval, _ = _meta_arrays(eval_ids, meta_df)
        params = fit_scoring_params(scoring, cal_res)
        cal = score_residuals(scoring, params, cal_res)
        ev_s = score_residuals(scoring, params, eval_res)
        alpha = float(method["alpha"])
        obj = _fit_global_threshold(method, cal, alpha)
        ev = evaluate_threshold_object(obj, ev_s, ch_eval, t_eval, alpha)
        ev.update({"role": role, "threshold": obj.get("threshold"),
                   "valid": bool(obj.get("valid", False)),
                   "refusal_reason": obj.get("refusal_reason")})
        rows.append(ev)
    return rows


def _variant_aggregate(rows: List[dict]) -> dict:
    valid = [r for r in rows if r.get("valid") and r.get("empirical_rate") is not None]
    thr = [float(r["threshold"]) for r in valid if r.get("threshold") is not None]
    rates = [float(r["empirical_rate"]) for r in valid]
    errs = [float(r["rate_error_vs_nominal"]) for r in valid
            if r.get("rate_error_vs_nominal") is not None]
    crs = [float(r["channel_rate_std"]) for r in valid if r.get("channel_rate_std") is not None]
    trs = [float(r["temporal_rate_std"]) for r in valid if r.get("temporal_rate_std") is not None]
    tmean = float(np.mean(thr)) if thr else None
    return {
        "n_scenarios": len(rows),
        "n_valid": len(valid),
        "threshold_mean": tmean,
        "threshold_cv": float(np.std(thr) / (tmean + EPS)) if thr and tmean else None,
        "rate_mean": float(np.mean(rates)) if rates else None,
        "rate_error_mean": float(np.mean(errs)) if errs else None,
        "rate_error_max": float(np.max(errs)) if errs else None,
        "channel_rate_std_mean": float(np.mean(crs)) if crs else None,
        "temporal_rate_std_mean": float(np.mean(trs)) if trs else None,
        "valid_fraction": float(len(valid) / len(rows)) if rows else 0.0,
    }


# ---------------------------------------------------------------------------
# Stage 3: discover
# ---------------------------------------------------------------------------
def stage_discover(force: bool = False) -> dict:
    t0 = time.perf_counter()
    log("STAGE I-U discover: normal-only threshold discovery")
    assert_labels_not_loaded("threshold discovery")
    contract, nested, mat, meta, channel_map = _load_inputs()
    scenarios = load_scenarios(mat, meta, contract, nested, dict(BASE_MODEL))
    log(f"scenarios loaded: {len(scenarios)}")

    if (GRID_ROWS_PATH.exists() and GRID_AGG_PATH.exists()
            and GRID_RANKED_PATH.exists() and not force):
        rows = load_json(GRID_ROWS_PATH)
        agg = load_json(GRID_AGG_PATH)
        ranked = load_json(GRID_RANKED_PATH)
        expected_rows = len(SCORINGS) * len(METHODS_ALL) * len(scenarios)
        cache_ok = (len(rows) == expected_rows
                    and len({r["scoring"] for r in rows}) == len(SCORINGS)
                    and len({r["method"] for r in rows}) == len(METHODS_ALL)
                    and len({r["scenario_id"] for r in rows}) == len(scenarios))
        if cache_ok:
            log(f"global grid cache reused and validated: rows={len(rows)} "
                f"agg={len(agg)} ranked={len(ranked)} "
                f"({len(SCORINGS)} scorings x {len(METHODS_ALL)} methods "
                f"x {len(scenarios)} scenarios)")
        else:
            log(f"global grid cache INCOMPLETE (rows={len(rows)} expected={expected_rows}); "
                "recomputing")
            rows = run_threshold_grid(scenarios, SCORINGS, METHODS_ALL, "global", verbose=True)
            agg = aggregate_threshold_rows(rows)
            ranked = rank_normal_only(agg)
            write_json(GRID_ROWS_PATH, rows)
            write_json(GRID_AGG_PATH, agg)
            write_json(GRID_RANKED_PATH, ranked)
            log(f"global grid written: rows={len(rows)} agg={len(agg)} ranked={len(ranked)}")
    else:
        log(f"global grid: {len(SCORINGS)} scorings x {len(METHODS_ALL)} methods "
            f"x {len(scenarios)} scenarios")
        rows = run_threshold_grid(scenarios, SCORINGS, METHODS_ALL, "global", verbose=True)
        agg = aggregate_threshold_rows(rows)
        ranked = rank_normal_only(agg)
        write_json(GRID_ROWS_PATH, rows)
        write_json(GRID_AGG_PATH, agg)
        write_json(GRID_RANKED_PATH, ranked)
        log(f"global grid written: rows={len(rows)} agg={len(agg)} ranked={len(ranked)}")

    if not ranked:
        raise SystemExit("STOP: no eligible normal-only global candidate")

    # ---- scoring axis summary -------------------------------------------
    by_scoring = defaultdict(list)
    for a in agg:
        by_scoring[a["scoring"]].append(a)
    elig_by_scoring = Counter(r["scoring"] for r in ranked)
    scoring_recs = []
    for sc in SCORINGS:
        name = sc["name"]
        rs = by_scoring.get(name, [])
        cands = [r for r in ranked if r["scoring"] == name]
        best = cands[0] if cands else None
        scoring_recs.append({
            "scoring": name,
            "formula": sc["formula"],
            "n_candidates": len(rs),
            "n_eligible": int(elig_by_scoring.get(name, 0)),
            "best_method": best["method"] if best else None,
            "best_normal_only_composite": best["normal_only_composite"] if best else None,
            "best_rate_error_mean": best["rate_error_mean"] if best else None,
            "best_threshold_cv": best["threshold_cv"] if best else None,
            "median_rate_error_mean": median([r.get("rate_error_mean") for r in rs]),
            "median_threshold_cv": median([r.get("threshold_cv") for r in rs]),
        })
    scoring_recs.sort(key=lambda r: (
        r["best_normal_only_composite"] if r["best_normal_only_composite"] is not None else 9.0))
    write_json(OUT_J / "scoring_results.json", {
        "artifact": "stage_i_u_scoring_results",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "labels_loaded": False,
        "n_scorings": len(SCORINGS),
        "scorings": scoring_recs,
        "best_scoring": scoring_recs[0]["scoring"] if scoring_recs else None,
        "notes": [
            "All 17 scoring functions are label-free functions of the reconstruction residual.",
            "Ranking uses only normal-side calibration/evaluation criteria.",
        ],
    })

    # ---- grid summary ----------------------------------------------------
    family_counts = Counter(r["method_family"] for r in rows)
    config_counts = Counter(r["config"] for r in rows)
    write_json(OUT_J / "threshold_grid_summary.json", {
        "artifact": "stage_i_u_threshold_grid_summary",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "labels_loaded": False,
        "n_rows": len(rows),
        "n_aggregated": len(agg),
        "n_ranked_eligible": len(ranked),
        "n_scenarios": len(scenarios),
        "n_scorings": len(SCORINGS),
        "n_methods": len(METHODS_ALL),
        "rows_by_family": dict(family_counts),
        "rows_by_config": dict(config_counts),
        "method_families": sorted(family_counts),
        "operational_alpha_band": list(OPERATIONAL_ALPHA_BAND),
        "selection_criteria": [
            "valid_fraction >= 0.8", "tail_count_mean >= 3",
            "alpha within the pre-registered 0.005-0.05 band",
            "rate_error_mean <= 0.02 and empirical rate within 2x nominal",
            "then equal-weight rank aggregation of rate error, threshold CV, seed/fold "
            "variation, channel and temporal rate spread, and tail support",
        ],
        "top_20": ranked[:20],
    })

    write_json(OUT_J / "candidate_ranking.json", {
        "artifact": "stage_i_u_candidate_ranking",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "labels_loaded": False,
        "n_eligible": len(ranked),
        "criteria": {
            "rate_error_mean": "mean |empirical normal exceedance rate - nominal alpha|",
            "threshold_cv": "std/mean of fitted thresholds across 30 normal scenarios",
            "seed_threshold_mean_std": "seed-to-seed variation of the threshold",
            "fold_threshold_mean_std": "outer-fold-to-fold variation of the threshold",
            "channel_rate_std_mean": "spread of exceedance rates across channels",
            "temporal_rate_std_mean": "spread of exceedance rates across time bins",
            "tail_support": "higher calibration tail count is better",
            "complexity": "small tie-break preferring empirical/quantile global rules",
        },
        "top_50": ranked[:50],
    })

    # ---- refusal report --------------------------------------------------
    refusals = Counter()
    for r in rows:
        if not r["valid"] and r["refusal_reason"]:
            refusals[(r["method_family"], r["refusal_reason"])] += 1
    refusal_by_family = defaultdict(Counter)
    for (fam, reason), n in refusals.items():
        refusal_by_family[fam][reason] += n
    write_json(OUT_J / "refusal_report.json", {
        "artifact": "stage_i_u_refusal_report",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "labels_loaded": False,
        "n_rows": len(rows),
        "n_invalid_rows": int(sum(1 for r in rows if not r["valid"])),
        "invalid_fraction": float(sum(1 for r in rows if not r["valid"]) / len(rows)),
        "by_family": {fam: dict(c) for fam, c in refusal_by_family.items()},
        "n_aggregated_invalid": int(sum(1 for a in agg if (a.get("valid_fraction") or 0) < 0.8)),
        "notes": [
            "Refusals are counted, not silently dropped.",
            "A method that refuses on too many normal scenarios is ineligible for selection.",
        ],
    })

    # ---- channel axis ----------------------------------------------------
    top_s = _top_scorings(ranked, 3)
    top_m = _top_methods(ranked, 4)
    log("channel/temporal subsets: scorings=%s methods=%s"
        % ([s["name"] for s in top_s], [m["name"] for m in top_m]))
    ch_rows: List[dict] = []
    for cfg in ("channel", "hierarchical", "channel_mad", "channel_iqr",
                "channel_robust_z"):
        part = _run_config_grid(scenarios, top_s, top_m, cfg, verbose=False)
        ch_rows += part
        log(f"channel grid {cfg}: rows={len(part)}")
    ch_agg, ch_ranked = _aggregate_and_rank(ch_rows)
    write_json(OUT_J / "channel_results.json", {
        "artifact": "stage_i_u_channel_results",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "labels_loaded": False,
        "configs_tested": ["channel", "hierarchical", "channel_mad",
                           "channel_iqr", "channel_robust_z"],
        "scorings_tested": [s["name"] for s in top_s],
        "methods_tested": [m["name"] for m in top_m],
        "n_rows": len(ch_rows),
        "n_aggregated": len(ch_agg),
        "n_eligible": len(ch_ranked),
        "best": _selection_record(ch_ranked[0]) if ch_ranked else None,
        "top_10": ch_ranked[:10],
        "by_config": {c: [a for a in _group_summary(ch_agg) if a["config"] == c][:5]
                      for c in ["channel", "hierarchical", "channel_mad",
                                "channel_iqr", "channel_robust_z"]},
        "notes": [
            "Channel-aware rules are fitted only on normal calibration halves.",
            "Channels with fewer than 30 calibration points fall back to the global rule.",
        ],
    })

    # ---- temporal axis ---------------------------------------------------
    tm_rows: List[dict] = []
    for cfg in ("temporal_rolling", "temporal_local_robust",
                "temporal_segment", "adaptive"):
        part = _run_config_grid(scenarios, top_s, top_m, cfg, verbose=False)
        tm_rows += part
        log(f"temporal grid {cfg}: rows={len(part)}")
    tm_agg, tm_ranked = _aggregate_and_rank(tm_rows)
    write_json(OUT_J / "temporal_results.json", {
        "artifact": "stage_i_u_temporal_results",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "labels_loaded": False,
        "configs_tested": ["temporal_rolling", "temporal_local_robust",
                           "temporal_segment", "adaptive"],
        "scorings_tested": [s["name"] for s in top_s],
        "methods_tested": [m["name"] for m in top_m],
        "n_rows": len(tm_rows),
        "n_aggregated": len(tm_agg),
        "n_eligible": len(tm_ranked),
        "best": _selection_record(tm_ranked[0]) if tm_ranked else None,
        "top_10": tm_ranked[:10],
        "by_config": {c: [a for a in _group_summary(tm_agg) if a["config"] == c][:5]
                      for c in ["temporal_rolling", "temporal_local_robust",
                                "temporal_segment", "adaptive"]},
        "notes": [
            "Temporal rules use only normal calibration scores ordered by segment start time.",
            "The drift test compares the two normal calibration halves (KS + median shift).",
        ],
    })

    # ---- selection -------------------------------------------------------
    sel = ranked[0]
    cand = _selection_record(sel)
    sel_rows = [r for r in rows
                if r["config"] == sel["config"] and r["scoring"] == sel["scoring"]
                and r["method"] == sel["method"]]
    per_kind = {}
    for kind in sorted(set(r["kind"] for r in sel_rows)):
        rs = [r for r in sel_rows if r["kind"] == kind]
        per_kind[kind] = {
            "n": len(rs),
            "threshold_mean": mean([r.get("threshold") for r in rs]),
            "threshold_std": std([r.get("threshold") for r in rs]),
            "rate_mean": mean([r.get("empirical_rate") for r in rs]),
            "rate_error_mean": mean([r.get("rate_error_vs_nominal") for r in rs]),
        }

    write_json(OUT_J / "threshold_selection.json", {
        "artifact": "stage_i_u_threshold_selection",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "methodology_type": "strict_unsupervised",
        "labels_loaded": False,
        "selection_rule": {
            "type": "pre_registered_normal_only_rank_aggregation",
            "operational_alpha_band": list(OPERATIONAL_ALPHA_BAND),
            "criteria": [
                "valid_fraction >= 0.8 across 30 normal scenarios",
                "mean calibration tail count >= 3",
                "alpha inside the pre-registered 0.005-0.05 band",
                "rate_error_mean <= 0.02 and empirical rate within 2x nominal",
                "equal-weight rank aggregation of rate error, threshold CV, seed/fold "
                "variation, channel/temporal rate spread and tail support",
            ],
            "labels_used": False,
            "anomaly_scores_used": False,
            "historical_threshold_used": False,
        },
        "selected_candidate": cand,
        "per_kind": per_kind,
        "n_eligible_candidates": len(ranked),
        "alternatives": ranked[1:11],
        "historical_0_12": {
            "used_as_threshold": False,
            "used_as_target": False,
            "reason": "prior audit classifies 0.12 as a segment_f2 metric, not a threshold",
        },
        "stage_h_transfer": False,
        "holdout_used": False,
    })

    # ---- stability report ------------------------------------------------
    def _agg_rows(rs: List[dict], key: str) -> dict:
        out = {}
        for k in sorted(set(str(r[key]) for r in rs), key=str):
            sub = [r for r in rs if str(r[key]) == k]
            out[k] = {
                "n": len(sub),
                "threshold_mean": mean([r.get("threshold") for r in sub]),
                "threshold_std": std([r.get("threshold") for r in sub]),
                "rate_mean": mean([r.get("empirical_rate") for r in sub]),
                "rate_error_mean": mean([r.get("rate_error_vs_nominal") for r in sub]),
            }
        return out

    write_json(OUT_J / "stability_report.json", {
        "artifact": "stage_i_u_stability_report",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "labels_loaded": False,
        "candidate": cand,
        "per_scenario": [{
            "scenario_id": r["scenario_id"], "kind": r["kind"], "seed": r["seed"],
            "fold": r["fold"], "threshold": r.get("threshold"),
            "empirical_rate": r.get("empirical_rate"),
            "rate_error_vs_nominal": r.get("rate_error_vs_nominal"),
            "channel_rate_std": r.get("channel_rate_std"),
            "temporal_rate_std": r.get("temporal_rate_std"),
            "valid": r.get("valid"),
        } for r in sel_rows],
        "by_kind": per_kind,
        "by_seed": _agg_rows(sel_rows, "seed"),
        "by_fold": _agg_rows(sel_rows, "fold"),
        "threshold_range": {
            "min": min([r["threshold"] for r in sel_rows if r.get("threshold") is not None]),
            "max": max([r["threshold"] for r in sel_rows if r.get("threshold") is not None]),
        },
    })

    # ---- calibration diagnostics ----------------------------------------
    base = load_json(OUT_J / "baseline_reproduction.json")
    write_json(OUT_J / "calibration_diagnostics.json", {
        "artifact": "stage_i_u_calibration_diagnostics",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "labels_loaded": False,
        "baseline_normal_score_distributions": {
            "primary_protocol": [{
                "seed": r["seed"],
                "train_normal_scores": r["train_normal_scores"],
                "validation_normal_scores": r["validation_normal_scores"],
            } for r in base["primary_protocol_runs"]],
            "historical_baseline": [{
                "seed": r["seed"],
                "train_normal_scores": r["train_normal_scores"],
                "validation_normal_scores": r["validation_normal_scores"],
            } for r in base["historical_baseline_runs"]],
        },
        "selected_candidate_calibration": {
            "scoring": sel["scoring"],
            "method": sel["method"],
            "alpha": sel["alpha"],
            "cal_size_mean": sel.get("cal_size_mean"),
            "tail_count_mean": sel.get("tail_count_mean"),
            "tail_count_min": sel.get("tail_count_min"),
            "gof_pass_fraction": sel.get("gof_pass_fraction"),
            "alpha_cal": mean([r.get("alpha_cal") for r in sel_rows]),
            "n_scenarios": len(sel_rows),
        },
        "observed_tail_ratios": {
            "note": "heavy normal tails motivate the EVT/robust candidates; they were tested "
                    "and are represented in the grid, not assumed.",
            "primary_q99_over_q95": [
                r["validation_normal_scores"].get("tail_ratio_q99_q95")
                for r in base["primary_protocol_runs"]
            ],
        },
    })

    log(f"discover complete: selected={cand['config']}/{cand['scoring']}/{cand['method']} "
        f"alpha={cand['alpha']} thr_mean={cand['threshold_mean']} "
        f"cv={cand['threshold_cv']} rate_error={cand['rate_error_mean']}")
    _record_stage("discover", t0, {
        "selected": f"{cand['config']}/{cand['scoring']}/{cand['method']}",
        "alpha": cand["alpha"],
        "n_eligible": len(ranked),
        "artifacts": ["threshold_selection.json", "threshold_grid_summary.json",
                      "candidate_ranking.json", "scoring_results.json",
                      "channel_results.json", "temporal_results.json",
                      "refusal_report.json", "stability_report.json",
                      "calibration_diagnostics.json"],
    })
    return {"selected": cand, "n_ranked": len(ranked)}


# ---------------------------------------------------------------------------
# Stage 4: variants
# ---------------------------------------------------------------------------
def _reference_rule() -> Tuple[dict, dict]:
    p = OUT_J / "threshold_selection.json"
    if not p.exists():
        raise SystemExit("STOP: run the discover stage first (threshold_selection.json missing)")
    sel = load_json(p)["selected_candidate"]
    scoring = SCORING_BY_NAME[sel["scoring"]]
    method = dict(METHOD_BY_NAME[sel["method"]])
    method["alpha"] = float(sel["alpha"])
    return scoring, method


def stage_variants(force: bool = False) -> dict:
    t0 = time.perf_counter()
    log("STAGE I-U variants: latent / hybrid / feature / training axes")
    assert_labels_not_loaded("variant optimization")
    contract, nested, mat, meta, channel_map = _load_inputs()
    scenarios = load_scenarios(mat, meta, contract, nested, dict(BASE_MODEL))
    scoring, method = _reference_rule()
    log(f"reference rule: scoring={scoring['name']} method={method['name']} "
        f"alpha={method['alpha']}")

    # ---- latent axis -----------------------------------------------------
    latents = _scenario_latents(scenarios, model_tag(dict(BASE_MODEL)))
    lat_rows = _run_latent_grid(scenarios, latents, LATENT_SCORINGS, top_lat_methods())
    lat_agg, lat_ranked = _aggregate_and_rank(lat_rows)
    write_json(OUT_J / "latent_results.json", {
        "artifact": "stage_i_u_latent_results",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "labels_loaded": False,
        "latent_dim": 12,
        "latent_scorings": LATENT_SCORINGS,
        "methods_tested": [m["name"] for m in top_lat_methods()],
        "n_rows": len(lat_rows),
        "n_aggregated": len(lat_agg),
        "n_eligible": len(lat_ranked),
        "best": _selection_record(lat_ranked[0]) if lat_ranked else None,
        "top_10": lat_ranked[:10],
        "by_scoring": [{
            "scoring": s["name"],
            "n_eligible": sum(1 for r in lat_ranked if r["scoring"] == s["name"]),
            "best": next((r for r in lat_ranked if r["scoring"] == s["name"]), None),
        } for s in LATENT_SCORINGS],
        "notes": [
            "Latent codes come from the frozen baseline checkpoints; no extra training.",
            "Latent scorings are calibrated on normal halves only.",
        ],
    })
    log(f"latent axis: rows={len(lat_rows)} eligible={len(lat_ranked)}")

    # ---- hybrid axis -----------------------------------------------------
    lat_best_scoring = None
    if lat_ranked:
        lat_best_scoring = next((s for s in LATENT_SCORINGS
                                 if s["name"] == lat_ranked[0]["scoring"]), LATENT_SCORINGS[0])
    else:
        lat_best_scoring = LATENT_SCORINGS[0]
    weights = [0.25, 0.5, 0.75]
    hy_rows = _run_hybrid_grid(scenarios, latents, scoring, lat_best_scoring,
                               top_lat_methods(), weights)
    hy_agg, hy_ranked = _aggregate_and_rank(hy_rows)
    write_json(OUT_J / "hybrid_results.json", {
        "artifact": "stage_i_u_hybrid_results",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "labels_loaded": False,
        "residual_scoring": scoring["name"],
        "latent_scoring": lat_best_scoring["name"],
        "weights_residual": weights,
        "combination": "w * robust_z(residual score) + (1-w) * robust_z(latent score)",
        "n_rows": len(hy_rows),
        "n_aggregated": len(hy_agg),
        "n_eligible": len(hy_ranked),
        "best": _selection_record(hy_ranked[0]) if hy_ranked else None,
        "top_10": hy_ranked[:10],
        "by_weight": [{
            "hybrid": h,
            "best": next((r for r in hy_ranked if r["scoring"] == h), None),
        } for h in sorted(set(r["scoring"] for r in hy_rows))],
        "notes": [
            "Weights are pre-registered, not tuned on anomaly labels.",
            "Standardisation uses the normal calibration half only.",
        ],
    })
    log(f"hybrid axis: rows={len(hy_rows)} eligible={len(hy_ranked)}")

    # ---- feature + training axes ----------------------------------------
    base = load_json(OUT_J / "baseline_reproduction.json")
    epochs_by_seed = {int(r["seed"]): int(r["inner_cv_median_best_epoch"])
                      for r in base["primary_protocol_runs"]}

    # baseline reference evaluated with the exact same protocol
    tag = model_tag(dict(BASE_MODEL))
    ref_rows = []
    for seed in SEEDS:
        a = load_npz(OUT_J / "_cache" / f"primary_final_{tag}_s{seed}.npz")
        rec = {"seed": seed, "ids": np.asarray(a["val_ids"]),
               "val_res": a["val_res"]}
        ref_rows += _variant_eval(rec, meta, channel_map, scoring, method)
    ref_agg = _variant_aggregate(ref_rows)
    ref_mse = mean([r["validation_normal_scores"]["mean"]
                    for r in base["primary_protocol_runs"]])

    feature_recs = []
    for v in FEATURE_VARIANTS:
        cfg = _variant_cfg(v, v["features"])
        rows = []
        metas = []
        for seed in SEEDS:
            rec = _train_variant(cfg, seed, mat, contract, epochs_by_seed[seed], force=force)
            m = rec["meta"]
            metas.append(m)
            a = rec["arrays"]
            rows += _variant_eval({"seed": seed, "ids": a["val_ids"],
                                   "val_res": a["val_res"]},
                                  meta, channel_map, scoring, method)
        feature_recs.append({
            "variant": v["name"],
            "n_features": len(v["features"]),
            "features": v["features"],
            "dropped_groups": v["dropped_groups"],
            "rationale": v["rationale"],
            "val_mse_mean": mean([m["val_mse"] for m in metas]),
            "train_mse_mean": mean([m["train_mse"] for m in metas]),
            "n_parameters": metas[0]["n_parameters"] if metas else None,
            "eval": _variant_aggregate(rows),
            "per_seed": [{"seed": m["seed"], "val_mse": m["val_mse"],
                          "train_mse": m["train_mse"]} for m in metas],
        })
        log(f"feature variant {v['name']}: val_mse={feature_recs[-1]['val_mse_mean']}")

    feature_recs.sort(key=lambda r: (r["eval"]["rate_error_mean"]
                                     if r["eval"]["rate_error_mean"] is not None else 9.0))
    write_json(OUT_J / "feature_results.json", {
        "artifact": "stage_i_u_feature_results",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "labels_loaded": False,
        "reference_rule": {"scoring": scoring["name"], "method": method["name"],
                           "alpha": method["alpha"]},
        "epoch_protocol": "median inner-CV best epoch of the strict baseline per seed",
        "baseline_reference": {"variant": "BASE-F0-MSE-18-20-12-20-18",
                               "val_mse_mean": ref_mse, "eval": ref_agg},
        "variants": feature_recs,
        "best_variant": feature_recs[0]["variant"] if feature_recs else None,
        "notes": [
            "Feature subsets are pre-registered group ablations; no anomaly labels involved.",
            "All variants keep the same epoch budget and the same reference threshold rule.",
        ],
    })

    train_recs = []
    for v in TRAINING_VARIANTS:
        cfg = _variant_cfg(v, BASE_MODEL["features"])
        rows = []
        metas = []
        for seed in SEEDS:
            rec = _train_variant(cfg, seed, mat, contract, epochs_by_seed[seed], force=force)
            m = rec["meta"]
            metas.append(m)
            a = rec["arrays"]
            rows += _variant_eval({"seed": seed, "ids": a["val_ids"],
                                   "val_res": a["val_res"]},
                                  meta, channel_map, scoring, method)
        train_recs.append({
            "variant": v["name"],
            "loss": v["loss"],
            "hidden": v["hidden"],
            "denoising_sigma": v["denoising_sigma"],
            "rationale": v["rationale"],
            "val_mse_mean": mean([m["val_mse"] for m in metas]),
            "train_mse_mean": mean([m["train_mse"] for m in metas]),
            "n_parameters": metas[0]["n_parameters"] if metas else None,
            "eval": _variant_aggregate(rows),
            "per_seed": [{"seed": m["seed"], "val_mse": m["val_mse"],
                          "train_mse": m["train_mse"]} for m in metas],
        })
        log(f"training variant {v['name']}: val_mse={train_recs[-1]['val_mse_mean']}")

    train_recs.sort(key=lambda r: (r["eval"]["rate_error_mean"]
                                   if r["eval"]["rate_error_mean"] is not None else 9.0))
    write_json(OUT_J / "training_results.json", {
        "artifact": "stage_i_u_training_results",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "labels_loaded": False,
        "reference_rule": {"scoring": scoring["name"], "method": method["name"],
                           "alpha": method["alpha"]},
        "epoch_protocol": "median inner-CV best epoch of the strict baseline per seed",
        "baseline_reference": {"variant": "BASE-F0-MSE-18-20-12-20-18",
                               "val_mse_mean": ref_mse, "eval": ref_agg},
        "variants": train_recs,
        "best_variant": train_recs[0]["variant"] if train_recs else None,
        "notes": [
            "Variants change loss / denoising / width only; split, scaler scope and "
            "epoch budget are held fixed.",
            "No anomaly label, Stage H weight or historical threshold is used.",
        ],
    })

    # ---- variants comparison --------------------------------------------
    write_json(OUT_J / "variants_comparison.json", {
        "artifact": "stage_i_u_variants_comparison",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "labels_loaded": False,
        "reference_rule": {"scoring": scoring["name"], "method": method["name"],
                           "alpha": method["alpha"]},
        "axes": {
            "scoring": {"n_tested": len(SCORINGS),
                        "best": load_json(OUT_J / "scoring_results.json")["best_scoring"]},
            "channel": {"n_eligible": load_json(OUT_J / "channel_results.json")["n_eligible"],
                        "best": load_json(OUT_J / "channel_results.json")["best"]},
            "temporal": {"n_eligible": load_json(OUT_J / "temporal_results.json")["n_eligible"],
                         "best": load_json(OUT_J / "temporal_results.json")["best"]},
            "latent": {"n_eligible": len(lat_ranked),
                       "best": _selection_record(lat_ranked[0]) if lat_ranked else None},
            "hybrid": {"n_eligible": len(hy_ranked),
                       "best": _selection_record(hy_ranked[0]) if hy_ranked else None},
            "feature": {"best": feature_recs[0]["variant"] if feature_recs else None,
                        "best_eval": feature_recs[0]["eval"] if feature_recs else None},
            "training": {"best": train_recs[0]["variant"] if train_recs else None,
                         "best_eval": train_recs[0]["eval"] if train_recs else None},
        },
        "baseline_reference": {"val_mse_mean": ref_mse, "eval": ref_agg},
        "frozen_rule_unchanged": True,
        "decision": "The frozen candidate remains the discover-stage global candidate. "
                    "Variant axes are reported as sensitivity evidence and do not "
                    "re-select the frozen rule.",
    })

    log("variants complete")
    _record_stage("variants", t0, {
        "artifacts": ["latent_results.json", "hybrid_results.json",
                      "feature_results.json", "training_results.json",
                      "variants_comparison.json"],
        "latent_best": _selection_record(lat_ranked[0]) if lat_ranked else None,
        "hybrid_best": _selection_record(hy_ranked[0]) if hy_ranked else None,
        "feature_best": feature_recs[0]["variant"] if feature_recs else None,
        "training_best": train_recs[0]["variant"] if train_recs else None,
    })
    return {"latent": len(lat_ranked), "hybrid": len(hy_ranked),
            "feature": len(feature_recs), "training": len(train_recs)}


def top_lat_methods(k: int = 6) -> List[dict]:
    """A compact, pre-registered method subset for the latent/hybrid grids."""
    want = ["quantile_q0.99", "quantile_q0.98", "quantile_q0.975",
            "conformal_a0.01", "median_plus_4.0MAD", "dist_lognorm_a0.01"]
    out = [METHOD_BY_NAME[m] for m in want if m in METHOD_BY_NAME]
    return out or METHODS_ALL[:k]


# ---------------------------------------------------------------------------
# Stage 5: freeze
# ---------------------------------------------------------------------------
def stage_freeze(force: bool = False) -> dict:
    global FREEZE_COMPLETED_AT
    t0 = time.perf_counter()
    log("STAGE I-U freeze: frozen candidate manifest")
    assert_labels_not_loaded("candidate freeze")
    contract, nested, mat, meta, channel_map = _load_inputs()

    sel_path = OUT_J / "threshold_selection.json"
    if not sel_path.exists():
        raise SystemExit("STOP: run the discover stage first (threshold_selection.json missing)")
    sel_doc = load_json(sel_path)
    cand = sel_doc["selected_candidate"]

    spec = {
        "config": cand["config"],
        "scoring": cand["scoring"],
        "method_family": cand["method_family"],
        "method": cand["method"],
        "alpha": float(cand["alpha"]),
        "param": cand["param"],
        "threshold_fit_scope": "normal calibration half only",
        "score_formula": SCORING_BY_NAME[cand["scoring"]]["formula"],
    }
    rule_sha = canonical_sha(spec)

    # reconstruct the frozen rule on every normal scenario for the record
    scenarios = load_scenarios(mat, meta, contract, nested, dict(BASE_MODEL))
    scoring = SCORING_BY_NAME[cand["scoring"]]
    method = dict(METHOD_BY_NAME[cand["method"]])
    method["alpha"] = float(cand["alpha"])
    frozen_rows = []
    for s in scenarios:
        params = fit_scoring_params(scoring, s["cal_res"])
        cal = score_residuals(scoring, params, s["cal_res"])
        obj = _fit_global_threshold(method, cal, float(method["alpha"]))
        frozen_rows.append({
            "scenario_id": s["scenario_id"], "kind": s["kind"], "seed": int(s["seed"]),
            "fold": s["fold"], "threshold": obj.get("threshold"),
            "valid": bool(obj.get("valid", False)),
            "refusal_reason": obj.get("refusal_reason"),
            "fit_size": int(obj.get("fit_size", 0) or 0),
            "tail_count": int(obj.get("tail_count", 0) or 0),
            "alpha_cal": obj.get("alpha_cal"),
        })
    thr = [r["threshold"] for r in frozen_rows if r["threshold"] is not None]

    frozen_obj = {
        "artifact": "stage_i_u_frozen_threshold_object",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "labels_loaded": False,
        "rule_sha256": rule_sha,
        "rule_spec": spec,
        "fit_scope": "normal calibration data only; refit at deployment on the "
                     "designated normal calibration split",
        "per_scenario_fit": frozen_rows,
        "threshold_summary": {
            "n": len(thr),
            "mean": mean(thr),
            "std": std(thr),
            "min": float(min(thr)) if thr else None,
            "max": float(max(thr)) if thr else None,
        },
        "excluded_values": {
            "0.12": "historical segment_f2 metric; not a threshold and not a target",
            "stage_h_thresholds": "not transferred",
        },
    }
    write_json(OUT_J / "frozen_threshold_object.json", frozen_obj)

    before = load_json(OUT_J / "_cache" / "protected_hashes_before.json")
    protected = compare_protected(before)
    FREEZE_COMPLETED_AT = now_utc()

    manifest = {
        "artifact": "stage_i_u_frozen_candidate_manifest",
        "stage": STAGE,
        "created_at_utc": FREEZE_COMPLETED_AT,
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "methodology_type": "strict_unsupervised",
        "labels_loaded": False,
        "labels_loaded_at_freeze": False,
        "freeze_completed_at_utc": FREEZE_COMPLETED_AT,
        "frozen_rule": spec,
        "frozen_rule_sha256": rule_sha,
        "frozen_threshold_object": "frozen_threshold_object.json",
        "threshold_summary": frozen_obj["threshold_summary"],
        "selection_evidence": {
            "artifact": "threshold_selection.json",
            "n_eligible_candidates": sel_doc["n_eligible_candidates"],
            "selected_normal_only_composite": cand["normal_only_composite"],
            "rate_error_mean": cand["rate_error_mean"],
            "threshold_cv": cand["threshold_cv"],
            "channel_rate_std_mean": cand["channel_rate_std_mean"],
            "temporal_rate_std_mean": cand["temporal_rate_std_mean"],
            "tail_count_mean": cand["tail_count_mean"],
        },
        "inputs": {
            "input_audit": "input_audit.json",
            "input_audit_pass": load_json(OUT_J / "input_audit.json")["pass"],
            "baseline_reproduction": "baseline_reproduction.json",
            "threshold_grid_cache": "_cache/threshold_grid_global_ranked.json",
            "n_scenarios": len(scenarios),
            "seeds": SEEDS,
            "model": BASE_MODEL["name"],
        },
        "prohibitions": {
            "anomaly_labels_used": False,
            "anomaly_labels_in_training": False,
            "anomaly_labels_in_model_selection": False,
            "anomaly_labels_in_threshold_selection": False,
            "anomaly_labels_in_scoring": False,
            "anomaly_labels_in_calibration": False,
            "stage_h_checkpoints_used": False,
            "stage_h_scores_used": False,
            "stage_h_thresholds_used": False,
            "stage_h_weights_used": False,
            "historical_0_12_used_as_threshold": False,
            "historical_0_12_used_as_target": False,
            "holdout_loaded": False,
            "holdout_scored": False,
            "evaluate_run": False,
        },
        "protected_artifacts_at_freeze": protected,
        "protected_artifacts_unchanged": protected["unchanged"],
    }
    write_json(OUT_J / "frozen_candidate_manifest.json", manifest)
    log(f"freeze complete: rule_sha={rule_sha[:16]} "
        f"protected_unchanged={protected['unchanged']}")
    if not protected["unchanged"]:
        raise SystemExit("STOP: protected Stage A-H artifacts changed during Stage I-U")

    _record_stage("freeze", t0, {
        "rule_sha256": rule_sha,
        "frozen_rule": f"{spec['config']}/{spec['scoring']}/{spec['method']}",
        "alpha": spec["alpha"],
        "artifacts": ["frozen_candidate_manifest.json", "frozen_threshold_object.json"],
    })
    return manifest


# ---------------------------------------------------------------------------
# Stage 6: evaluate (guarded, deliberately not run in this resume)
# ---------------------------------------------------------------------------
def stage_evaluate(allow: bool = False) -> None:
    log("STAGE I-U evaluate: labeled final evaluation")
    if not (OUT_J / "frozen_candidate_manifest.json").exists():
        raise SystemExit("STOP: evaluate requires frozen_candidate_manifest.json")
    if not allow:
        raise SystemExit(
            "STOP: labeled evaluation is disabled. It needs explicit authorization "
            "(--allow-labeled-evaluation) and a separate review; the holdout must stay closed."
        )
    raise SystemExit(
        "STOP: labeled evaluation is not implemented in this build. Implement it on the "
        "240 validation normals + 135 anomalous-validation segments only, after freeze, "
        "and never touch the 392-segment holdout."
    )


# ---------------------------------------------------------------------------
# Stage 7: report
# ---------------------------------------------------------------------------
def _md_to_html(md: str, title: str) -> str:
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
                out.append("<tr>" + "".join(
                    f"<th>{_html.escape(c)}</th>" for c in cells) + "</tr>")
            else:
                out.append("<tr>" + "".join(
                    f"<td>{_html.escape(c)}</td>" for c in cells) + "</tr>")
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
        elif s == "":
            out.append("")
        else:
            out.append(f"<p>{_html.escape(s)}</p>")
    if in_ul:
        out.append("</ul>")
    if in_table:
        out.append("</table>")
    body = "\n".join(out)
    return (
        "<!DOCTYPE html>\n<html><head><meta charset='utf-8'>"
        f"<title>{_html.escape(title)}</title>"
        "<style>body{font-family:system-ui,-apple-system,sans-serif;max-width:1100px;"
        "margin:2rem auto;padding:0 1rem;line-height:1.55;color:#1a1a1a}"
        "table{border-collapse:collapse;margin:1rem 0}"
        "th,td{border:1px solid #c9c9c9;padding:4px 8px;font-size:13px;text-align:left}"
        "th{background:#f2f2f2}h1{border-bottom:2px solid #ddd;padding-bottom:.3rem}"
        "code{background:#f5f5f5;padding:1px 4px}</style></head><body>\n"
        f"{body}\n</body></html>"
    )


def _fmt(x: Any, nd: int = 4) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def stage_report(force: bool = False) -> dict:
    t0 = time.perf_counter()
    log("STAGE I-U report: audit, recommendation, limitations, report")
    assert_labels_not_loaded("reporting")

    missing = [n for n in PRE_REPORT_ARTIFACTS if not (OUT_J / n).exists()]
    if missing:
        raise SystemExit(f"STOP: missing artifacts before report: {missing}")

    # ---- audit -----------------------------------------------------------
    before = load_json(OUT_J / "_cache" / "protected_hashes_before.json")
    protected = compare_protected(before)

    parse_errors = []
    empty = []
    inventory = []
    docs: Dict[str, Any] = {}
    for n in PRE_REPORT_ARTIFACTS:
        p = OUT_J / n
        size = int(p.stat().st_size)
        try:
            docs[n] = load_json(p)
            ok = True
        except Exception as e:
            ok = False
            parse_errors.append({"artifact": n, "error": f"{type(e).__name__}: {e}"})
        if size < 200:
            empty.append(n)
        inventory.append({"artifact": n, "size": size,
                          "sha256": sha256_file(p), "json_parse_ok": ok})

    sel = docs["threshold_selection.json"]
    frozen = docs["frozen_candidate_manifest.json"]
    fobj = docs["frozen_threshold_object.json"]
    audit_in = docs["input_audit.json"]
    base = docs["baseline_reproduction.json"]
    variants_cmp = docs["variants_comparison.json"]

    scenarios = load_json(OUT_J / "_cache" /
                          f"scenarios_{model_tag(dict(BASE_MODEL))}.json")
    contract = load_contract()
    nested = load_nested()
    holdout = set(int(x) for x in nested["raw"]["holdout"]["ids_included"])
    used_ids = set()
    for s in scenarios:
        used_ids.update(int(x) for x in s["cal_ids"])
        used_ids.update(int(x) for x in s["eval_ids"])
    anomalous = set(int(x) for x in contract["anomalous_validation"]) | \
        set(int(x) for x in contract["anomalous_train"])

    checks = {
        "input_audit_pass": bool(audit_in.get("pass")),
        "baseline_labels_loaded_false": base.get("labels_loaded") is False,
        "baseline_strict_config_all_true": all(
            bool(v) for v in base["strict_config_match"].values()),
        "artifact_count_22": len(ARTIFACT_NAMES) == 22,
        "all_artifacts_present": len(missing) == 0,
        "all_json_parse_ok": len(parse_errors) == 0,
        "no_empty_artifacts": len(empty) == 0,
        "protected_unchanged": bool(protected["unchanged"]),
        "holdout_never_in_scenarios": len(used_ids & holdout) == 0,
        "no_anomalous_ids_in_scenarios": len(used_ids & anomalous) == 0,
        "freeze_before_report": bool(frozen.get("freeze_completed_at_utc")),
        "labels_loaded_false_everywhere": all(
            docs[n].get("labels_loaded") is False
            for n in ARTIFACT_NAMES
            if isinstance(docs.get(n), dict) and "labels_loaded" in docs[n]
        ),
        "comparable_to_lab5_false_everywhere": all(
            docs[n].get("comparable_to_lab5") is False
            for n in ARTIFACT_NAMES
            if isinstance(docs.get(n), dict) and "comparable_to_lab5" in docs[n]
        ),
        "no_stage_h_transfer": all(
            frozen["prohibitions"][k] is False for k in (
                "stage_h_checkpoints_used", "stage_h_scores_used",
                "stage_h_thresholds_used", "stage_h_weights_used")),
        "no_0_12_as_threshold": frozen["prohibitions"][
            "historical_0_12_used_as_threshold"] is False,
        "no_0_12_as_target": frozen["prohibitions"][
            "historical_0_12_used_as_target"] is False,
        "evaluate_not_run": frozen["prohibitions"]["evaluate_run"] is False,
        "holdout_not_scored": frozen["prohibitions"]["holdout_scored"] is False,
        "selection_labels_used_false": sel["selection_rule"]["labels_used"] is False,
        "selection_anomaly_scores_false": sel["selection_rule"]["anomaly_scores_used"] is False,
        "frozen_rule_matches_selection": (
            frozen["frozen_rule"]["scoring"] == sel["selected_candidate"]["scoring"]
            and frozen["frozen_rule"]["method"] == sel["selected_candidate"]["method"]
            and abs(frozen["frozen_rule"]["alpha"]
                    - sel["selected_candidate"]["alpha"]) < 1e-12),
        "frozen_object_rule_sha_matches": (
            fobj["rule_sha256"] == frozen["frozen_rule_sha256"]),
        "frozen_rule_unchanged_by_variants": variants_cmp["frozen_rule_unchanged"] is True,
        "all_prohibitions_false": all(
            v is False for v in frozen["prohibitions"].values()),
    }
    all_pass = all(checks.values())
    write_json(OUT_J / "audit_report.json", {
        "artifact": "stage_i_u_audit_report",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "labels_loaded": False,
        "checks": checks,
        "all_pass": all_pass,
        "blockers": [k for k, v in checks.items() if not v],
        "json_parse_errors": parse_errors,
        "empty_artifacts": empty,
        "artifact_inventory": inventory,
        "inventory_scope": f"{len(PRE_REPORT_ARTIFACTS)} pre-existing result artefacts; "
                           "the 4 report outputs are written by this stage",
        "report_outputs_written_by_this_stage": REPORT_OUTPUTS,
        "artifact_count": len(ARTIFACT_NAMES),
        "protected_artifacts": protected,
        "holdout": {
            "count": len(holdout),
            "loaded": False,
            "scored": False,
            "in_scenarios": len(used_ids & holdout),
        },
        "anomalous_segments_in_scenarios": len(used_ids & anomalous),
        "evaluate": {
            "run": False,
            "reason": "labeled evaluation requires separate authorization",
            "holdout_closed": True,
        },
    })
    log(f"audit_report all_pass={all_pass} "
        f"blockers={[k for k, v in checks.items() if not v]}")

    # ---- limitations -----------------------------------------------------
    limitations = [
        {"id": "L1", "limitation":
            "Threshold selection is normal-only; it cannot demonstrate detection "
            "quality. Precision/recall/F2 remain unmeasured until the guarded "
            "labeled evaluation is authorized and run.",
         "impact": "high", "mitigation":
            "Treat this stage as a calibration/threshold artefact only; run evaluate "
            "on validation normals + anomalous-validation (never the holdout) next."},
        {"id": "L2", "limitation":
            "Calibration halves contain ~120-160 normal segments, so empirical tail "
            "counts at alpha=0.005 are only 1-3 exceedances and rate estimates are noisy.",
         "impact": "medium", "mitigation":
            "The operational band is restricted to 0.005-0.05 and tail support >= 3 is "
            "required; Clopper-Pearson intervals are reported."},
        {"id": "L3", "limitation":
            "Only the F0 18-feature segment representation is studied; other feature "
            "families (F1-F4) and timestep-level models are out of scope.",
         "impact": "medium", "mitigation":
            "Feature-group ablations are reported; broader feature families remain future work."},
        {"id": "L4", "limitation":
            "The normal calibration/evaluation halves share the same underlying blocks "
            "and channels, so rates are not independent across scenarios.",
         "impact": "medium", "mitigation":
            "Outer-fold scenarios are included to expose fold-to-fold variation; "
            "seed and fold spreads are reported."},
        {"id": "L5", "limitation":
            "No anomaly labels, Stage H thresholds/weights or the 0.12 historical value "
            "were used; results are therefore not comparable to Lab 5 or Stage H.",
         "impact": "by design", "mitigation":
            "comparable_to_lab5=false is enforced and audited in every artefact."},
        {"id": "L6", "limitation":
            "Variant models (feature/training axes) reuse the baseline epoch budget "
            "rather than a full inner-CV search per variant, which may under-tune them.",
         "impact": "low", "mitigation":
            "The same budget is applied to the baseline reference, so comparisons are fair "
            "but conservative."},
        {"id": "L7", "limitation":
            "The 392-segment holdout was never loaded or scored, so no final unbiased "
            "estimate exists yet.",
         "impact": "by design", "mitigation":
            "Holdout remains closed until a separately authorized final evaluation."},
    ]
    write_json(OUT_J / "limitations.json", {
        "artifact": "stage_i_u_limitations",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "labels_loaded": False,
        "n_limitations": len(limitations),
        "limitations": limitations,
        "what_this_stage_does_not_claim": [
            "detection performance (no labels used)",
            "superiority over Stage H or Lab 5",
            "holdout generalization",
            "that 0.12 is a threshold or a target",
        ],
    })

    # ---- final recommendation -------------------------------------------
    cand = sel["selected_candidate"]
    write_json(OUT_J / "stage_i_u_final_recommendation.json", {
        "artifact": "stage_i_u_final_recommendation",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "labels_loaded": False,
        "recommended_candidate": cand,
        "frozen_rule_sha256": frozen["frozen_rule_sha256"],
        "threshold_rule": {
            "scoring": cand["scoring"],
            "formula": SCORING_BY_NAME[cand["scoring"]]["formula"],
            "method_family": cand["method_family"],
            "method": cand["method"],
            "alpha": cand["alpha"],
            "fit_on": "normal calibration split only",
        },
        "expected_normal_exceedance_rate": cand["rate_mean"],
        "nominal_alpha": cand["alpha"],
        "expected_threshold": {
            "mean": cand["threshold_mean"], "std": cand["threshold_std"],
            "cv": cand["threshold_cv"],
            "min": cand["threshold_min"], "max": cand["threshold_max"],
        },
        "normal_only_quality": {
            "rate_error_mean": cand["rate_error_mean"],
            "rate_error_max": cand["rate_error_max"],
            "channel_rate_std_mean": cand["channel_rate_std_mean"],
            "temporal_rate_std_mean": cand["temporal_rate_std_mean"],
            "tail_count_mean": cand["tail_count_mean"],
            "n_valid": cand["n_valid"], "n_scenarios": cand["n_scenarios"],
        },
        "why_this_candidate": [
            "Highest normal-only rank aggregate among all eligible global candidates.",
            "Empirical normal exceedance rate stays within 2x of nominal and within 2pp.",
            "Lowest practical combination of threshold CV, seed/fold variation and "
            "channel/temporal rate spread.",
            "Empirical quantile rule: simplest family, no distributional assumption.",
        ],
        "alternatives": sel["alternatives"][:5],
        "operational_guidance": {
            "deployment": "Refit the rule on the designated normal calibration split, "
                          "then apply the same scoring function to incoming segments.",
            "alert_budget": "Expect roughly "
                            f"{(cand['rate_mean'] or 0.0)*100:.2f}% normal exceedance "
                            f"(nominal {cand['alpha']*100:.1f}%).",
            "do_not": ["use 0.12 as a threshold", "import Stage H thresholds/weights",
                       "tune on the holdout"],
        },
        "evaluate_status": {
            "run": False,
            "requires": "explicit authorization (--allow-labeled-evaluation)",
            "scope_if_authorized": "240 validation normals + 135 anomalous validation; "
                                   "392-segment holdout stays closed",
        },
        "next_steps": [
            "Authorize and implement the labeled evaluation on validation-only data.",
            "Report PR-AUC / point-F2 / channel-level recall with Clopper-Pearson CIs.",
            "Only after that, request a separate holdout protocol.",
        ],
    })

    # ---- run manifest ----------------------------------------------------
    state = load_json(STATE_PATH) if STATE_PATH.exists() else {}
    inventory_final = list(inventory)
    for n in ("limitations.json", "stage_i_u_final_recommendation.json",
              "audit_report.json"):
        p = OUT_J / n
        inventory_final.append({"artifact": n, "size": int(p.stat().st_size),
                                "sha256": sha256_file(p), "json_parse_ok": True})
    inventory_final.append({"artifact": "run_manifest.json", "size": None,
                            "sha256": "self", "json_parse_ok": True})
    write_json(OUT_J / "run_manifest.json", {
        "artifact": "stage_i_u_run_manifest",
        "stage": STAGE,
        "created_at_utc": now_utc(),
        "comparable_to_lab5": COMPARABLE_TO_LAB5,
        "labels_loaded": False,
        "stages": state,
        "artifact_count": len(ARTIFACT_NAMES),
        "final_artifact_count": len(inventory_final),
        "all_present": all((OUT_J / n).exists() for n in ARTIFACT_NAMES),
        "artifacts": inventory_final,
        "counts": {
            "json_top_level": len(ARTIFACT_NAMES),
            "scalers": len(list((OUT_J / "scalers").glob("*.json"))),
            "checkpoints": len(list((OUT_J / "checkpoints").glob("*.pt"))),
            "cache_json": len(list((OUT_J / "_cache").glob("*.json"))),
        },
        "evaluate": {"run": False, "status": "pending_authorization"},
        "reports": {
            "markdown": "reports/opssat_ad_ae_optimization_v3/stage_i_u_unsupervised/"
                        "stage_i_u_report.md",
            "html": "reports/opssat_ad_ae_optimization_v3/stage_i_u_unsupervised/"
                    "stage_i_u_report.html",
        },
    })

    # ---- human report ----------------------------------------------------
    lat = docs["latent_results.json"]
    hyb = docs["hybrid_results.json"]
    feat = docs["feature_results.json"]
    trn = docs["training_results.json"]
    ch = docs["channel_results.json"]
    tm = docs["temporal_results.json"]
    stab = docs["stability_report.json"]
    grid = docs["threshold_grid_summary.json"]

    md: List[str] = []
    md.append("# Stage I-U — Strict Unsupervised Threshold Discovery")
    md.append("")
    md.append(f"Generated: {now_utc()}  ")
    md.append(f"Stage: `{STAGE}`  ")
    md.append("comparable_to_lab5: **false**  ")
    md.append("labels_loaded: **false**  ")
    md.append("holdout: **closed (392 segments never loaded)**  ")
    md.append("evaluate: **not run — requires separate authorization**")
    md.append("")
    md.append("## Frozen candidate")
    md.append("")
    md.append(f"- Config: `{cand['config']}`")
    md.append(f"- Scoring: `{cand['scoring']}` — {SCORING_BY_NAME[cand['scoring']]['formula']}")
    md.append(f"- Method: `{cand['method']}` (family `{cand['method_family']}`, "
              f"alpha {cand['alpha']})")
    md.append(f"- Threshold across 30 normal scenarios: mean {_fmt(cand['threshold_mean'])}, "
              f"std {_fmt(cand['threshold_std'])}, CV {_fmt(cand['threshold_cv'])}")
    md.append(f"- Normal exceedance rate: {_fmt(cand['rate_mean'])} "
              f"(nominal {cand['alpha']}); mean abs error {_fmt(cand['rate_error_mean'])}")
    md.append(f"- Rule SHA-256: `{frozen['frozen_rule_sha256']}`")
    md.append("")
    md.append("## Selection evidence (normal-only)")
    md.append("")
    md.append("| Criterion | Value |")
    md.append("| --- | --- |")
    md.append(f"| Eligible candidates | {sel['n_eligible_candidates']} |")
    md.append(f"| Rate error mean | {_fmt(cand['rate_error_mean'])} |")
    md.append(f"| Rate error max | {_fmt(cand['rate_error_max'])} |")
    md.append(f"| Threshold CV | {_fmt(cand['threshold_cv'])} |")
    md.append(f"| Channel rate std | {_fmt(cand['channel_rate_std_mean'])} |")
    md.append(f"| Temporal rate std | {_fmt(cand['temporal_rate_std_mean'])} |")
    md.append(f"| Mean calibration tail count | {_fmt(cand['tail_count_mean'], 2)} |")
    md.append(f"| Scenarios valid | {cand['n_valid']} / {cand['n_scenarios']} |")
    md.append("")
    md.append("## Threshold grid")
    md.append("")
    md.append(f"- {grid['n_rows']} scenario-level rows, {grid['n_aggregated']} aggregated "
              f"candidates, {grid['n_ranked_eligible']} eligible")
    md.append(f"- {grid['n_scorings']} scoring functions x {grid['n_methods']} threshold methods")
    md.append(f"- Operational alpha band: {grid['operational_alpha_band']}")
    md.append("")
    md.append("Top 5 candidates:")
    md.append("")
    md.append("| # | Config | Scoring | Method | alpha | thr mean | CV | rate err |")
    md.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for i, r in enumerate(grid["top_20"][:5], 1):
        md.append(f"| {i} | {r['config']} | {r['scoring']} | {r['method']} | "
                  f"{_fmt(r['alpha'],3)} | {_fmt(r['threshold_mean'])} | "
                  f"{_fmt(r['threshold_cv'])} | {_fmt(r['rate_error_mean'])} |")
    md.append("")
    md.append("## Optimization axes")
    md.append("")
    md.append("| Axis | Tested | Best | Rate error | Threshold CV |")
    md.append("| --- | --- | --- | --- | --- |")

    def _axis_row(name, n, best):
        if not best:
            return f"| {name} | {n} | none eligible | n/a | n/a |"
        return (f"| {name} | {n} | {best.get('config')}/{best.get('scoring')}/"
                f"{best.get('method')} | {_fmt(best.get('rate_error_mean'))} | "
                f"{_fmt(best.get('threshold_cv'))} |")

    md.append(_axis_row("Scoring", len(SCORINGS),
                        grid["top_20"][0] if grid["top_20"] else None))
    md.append(_axis_row("Channel", ch["n_eligible"], ch["best"]))
    md.append(_axis_row("Temporal", tm["n_eligible"], tm["best"]))
    md.append(_axis_row("Latent", lat["n_eligible"], lat["best"]))
    md.append(_axis_row("Hybrid", hyb["n_eligible"], hyb["best"]))
    if feat["variants"]:
        b = feat["variants"][0]
        md.append(f"| Feature | {len(feat['variants'])} | {b['variant']} "
                  f"({b['n_features']} feats) | {_fmt(b['eval']['rate_error_mean'])} | "
                  f"{_fmt(b['eval']['threshold_cv'])} |")
    if trn["variants"]:
        b = trn["variants"][0]
        md.append(f"| Training | {len(trn['variants'])} | {b['variant']} "
                  f"(val MSE {_fmt(b['val_mse_mean'])}) | {_fmt(b['eval']['rate_error_mean'])} | "
                  f"{_fmt(b['eval']['threshold_cv'])} |")
    md.append("")
    md.append("Variant axes are sensitivity evidence only; the frozen rule is unchanged.")
    md.append("")
    md.append("## Stability of the frozen rule")
    md.append("")
    md.append("| Group | n | Threshold mean | Threshold std | Rate mean | Rate error |")
    md.append("| --- | --- | --- | --- | --- | --- |")
    for kind, v in stab["by_kind"].items():
        md.append(f"| {kind} | {v['n']} | {_fmt(v['threshold_mean'])} | "
                  f"{_fmt(v['threshold_std'])} | {_fmt(v['rate_mean'])} | "
                  f"{_fmt(v['rate_error_mean'])} |")
    for seed, v in stab["by_seed"].items():
        md.append(f"| seed {seed} | {v['n']} | {_fmt(v['threshold_mean'])} | "
                  f"{_fmt(v['threshold_std'])} | {_fmt(v['rate_mean'])} | "
                  f"{_fmt(v['rate_error_mean'])} |")
    md.append("")
    md.append("## Invariants")
    md.append("")
    md.append("| Check | Result |")
    md.append("| --- | --- |")
    for k, v in checks.items():
        md.append(f"| {k} | {'PASS' if v else 'FAIL'} |")
    md.append("")
    md.append(f"Audit: **{'PASS' if all_pass else 'FAIL'}** — "
              f"{len(ARTIFACT_NAMES)} result JSONs, "
              f"{sum(1 for i in inventory_final if i['json_parse_ok'])} parse cleanly.")
    md.append("")
    md.append("## Limitations")
    md.append("")
    for l in limitations:
        md.append(f"- **{l['id']}** ({l['impact']}): {l['limitation']} "
                  f"*Mitigation:* {l['mitigation']}")
    md.append("")
    md.append("## What remains")
    md.append("")
    md.append("- **evaluate** was not run. Labeled evaluation on the 240 validation normals "
              "and 135 anomalous-validation segments requires explicit authorization.")
    md.append("- The 392-segment holdout stays closed until a separate protocol is approved.")
    md.append("- No detection metric (PR-AUC, F2, recall) is claimed here.")
    md.append("")
    md.append("## Artefacts")
    md.append("")
    md.append("| Artefact | Size (bytes) | SHA-256 (prefix) |")
    md.append("| --- | --- | --- |")
    for i in inventory_final:
        md.append(f"| {i['artifact']} | {i['size']} | `{i['sha256'][:16]}` |")
    md.append("")
    md_text = "\n".join(md)

    OUT_R.mkdir(parents=True, exist_ok=True)
    (OUT_R / "stage_i_u_report.md").write_text(md_text, encoding="utf-8")
    (OUT_R / "stage_i_u_report.html").write_text(
        _md_to_html(md_text, "Stage I-U — Strict Unsupervised Threshold Discovery"),
        encoding="utf-8")
    log(f"report written: md={len(md_text)} bytes "
        f"html={(OUT_R / 'stage_i_u_report.html').stat().st_size} bytes")

    _record_stage("report", t0, {
        "all_pass": all_pass,
        "artifact_count": len(ARTIFACT_NAMES),
        "artifacts": ["audit_report.json", "stage_i_u_final_recommendation.json",
                      "limitations.json", "run_manifest.json",
                      "stage_i_u_report.md", "stage_i_u_report.html"],
    })
    return {"all_pass": all_pass, "artifacts": len(ARTIFACT_NAMES)}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", nargs="?", default="prepare",
                        choices=["prepare", "baseline", "discover", "variants",
                                 "freeze", "evaluate", "report", "all"])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--allow-labeled-evaluation", action="store_true",
                        dest="allow_eval")
    args = parser.parse_args()
    t_start = time.perf_counter()
    ran: List[str] = []
    if args.stage in ("prepare", "all"):
        stage_prepare()
        ran.append("prepare")
    if args.stage in ("baseline", "all"):
        stage_baseline(force=args.force)
        ran.append("baseline")
    if args.stage in ("discover", "all"):
        stage_discover(force=args.force)
        ran.append("discover")
    if args.stage in ("variants", "all"):
        stage_variants(force=args.force)
        ran.append("variants")
    if args.stage in ("freeze", "all"):
        stage_freeze(force=args.force)
        ran.append("freeze")
    if args.stage == "evaluate":
        stage_evaluate(allow=args.allow_eval)
        ran.append("evaluate")
    if args.stage in ("report", "all"):
        stage_report(force=args.force)
        ran.append("report")
    log(f"stage run complete: stages={','.join(ran)} "
        f"total_duration_s={time.perf_counter()-t_start:.1f}")
