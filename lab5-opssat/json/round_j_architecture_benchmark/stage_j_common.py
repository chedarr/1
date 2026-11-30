#!/usr/bin/env python
"""
Stage J v1.1 -- Architecture Benchmark (OPSSAT-AD, lab 5).

Shared library: frozen inputs, split reconstruction, CFG00 preprocessing,
AE/VAE model factories, training loop, scoring, thresholds, metrics,
protected-artifact inventory.

Strict-unsupervised contract enforced by construction:
  * `load_labels()` is the ONLY function that reads the `anomaly` column of
    dataset.csv, and it refuses to run unless the Stage J freeze manifest
    exists on disk and records `labels_loaded = false`.
  * Every other loader uses `usecols` that exclude `anomaly`.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
JSON_V3 = ROOT / "json" / "opssat_ad_ae_optimization_v3"
STAGE_F = JSON_V3 / "stage_f_feature_screening"
STAGE_G = JSON_V3 / "stage_g_outer_evaluation"
STAGE_IU = JSON_V3 / "stage_i_u_unsupervised"
IU_EVAL = ROOT / "json" / "round_i_u_eval"
NESTED = JSON_V3 / "nested_split_manifest.json"
FEATURE_CACHE = STAGE_F / "_cache" / "feature_matrix_raw.npz"
CONTRACT = ROOT / "json" / "opssat_ad_ae_improvement" / "contracts" / "stage_b" / "stage_b_contract.json"
SPLIT_MANIFEST = ROOT / "json" / "opssat_ad_ae_improvement" / "split" / "split_manifest.json"
DATASET_CSV = ROOT / "data" / "raw" / "dataset.csv"
SEGMENTS_CSV = ROOT / "data" / "raw" / "segments.csv"

OUT_J = HERE
OUT_R = ROOT / "reports" / "round_j_architecture_benchmark"
CACHE = OUT_J / "_cache"
LOGS = OUT_J / "logs"
CKPT = OUT_J / "checkpoints"
SCALERS = OUT_J / "scalers"

STAGE = "Stage-J-Architecture-Benchmark-v1.1"
COMPARABLE_TO_LAB5 = False
RESULT_STATUS = "development_diagnostic"

F0_ORDER = [
    "mean", "var", "std", "len", "duration", "len_weighted", "gaps_squared",
    "n_peaks", "smooth10_n_peaks", "smooth20_n_peaks", "var_div_duration",
    "var_div_len", "diff_peaks", "diff2_peaks", "diff_var", "diff2_var",
    "kurtosis", "skew",
]
F0_COLUMNS = [f"F0.{x}" for x in F0_ORDER]
CFG00_SHA = "2930a2e4798c9fb52c5617dcb50cb90ee1ef03d508c556f4089d422a634e8fb1"
CFG00_ID = "CFG00"

# frozen split (Stage I-U / Stage I-U-Eval)
SPLIT_SEED = 42 + 42          # primary_s42 role split, seed = 42 + model seed 42
N_TRAIN_NORMAL = 1014
N_CAL = 121
N_EVAL_NORMAL = 119
N_EVAL_ANOM = 135
N_EVAL = 254
CAL_IDS_SHA = "e3ddf2e01d9c4b1c8b892378c92251aaf6452c7a3da51aa30452148198c4fedd"
EVAL_NORMAL_IDS_SHA = "4bdf2c8840cbad41047df65f63efa15e147c7276eebc122908327989d2c8d1d5"
EVAL_ANOM_IDS_SHA = "201abfe5431e2954dc9e738380e74c815cb3484305b5744597af06c53d5581e3"
EVAL_IDS_SHA = "0810bfafc5772a563ef8035d521ce3fc3aa1e0ba0f3b5cd9799a290ac977427a"
TRAIN_IDS_SHA = "2bd3e0c0eb20907c92b39aaa401a29aac8a84848922007166f537218c07bf64b"

PRIMARY_SCORING = "max_abs_standardized_residual"
THRESHOLD_Q = 0.98
THRESHOLD_GRID = (0.95, 0.975, 0.98, 0.99)
SEEDS = (42, 123, 456)
BOOTSTRAP_SEED = 42
BOOTSTRAP_N = 1000

TRAIN_CFG = {
    "max_epochs": 200,
    "patience": 20,
    "batch_size": 64,
    "lr": 1e-3,
    "optimizer": "Adam",
    "weight_decay": 0.0,
    "early_stopping": "normal calibration (121) reconstruction MSE, restore best epoch",
}

for _d in (OUT_J, OUT_R, CACHE, LOGS, CKPT, SCALERS):
    _d.mkdir(parents=True, exist_ok=True)

LABELS_LOADED = False
LABELS_LOADED_AT: Optional[str] = None


# ---------------------------------------------------------------------------
# generic helpers
# ---------------------------------------------------------------------------
def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha(obj: Any) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                  ensure_ascii=False).encode("utf-8"))


def ids_sha(ids: Iterable[int]) -> str:
    return sha256_bytes("\n".join(str(int(x)) for x in sorted(ids)).encode("utf-8"))


def _num(x: Any, nd: int = 6) -> Any:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return round(v, nd)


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
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(sanitize(obj), indent=2, ensure_ascii=False)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    return sha256_bytes(text.encode("utf-8"))


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_npz(path: Path, **arrays: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return sha256_file(path)


def load_npz(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def _safe_div(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b in (None, 0):
        return None
    return float(a) / float(b)


def dist_summary(vals: Sequence[float]) -> dict:
    x = np.asarray([v for v in vals if v is not None], dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0}
    q = np.quantile(x, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99], method="linear")
    return {
        "n": int(x.size),
        "mean": _num(x.mean()),
        "std": _num(x.std(ddof=0)),
        "min": _num(x.min()),
        "q01": _num(q[0]),
        "q05": _num(q[1]),
        "q25": _num(q[2]),
        "median": _num(q[3]),
        "q75": _num(q[4]),
        "q95": _num(q[5]),
        "q99": _num(q[6]),
        "max": _num(x.max()),
    }


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> Tuple[Optional[float], Optional[float]]:
    if n <= 0:
        return (None, None)
    lo = 0.0 if k <= 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k >= n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return (_num(lo), _num(hi))


# ---------------------------------------------------------------------------
# frozen input loaders (label-free)
# ---------------------------------------------------------------------------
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
        })
    outer.sort(key=lambda z: z["index"])
    return {"raw": d, "outer": outer}


def load_channel_map() -> Dict[int, str]:
    df = pd.read_csv(DATASET_CSV, usecols=["segment", "channel"])
    return {int(s): str(c) for s, c in zip(df["segment"], df["channel"])}


def load_labels() -> pd.DataFrame:
    """The ONLY label entry point. Refuses to run before the freeze."""
    global LABELS_LOADED, LABELS_LOADED_AT
    freeze = OUT_J / "frozen_candidate_manifest.json"
    if not freeze.exists():
        raise RuntimeError("REFUSED: frozen_candidate_manifest.json absent; labels must not be read")
    man = load_json(freeze)
    if man.get("labels_loaded") is not False:
        raise RuntimeError("REFUSED: freeze manifest does not record labels_loaded=false")
    df = pd.read_csv(DATASET_CSV, usecols=["segment", "anomaly"]).set_index("segment").sort_index()
    LABELS_LOADED = True
    LABELS_LOADED_AT = now_utc()
    return df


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
                    "block_index": int(b.get("index", -1)),
                }
    missing = [int(s) for s in pop_ids if int(s) not in rows]
    if missing:
        raise RuntimeError(f"segment meta missing for {len(missing)} population ids")
    df = pd.DataFrame(rows.values()).set_index("segment").sort_index()
    df["block_start_ts"] = pd.to_datetime(df["block_start"], utc=True, errors="coerce")
    t0 = df["block_start_ts"].min()
    df["time_num"] = (df["block_start_ts"] - t0).dt.total_seconds().fillna(0.0)
    return df


def split_ids_halves(ids: Sequence[int], channel_map: Dict[int, str],
                     meta: pd.DataFrame, seed: int = 42) -> Tuple[List[int], List[int]]:
    """Frozen Stage I-U half split (byte-identical logic)."""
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


def build_frozen_split(mat: pd.DataFrame) -> dict:
    """Reconstruct the frozen Stage I-U / I-U-Eval partition and verify it."""
    contract = load_contract()
    nested = load_nested()
    channel_map = load_channel_map()
    pop_ids = sorted(set(contract["train_normal"]) | set(contract["validation_normal"])
                     | set(contract["anomalous_validation"]))
    meta = build_segment_meta(nested, channel_map, pop_ids)
    cal_ids, eval_normal_ids = split_ids_halves(contract["validation_normal"], channel_map,
                                                meta, seed=SPLIT_SEED)
    eval_anom_ids = sorted(contract["anomalous_validation"])
    eval_ids = sorted(list(eval_normal_ids) + eval_anom_ids)
    checks = {
        "train_normal_1014": len(contract["train_normal"]) == N_TRAIN_NORMAL,
        "train_ids_sha_matches": ids_sha(contract["train_normal"]) == TRAIN_IDS_SHA,
        "validation_normal_240": len(contract["validation_normal"]) == 240,
        "cal_121": len(cal_ids) == N_CAL,
        "cal_ids_sha_matches": ids_sha(cal_ids) == CAL_IDS_SHA,
        "eval_normal_119": len(eval_normal_ids) == N_EVAL_NORMAL,
        "eval_normal_ids_sha_matches": ids_sha(eval_normal_ids) == EVAL_NORMAL_IDS_SHA,
        "eval_anomalous_135": len(eval_anom_ids) == N_EVAL_ANOM,
        "eval_anomalous_ids_sha_matches": ids_sha(eval_anom_ids) == EVAL_ANOM_IDS_SHA,
        "eval_total_254": len(eval_ids) == N_EVAL,
        "eval_ids_sha_matches": ids_sha(eval_ids) == EVAL_IDS_SHA,
        "cal_eval_disjoint": len(set(cal_ids) & set(eval_ids)) == 0,
        "train_eval_disjoint": len(set(contract["train_normal"]) & set(eval_ids)) == 0,
        "train_cal_disjoint": len(set(contract["train_normal"]) & set(cal_ids)) == 0,
        "eval_subset_of_contract_validation": set(eval_ids) <= (
            set(contract["validation_normal"]) | set(contract["anomalous_validation"])),
        "feature_cache_has_all_ids": all(s in mat.index for s in
                                         contract["train_normal"] + cal_ids + eval_ids),
    }
    return {
        "contract": contract,
        "nested": nested,
        "channel_map": channel_map,
        "meta": meta,
        "population_ids": pop_ids,
        "train_ids": sorted(contract["train_normal"]),
        "cal_ids": cal_ids,
        "eval_normal_ids": eval_normal_ids,
        "eval_anom_ids": eval_anom_ids,
        "eval_ids": eval_ids,
        "checks": checks,
        "all_pass": all(checks.values()),
    }


# ---------------------------------------------------------------------------
# CFG00 preprocessing (identical to Stage F/G/I-U)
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
             "std": _num(sd[j]) if np.isfinite(sd[j]) else None}
            for j in range(len(features)) if not keep[j]
        ],
        "imputer": {"strategy": "median", "fit_scope": "normal_train_only",
                    "medians": [float(v) for v in med]},
        "scaler": {"type": "StandardScaler(ddof=0)", "fit_scope": "normal_train_only",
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


# ---------------------------------------------------------------------------
# torch models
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


class PlainAE:
    """MLP autoencoder; bottleneck = narrowest hidden layer (Stage F factory)."""

    @staticmethod
    def make(d: int, hidden: Sequence[int]):
        torch, nn = _torch()

        class _AE(nn.Module):
            def __init__(self):
                super().__init__()
                latent_idx = int(np.argmin(hidden))
                enc_dims = list(hidden[:latent_idx + 1])
                dec_dims = list(hidden[latent_idx + 1:])
                enc: List[nn.Module] = []
                prev = d
                for h in enc_dims:
                    enc += [nn.Linear(prev, h), nn.ReLU()]
                    prev = h
                self.encoder = nn.Sequential(*enc)
                dec: List[nn.Module] = []
                prev = enc_dims[-1]
                for h in dec_dims:
                    dec += [nn.Linear(prev, h), nn.ReLU()]
                    prev = h
                dec += [nn.Linear(prev, d)]
                self.decoder = nn.Sequential(*dec)
                self.latent_dim = int(enc_dims[-1])

            def encode(self, x):
                return self.encoder(x)

            def forward(self, x):
                return self.decoder(self.encoder(x))

        return _AE()


class SkipAE:
    """Residual MLP-AE: decoder hidden states get additive skips from the
    encoder hidden state of matching width. No input->output identity skip
    (that would make the task trivially solvable)."""

    @staticmethod
    def make(d: int, hidden: Sequence[int]):
        torch, nn = _torch()

        class _SkipAE(nn.Module):
            def __init__(self):
                super().__init__()
                latent_idx = int(np.argmin(hidden))
                self.enc_dims = list(hidden[:latent_idx + 1])
                self.dec_dims = list(hidden[latent_idx + 1:])
                self.latent_dim = int(self.enc_dims[-1])
                enc: List[nn.Module] = []
                prev = d
                for h in self.enc_dims:
                    enc += [nn.Linear(prev, h), nn.ReLU()]
                    prev = h
                self.encoder = nn.Sequential(*enc)
                dec: List[nn.Module] = []
                prev = self.enc_dims[-1]
                for h in self.dec_dims:
                    dec += [nn.Linear(prev, h)]
                    prev = h
                self.decoder_hidden = nn.ModuleList(dec)
                self.out = nn.Linear(prev, d)

            def encode(self, x):
                return self.encoder(x)

            def forward(self, x):
                acts: List[Any] = []
                h = x
                for layer in self.encoder:
                    h = layer(h)
                    if isinstance(layer, nn.Linear):
                        acts.append(h)
                # acts[-1] is the latent
                enc_hidden = acts[:-1]
                y = acts[-1]
                for i, layer in enumerate(self.decoder_hidden):
                    y = layer(y)
                    width = y.shape[1]
                    cand = [a for a in enc_hidden if a.shape[1] == width]
                    if cand:
                        y = y + cand[-1]
                    y = torch.relu(y)
                return self.out(y)

        return _SkipAE()


class VAEModel:
    """VAE 18-24-latent L. Reconstruction + KL (beta=1); reconstruction primary."""

    @staticmethod
    def make(d: int, hidden: Sequence[int], latent: int):
        torch, nn = _torch()

        class _VAE(nn.Module):
            def __init__(self):
                super().__init__()
                self.latent_dim = int(latent)
                self.enc = nn.Sequential(nn.Linear(d, hidden[0]), nn.ReLU())
                self.mu = nn.Linear(hidden[0], latent)
                self.logvar = nn.Linear(hidden[0], latent)
                self.dec = nn.Sequential(nn.Linear(latent, hidden[0]), nn.ReLU(),
                                         nn.Linear(hidden[0], d))

            def encode(self, x):
                h = self.enc(x)
                return self.mu(h), self.logvar(h)

            def forward(self, x):
                mu, logvar = self.encode(x)
                return self.dec(mu), mu, logvar

        return _VAE()


def make_model(cfg: dict):
    kind = cfg["kind"]
    if kind == "plain":
        return PlainAE.make(int(cfg["input_dim"]), cfg["hidden"])
    if kind == "skip":
        return SkipAE.make(int(cfg["input_dim"]), cfg["hidden"])
    if kind == "vae":
        return VAEModel.make(int(cfg["input_dim"]), cfg["hidden"], int(cfg["latent"]))
    raise ValueError(kind)


def reconstruct(model, X: np.ndarray) -> np.ndarray:
    torch, _ = _torch()
    with torch.no_grad():
        xb = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        out = model(xb)
        rec = out[0] if isinstance(out, tuple) else out
    return rec.numpy().astype(np.float64)


def latent_of(model, X: np.ndarray) -> np.ndarray:
    torch, _ = _torch()
    with torch.no_grad():
        xb = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        if isinstance(model, type(None)):  # pragma: no cover
            raise RuntimeError("no model")
        if hasattr(model, "mu"):
            z = model.encode(xb)[0]
        else:
            z = model.encode(xb)
    return z.numpy().astype(np.float64)


def train_ae(Xtr: np.ndarray, Xval: np.ndarray, seed: int, cfg: dict) -> dict:
    torch, nn = _torch()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = make_model({**cfg, "input_dim": Xtr.shape[1]})
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]),
                           weight_decay=float(cfg.get("weight_decay", 0.0)))
    X = torch.from_numpy(np.ascontiguousarray(Xtr, dtype=np.float32))
    Xv = torch.from_numpy(np.ascontiguousarray(Xval, dtype=np.float32))
    rng = np.random.default_rng(seed)
    n = len(X)
    sigma = float(cfg.get("denoising_sigma", 0.0))
    l1 = float(cfg.get("l1_latent", 0.0))
    is_vae = cfg["kind"] == "vae"
    beta = float(cfg.get("beta_kl", 1.0))
    best_val, best_state, best_epoch, bad = float("inf"), None, 0, 0
    history = []
    t0 = time.perf_counter()
    bs = int(cfg["batch_size"])
    for ep in range(1, int(cfg["max_epochs"]) + 1):
        model.train()
        perm = rng.permutation(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb = X[idx]
            xin = xb + torch.randn_like(xb) * sigma if sigma > 0 else xb
            opt.zero_grad(set_to_none=True)
            if is_vae:
                rec, mu, logvar = model(xin)
                rec_loss = ((rec - xb) ** 2).mean()
                kl = (-0.5 * (1 + logvar - mu ** 2 - torch.exp(logvar))).sum(dim=1).mean()
                loss = rec_loss + beta * kl
            else:
                rec = model(xin)
                rec_loss = ((rec - xb) ** 2).mean()
                loss = rec_loss
                if l1 > 0:
                    z = model.encode(xin)
                    loss = loss + l1 * z.abs().mean()
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(idx)
        tr_loss = tot / n
        model.eval()
        with torch.no_grad():
            out = model(Xv)
            val_rec = out[0] if isinstance(out, tuple) else out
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


def save_checkpoint(path: Path, model, cfg: dict, seed: int, scaler: dict,
                    extra: Optional[dict] = None) -> str:
    torch, _ = _torch()
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "input_dim": int(cfg["input_dim"]),
        "hidden": list(cfg["hidden"]),
        "kind": cfg["kind"],
        "latent": int(cfg["latent"]) if cfg.get("latent") else None,
        "denoising_sigma": float(cfg.get("denoising_sigma", 0.0)),
        "l1_latent": float(cfg.get("l1_latent", 0.0)),
        "beta_kl": float(cfg.get("beta_kl", 1.0)),
        "seed": int(seed),
        "features": list(cfg["features"]),
        "scaler_sha256": canonical_sha(scaler),
        "extra": extra or {},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return sha256_file(path)


def load_checkpoint(path: Path):
    torch, _ = _torch()
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = {
        "kind": payload["kind"], "hidden": list(payload["hidden"]),
        "input_dim": int(payload["input_dim"]),
        "latent": payload.get("latent"),
    }
    model = make_model(cfg)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
def fit_sigma(cal_res: np.ndarray) -> np.ndarray:
    """Frozen Stage I-U sigma: std(ddof=0) with a relative floor."""
    sd = np.std(cal_res, axis=0, ddof=0)
    if np.any(sd > 0):
        floor = max(1e-9, float(np.median(sd[sd > 0])) * 1e-6)
    else:
        floor = 1e-9
    return np.where(np.isfinite(sd) & (sd > floor), sd, floor)


def score_bundle(res: np.ndarray, sigma: np.ndarray) -> Dict[str, np.ndarray]:
    """All declared AE scores from a residual matrix (n x d)."""
    abs_std = np.abs(np.asarray(res, dtype=np.float64)) / sigma[None, :]
    srt = np.sort(abs_std, axis=1)[:, ::-1]
    k3 = min(3, abs_std.shape[1])
    k5 = min(5, abs_std.shape[1])
    return {
        PRIMARY_SCORING: abs_std.max(axis=1),
        "mean_squared_reconstruction_error": (np.asarray(res, dtype=np.float64) ** 2).mean(axis=1),
        "mean_abs_standardized_residual": abs_std.mean(axis=1),
        "top3_mean_abs_standardized_residual": srt[:, :k3].mean(axis=1),
        "top5_mean_abs_standardized_residual": srt[:, :k5].mean(axis=1),
        "featurewise_residual_std": np.std(np.asarray(res, dtype=np.float64), axis=0, ddof=0),
    }


def fit_threshold_quantile(scores: np.ndarray, q: float) -> float:
    s = np.asarray(scores, dtype=np.float64)
    s = s[np.isfinite(s)]
    return float(np.quantile(s, q, method="linear"))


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
    """Average precision (step interpolation), identical to Stage I-U-Eval."""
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
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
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
# protected-artifact inventory
# ---------------------------------------------------------------------------
EXCLUDE_DIRS = {".venv", ".pytest_cache", "__pycache__", "_unneeded", ".git"}
NEW_DIRS = {str(OUT_J), str(OUT_R)}


def protected_scope() -> List[Path]:
    files: List[Path] = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        s = str(p)
        if any(f"{chr(92)}{d}{chr(92)}" in s or s.endswith(f"{chr(92)}{d}") for d in EXCLUDE_DIRS):
            continue
        if any(s.startswith(nd) for nd in NEW_DIRS):
            continue
        files.append(p)
    return files


def _hash_one(p: Path) -> Tuple[str, dict]:
    rel = str(p.relative_to(ROOT)).replace("\\", "/")
    return rel, {"sha256": sha256_file(p), "size": int(p.stat().st_size)}


def inventory() -> Dict[str, dict]:
    """SHA-256 of every historical file (threaded: the workload is I/O bound)."""
    from concurrent.futures import ThreadPoolExecutor
    files = protected_scope()
    out: Dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for rel, rec in ex.map(_hash_one, files):
            out[rel] = rec
    return out


def inventory_digest(inv: Dict[str, dict]) -> str:
    payload = "\n".join(f"{k}:{v['sha256']}" for k, v in sorted(inv.items()))
    return sha256_bytes(payload.encode("utf-8"))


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
        "n_changed": len(changed),
        "n_added": len(added),
        "unchanged": len(changed) == 0 and len(added) == 0,
        "before_digest": inventory_digest(before),
        "after_digest": inventory_digest(after),
    }
