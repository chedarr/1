from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_many(root: Path, paths) -> dict:
    out = {}
    for p in paths:
        fp = root / p
        out[p] = sha256_file(fp) if fp.exists() else None
    return out


def compare_hashes(before: dict, after: dict) -> dict:
    result = {}
    for p, b in before.items():
        a = after.get(p)
        if b is None or a is None:
            result[p] = "not_verifiable"
        elif b == a:
            result[p] = "pass"
        else:
            result[p] = "fail"
    return result
