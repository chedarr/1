from __future__ import annotations

import hashlib


def ids_sha(ids) -> str:
    return hashlib.sha256("\n".join(map(str, sorted(int(x) for x in ids))).encode()).hexdigest()


def check_disjoint(sets: dict) -> dict:
    keys = list(sets)
    out = {}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            out[f"{a}_vs_{b}"] = len(set(sets[a]) & set(sets[b]))
    return out


def candidate_map(candidates) -> dict:
    return {c["candidate_id"]: c for c in candidates}
