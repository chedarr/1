from __future__ import annotations

import json
from pathlib import Path


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def missing_fields(obj: dict, fields) -> list:
    return [f for f in fields if f not in obj]


def json_parse_status(paths) -> dict:
    out = {}
    for p in paths:
        try:
            json.loads(Path(p).read_text(encoding="utf-8"))
            out[str(p)] = "pass"
        except Exception:
            out[str(p)] = "fail"
    return out
