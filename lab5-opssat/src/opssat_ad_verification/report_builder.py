from __future__ import annotations

import json
from pathlib import Path


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def build_markdown(v: dict) -> str:
    lines = [
        "# OPSSAT-AD Stage B verification report",
        "",
        f"**Stage:** B · **Verification status:** `{v['verification_status']}`",
        "",
        "## Summary",
        "",
        f"- Checks: {v['check_count']}",
        f"- Pass: {v['status_counts'].get('pass', 0)}",
        f"- Fail: {v['status_counts'].get('fail', 0)}",
        f"- Not verifiable: {v['status_counts'].get('not_verifiable', 0)}",
        f"- Blocked: {v['status_counts'].get('blocked', 0)}",
        f"- Next stage allowed: `{str(v['next_stage_allowed']).lower()}`",
        f"- Holdout access verification: `{v['holdout_access_verification']}`",
        "",
        "## Checks",
        "",
        "| ID | Check | Status | Blocking | Evidence |",
        "|---|---|---|---|---|",
    ]
    for c in v["checks"]:
        lines.append(
            f"| {c['check_id']} | {c['check_name']} | `{c['status']}` | "
            f"{str(c['blocking']).lower()} | {c['evidence']} |"
        )
    lines += [
        "",
        "## Limitations",
        "",
        "- Stage B is contract fixation and verification only.",
        "- No training, inference, metrics, or holdout evaluation.",
        "- Temporal, statistical and external independence are not established.",
        "- `comparable_to_lab5: false`.",
        "",
    ]
    return "\n".join(lines)
