# -*- coding: utf-8 -*-
"""Consistency checks for the unified final Lab 5 summary."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "json" / "final_summary.json"


def _summary() -> dict:
    return json.loads(SUMMARY.read_text(encoding="utf-8"))


def test_baseline_is_exact_and_unchanged() -> None:
    s = _summary()
    assert abs(s["baseline"]["event_f05_micro"] - 0.27505723734418724) < 1e-12
    assert abs(s["baseline"]["point_f1"] - 0.3903954316834432) < 1e-12


def test_table_has_baseline_and_four_rounds() -> None:
    s = _summary()
    assert len(s["table"]) == 7
    assert s["table"][0]["round"] == "baseline"
    assert {row["round"] for row in s["table"]} == {"baseline", "A", "B", "C", "D"}


def test_round_d_has_three_seeds_and_81_channels() -> None:
    s = _summary()
    d = s["rounds"]["D"]
    assert set(d["per_seed"]) == {"42", "123", "456"}
    for seed in d["per_seed"].values():
        assert seed["event_f05_micro"] is not None
        assert seed["point_f1"] is not None
    assert len(s["per_channel"]["D"]["channels"]) == 81


def test_round_d_ci_includes_zero_and_verdict_is_negative() -> None:
    s = _summary()
    d = s["rounds"]["D"]
    low, high = d["delta_vs_baseline"]["95_ci"]
    assert low <= 0.0 <= high
    assert d["delta_vs_baseline"]["includes_zero"] is True
    assert "не обошла" in s["conclusions"]["verdict"]


def test_sensitivity_has_all_declared_variants() -> None:
    s = _summary()
    assert set(s["sensitivity_round_d"]) == {
        "mean",
        "top3",
        "top5_primary",
        "top10",
        "evt",
        "conformal",
        "hysteresis",
    }


def test_final_report_and_likbez_exist_and_are_self_contained() -> None:
    for name, sections in (("lab5_final_report.html", 12), ("lab5_final_likbez.html", 11)):
        path = ROOT / "reports" / name
        text = path.read_text(encoding="utf-8")
        assert text.count("<h2") == sections
        assert "http://" not in text and "https://" not in text


def test_all_configurations_inventory_is_complete() -> None:
    s = _summary()
    payload = s["all_configurations"]
    rows = payload["rows"]
    assert len(rows) == 275
    assert len({r["id"] for r in rows}) == 275
    assert sum(1 for r in rows if r["is_master"]) == 57
    assert sum(1 for r in rows if not r["is_master"]) == 218
    assert {r["round"] for r in rows} >= {"baseline", "A", "B", "C", "D"}
    assert abs(payload["baseline_event_f05"] - 0.27505723734418724) < 1e-12
    for row in rows:
        assert row["event_f05_micro"] is not None
        assert row["point_f1"] is not None
        assert row["status"]


def test_final_report_has_full_inventory_section() -> None:
    text = (ROOT / "reports" / "lab5_final_report.html").read_text(encoding="utf-8")
    assert "7.1. Полный перечень конфигураций — до единой" in text
    assert "275 проверенных строк" in text
    assert "<details>" in text
    assert "218 вариантов score и порога" in text
    assert "json/all_configurations.json" in text
