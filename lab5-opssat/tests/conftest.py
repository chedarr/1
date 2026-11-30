"""Test collection policy for the canonical Lab 5 package.

The files below belong to earlier experimental rounds (rounds D/E/F/G1) whose
artifacts are not part of the canonical Lab 5 and were intentionally left out.
They are kept for audit but cannot run without those superseded artifacts.
Stage J itself is covered by ``verify_artifacts.py`` and
``scripts/reproduce_stage_j.py``.
"""

collect_ignore = [
    "test_final_summary.py",
    "test_loader.py",
    "test_round_d_config.py",
    "test_round_e.py",
    "test_round_f_contract.py",
    "test_round_f_final_phase1b.py",
    "test_round_f_final_phase1c.py",
    "test_round_g1_contract.py",
    "test_round_g1_final.py",
    "test_round_g1_gated.py",
    "test_round_g1_named.py",
]
