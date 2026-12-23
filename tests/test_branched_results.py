"""Checksums and post-hoc verifier checks for saved branched results."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from arabic_poetry.verifier import ArudVerifier

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"


def test_branched_results_checksum_and_counts():
    raw = (RESULTS / "branched_results.json").read_bytes()
    summary = json.loads(
        (RESULTS / "branched_results_summary.json").read_text(encoding="utf-8")
    )
    assert hashlib.sha256(raw).hexdigest() == summary["sha256"]
    data = json.loads(raw.decode("utf-8"))
    assert set(data) == {"lex", "none"}
    assert len(data["lex"]) == 100 and len(data["none"]) == 100
    assert summary["same_meter_rawi_sequence_in_both_modes"] is True
    for mode in ("lex", "none"):
        assert summary["modes"][mode]["requests"] == 100
        assert summary["modes"][mode]["found_nonempty"] == 100
        assert summary["modes"][mode]["unique_meter_rawi_pairs"] == 68


def test_branched_results_reverify_with_arud_verifier():
    data = json.loads(
        (RESULTS / "branched_results.json").read_text(encoding="utf-8")
    )
    verifier = ArudVerifier()
    checked = 0
    for mode in ("lex", "none"):
        for item in data[mode]:
            parts = item["found"].split("  ")
            assert len(parts) == 2, (mode, item)
            sadr, ajuz = parts
            res = verifier.evaluate_bayt(sadr, ajuz, target_meter=item["meter"])
            assert res.valid, (mode, item)
            assert res.detected_meter == item["meter"], (mode, item)
            assert res.rawi == item["rawi"], (mode, item)
            checked += 1
    assert checked == 200
