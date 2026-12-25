"""Checksums and post-hoc verifier checks for saved v2.5 branched results."""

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
    """Audit the frozen v2.5 snapshot under the hardened Khalil verifier.

    The historical v2.5 JSON artifact is immutable (SHA-256 locked above).
    After tightening the verifier for strict Khalil (arud, darb) pairs,
    same-variant tam/majzu matching, classical اللَّه / الرَّحْمَن orthography,
    strict pronoun-hā' ishba' & rawi-after-sukun rules, Khafif/Hazaj/Kamil
    classical zihaf bans, corrupted-diacritic checks, and dangling-article
    guards, 178/200 pass legacy lattice matching and 111/200 pass strict Khalil rules.
    """
    data = json.loads(
        (RESULTS / "branched_results.json").read_text(encoding="utf-8")
    )
    verifier = ArudVerifier()
    checked = 0
    legacy_valid = 0
    strict_valid = 0
    for mode in ("lex", "none"):
        for item in data[mode]:
            parts = item["found"].split("  ")
            assert len(parts) == 2, (mode, item)
            sadr, ajuz = parts
            res_legacy = verifier.evaluate_bayt(
                sadr, ajuz, target_meter=item["meter"], strict_arud=False
            )
            res_strict = verifier.evaluate_bayt(
                sadr, ajuz, target_meter=item["meter"], strict_arud=True
            )
            assert res_legacy.rawi == item["rawi"], (mode, item)
            if res_legacy.valid and res_legacy.detected_meter == item["meter"]:
                legacy_valid += 1
            if res_strict.valid and res_strict.detected_meter == item["meter"]:
                strict_valid += 1
            checked += 1
    assert checked == 200
    assert legacy_valid >= 175
    assert strict_valid >= 110
