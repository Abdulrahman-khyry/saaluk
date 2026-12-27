"""End-to-end tests for the zero-dependency Sa'luk Al-Khalil v3 + Nahw/Sarf MCP Server.

Tests BOTH:
  1. Direct in-process protocol dispatch (all 7 tools, 2 prompts, 2 resources, security caps).
  2. Real stdio subprocess execution of BOTH `python -m arabic_poetry.mcp_server` AND the
     standalone zero-install plugin script `plugins/saaluk-arud/server/saaluk_arud_mcp.py`
     using both newline-delimited JSON and Content-Length framed messages.
  3. Exact byte-for-byte parity between `src/arabic_poetry/` and `plugins/saaluk-arud/server/`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
PLUGIN_DIR = REPO_ROOT / "plugins" / "saaluk-arud"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from arabic_poetry.mcp_server import SaalukArudMCPServer


@pytest.fixture(scope="module")
def srv() -> SaalukArudMCPServer:
    return SaalukArudMCPServer()


def _rpc(srv: SaalukArudMCPServer, method: str, params: dict | None = None, req_id: int = 1) -> dict:
    resp = srv.dispatch({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}})
    assert resp is not None
    return resp


# ---------------------------------------------------------------------------
# 1. Plugin Manifest & Mirror Parity
# ---------------------------------------------------------------------------

def test_plugin_manifest_and_standalone_parity() -> None:
    manifest = json.loads((PLUGIN_DIR / "plugin.json").read_text(encoding="utf-8"))
    allowed_keys = {
        "name", "displayName", "version", "description", "logo",
        "suggestedPrompts", "author", "homepage", "repository", "disabled",
    }
    assert set(manifest.keys()).issubset(allowed_keys)
    assert manifest["name"] == "saaluk-arud"
    assert 1 <= len(manifest["suggestedPrompts"]) <= 3

    assert (SRC_DIR / "arabic_poetry" / "verifier.py").read_text(encoding="utf-8") == (
        PLUGIN_DIR / "server" / "verifier.py"
    ).read_text(encoding="utf-8")
    assert (SRC_DIR / "arabic_poetry" / "fluency.py").read_text(encoding="utf-8") == (
        PLUGIN_DIR / "server" / "fluency.py"
    ).read_text(encoding="utf-8")
    assert (SRC_DIR / "arabic_poetry" / "mcp_server.py").read_text(encoding="utf-8") == (
        PLUGIN_DIR / "server" / "saaluk_arud_mcp.py"
    ).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 2. MCP Handshake, Capabilities, Tools, Prompts & Resources Discovery
# ---------------------------------------------------------------------------

def test_initialize_and_discovery(srv: SaalukArudMCPServer) -> None:
    init = _rpc(srv, "initialize", {"protocolVersion": "2025-03-26", "clientInfo": {"name": "pytest"}})
    assert init["result"]["protocolVersion"] == "2025-03-26"
    assert init["result"]["serverInfo"]["name"] == "saaluk-arud-mcp"
    assert "tools" in init["result"]["capabilities"]
    assert "prompts" in init["result"]["capabilities"]
    assert "resources" in init["result"]["capabilities"]

    # Notification returns None
    assert srv.dispatch({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert _rpc(srv, "ping")["result"] == {}

    tools = _rpc(srv, "tools/list")["result"]["tools"]
    tool_names = {t["name"] for t in tools}
    assert tool_names == {
        "evaluate_candidates",
        "verify_bayt",
        "verify_poem",
        "scan_hemistich",
        "diagnose_and_guide_repair",
        "audit_nahw_and_sarf",
        "list_meters_and_rules",
    }

    prompts = _rpc(srv, "prompts/list")["result"]["prompts"]
    assert {p["name"] for p in prompts} == {"compose_classical_poem", "repair_broken_verse"}

    resources = _rpc(srv, "resources/list")["result"]["resources"]
    assert {r["uri"] for r in resources} == {"arud://meters/all", "arud://rules/nahw-sarf"}


# ---------------------------------------------------------------------------
# 3. All 7 Tools Functional & Critical Prosody / Nahw / Sarf Verification
# ---------------------------------------------------------------------------

def test_verify_bayt_prosody_and_nahw_sarf(srv: SaalukArudMCPServer) -> None:
    # Clean Antara verse -> accepted=True
    r1 = _rpc(srv, "tools/call", {
        "name": "verify_bayt",
        "arguments": {
            "sadr": "وَلَقَدْ ذَكَرْتُكِ وَالرِّمَاحُ نَوَاهِلٌ",
            "ajuz": "مِنِّي وَبِيضُ الْهِنْدِ تَقْطُرُ مِنْ دَمِي",
            "target_meter": "kamil",
            "target_rawi": "م",
            "mode": "strict",
        },
    })["result"]["structuredContent"]
    assert r1["accepted"] is True
    assert r1["prosody"]["valid"] is True
    assert r1["prosody"]["detected_meter"] == "kamil"
    assert r1["nahw_sarf"]["ok"] is True

    # Prosodically valid but Nahw-broken (إِنَّ الْحَقُّ + فِي الْبَيْتُ) -> accepted=False
    r2 = _rpc(srv, "tools/call", {
        "name": "verify_bayt",
        "arguments": {
            "sadr": "إِنَّ الْحَقُّ يَعْلُو فَوْقَ كُلِّ مَكَانَةٍ",
            "ajuz": "فِي الْبَيْتُ يَشْدُو الْمَجْدُ فِي كُلِّ مَوْطِنِ",
            "check_nahw": True,
        },
    })["result"]["structuredContent"]
    assert r2["accepted"] is False
    assert r2["nahw_sarf"]["ok"] is False
    assert len(r2["nahw_sarf"]["categories"]["nahw"]) >= 2

    # Rare classical zihaf (Waqs in Kamil): accepted in classical, rejected in strict
    r_cl = _rpc(srv, "tools/call", {
        "name": "verify_bayt",
        "arguments": {
            "sadr": "مُفَاعِلُنْ مُتَفَاعِلُنْ مُتَفَاعِلُنْ",
            "ajuz": "مُتَفَاعِلُنْ مُتَفَاعِلُنْ مُتَفَاعِلُنْ",
            "target_meter": "kamil",
            "mode": "classical",
        },
    })["result"]["structuredContent"]
    assert r_cl["accepted"] is True

    r_st = _rpc(srv, "tools/call", {
        "name": "verify_bayt",
        "arguments": {
            "sadr": "مُفَاعِلُنْ مُتَفَاعِلُنْ مُتَفَاعِلُنْ",
            "ajuz": "مُتَفَاعِلُنْ مُتَفَاعِلُنْ مُتَفَاعِلُنْ",
            "target_meter": "kamil",
            "mode": "strict",
        },
    })["result"]["structuredContent"]
    assert r_st["accepted"] is False


def test_verify_poem_11_gates(srv: SaalukArudMCPServer) -> None:
    # Clean Imru al-Qays 2-bayt poem via poem_text -> 11/11 gates PASS
    poem_txt = (
        "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ  بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ\n"
        "فَتُوضِحَ فَالْمِقْرَاةِ لَمْ يَعْفُ رَسْمُهَا  لِمَا نَسَجَتْهَا مِنْ جَنُوبٍ وَشَمْأَلِ"
    )
    res_ok = _rpc(srv, "tools/call", {
        "name": "verify_poem",
        "arguments": {"poem_text": poem_txt, "target_meter": "tawil", "target_rawi": "ل", "mode": "strict"},
    })["result"]["structuredContent"]
    assert res_ok["accepted"] is True
    assert res_ok["gates_passed"] == 11 and res_ok["gates_total"] == 11
    assert res_ok["gates"]["no_template_cloning"] is True
    assert res_ok["gates"]["no_sinad_tawjih"] is True
    assert res_ok["failing_bayt_indices"] == []

    # Sinad al-Tawjih (مُلْتَطِمْ [kasra] vs تُكْتَتَمْ [fatha] in muqayyada rhyme) MUST fail strict mode!
    res_tawjih = _rpc(srv, "tools/call", {
        "name": "verify_poem",
        "arguments": {
            "meter": "kamil",
            "rawi": "م",
            "mode": "strict",
            "verses": [
                "أَنَا فِي زَمَانِي وَحْدَتِي وَتَفَرُّدِي ** وَالْحُبُّ فِي قَلْبِي كَبَحْرٍ مُلْتَطِمْ",
                "أَهْوَى وَقَلْبِي فِي الْمَحَبَّةِ مُعْلِنٌ ** وَعَلَى الْعُيُونِ مَشَاعِرِي لَا تُكْتَتَمْ",
            ],
        },
    })["result"]["structuredContent"]
    assert res_tawjih["accepted"] is False
    assert res_tawjih["gates"]["no_sinad_tawjih"] is False

    # verify_poem accepts aliases (verses/meter/rawi) and rejects cloned templates on Gate #10
    res_clone = _rpc(srv, "tools/call", {
        "name": "verify_poem",
        "arguments": {
            "meter": "kamil",
            "rawi": "م",
            "verses": [
                "إِنِّي أَنَا السَّيْفُ الصَّقِيلُ إِذَا سَطَا ** بَلْ أَلْتَقِي فِي الْحَرْبِ غَيْرَ مُذَمَّمِ",
                "إِنِّي أَنَا النَّصْلُ الصَّقِيلُ إِذَا سَطَا ** بَلْ أَلْتَقِي فِي الْحَرْبِ غَيْرَ مُسَلَّمِ",
            ],
        },
    })["result"]["structuredContent"]
    assert res_clone["accepted"] is False
    assert res_clone["gates"]["no_template_cloning"] is False
    assert len(res_clone["template_cloning_errors"]) >= 2

    # Mixed darb in Tawil (maqbud vs sahih) -> darb_unity fails
    res_bad = _rpc(srv, "tools/call", {
        "name": "verify_poem",
        "arguments": {
            "bayts": [
                {"sadr": "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ", "ajuz": "بِسِقْطِ اللِّوَى يَغْدُو الْفَتَى يَتَوَقَّمَا"},
                {"sadr": "فَتُوضِحَ فَالْمِقْرَاةِ لَمْ يَعْفُ رَسْمُهَا", "ajuz": "بِقَوْلٍ يُرِي الْأَعْدَاءَ عَدْلًا وَبِالْحُكْمَا"},
            ],
            "target_meter": "tawil",
        },
    })["result"]["structuredContent"]
    assert res_bad["accepted"] is False
    assert res_bad["gates"]["darb_unity"] is False


def test_scan_hemistich_and_diagnose_repair(srv: SaalukArudMCPServer) -> None:
    # Valid Tawil sadr
    sc = _rpc(srv, "tools/call", {
        "name": "scan_hemistich",
        "arguments": {"text": "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ", "target_meter": "tawil", "role": "sadr"},
    })["result"]["structuredContent"]
    assert sc["valid"] is True
    assert sc["matches"][0]["meter"] == "tawil"

    # Broken Tawil ajuz (good sadr, broken ajuz with اللَّهِ) -> sadr keep, ajuz rewrite!
    diag = _rpc(srv, "tools/call", {
        "name": "diagnose_and_guide_repair",
        "arguments": {
            "sadr": "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ",
            "ajuz": "وَعِنْدَ اللَّهِ لَيْسَ الْمَشَاعِرُ بِالْفَخْمَا",
            "target_meter": "tawil",
            "target_rawi": "ل",
        },
    })["result"]["structuredContent"]
    assert diag["ready"] is False
    assert diag["sadr_action"] == "keep"
    assert diag["ajuz_action"] == "rewrite_ajuz"
    assert "meter_rules" not in diag  # compact by default to prevent LLM context bloat
    assert diag["sadr_analysis"]["valid_alone"] is True
    assert diag["sadr_analysis"]["tafail"] == ["فَعُولُنْ", "مَفَاعِيلُنْ", "فَعُولُنْ", "مَفَاعِلُنْ"]
    assert "".join(w["weights"] for w in diag["sadr_analysis"]["words"]) == diag["sadr_analysis"]["weights"]
    assert "".join(w["weights"] for w in diag["ajuz_analysis"]["words"]) == diag["ajuz_analysis"]["weights"]
    assert diag["ajuz_analysis"]["valid_alone"] is False
    assert len(diag["repair_instructions"]) >= 2

    # Corrupted diacritics & dangling sadr article must fail scan_hemistich prosody_valid
    sc_bad = _rpc(srv, "tools/call", {
        "name": "scan_hemistich",
        "arguments": {"text": "وَلَقَدْ ذَكَرْتُكِ وَالرِّمَاحُ نَوَاهْاٌ", "target_meter": "kamil", "role": "sadr"},
    })["result"]["structuredContent"]
    assert sc_bad["prosody_valid"] is False and sc_bad["nahw_sarf_ok"] is False

    # Required ridf mismatch must mark ajuz_action == "rewrite_ajuz"
    diag_ridf = _rpc(srv, "tools/call", {
        "name": "diagnose_and_guide_repair",
        "arguments": {
            "sadr": "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ",
            "ajuz": "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ",
            "target_meter": "tawil",
            "target_rawi": "ل",
            "required_ridf": "alif",
        },
    })["result"]["structuredContent"]
    assert diag_ridf["ready"] is False
    assert diag_ridf["sadr_action"] == "keep"
    assert diag_ridf["ajuz_action"] == "rewrite_ajuz"

    # Voweled ة (/t/) matches target_rawi="ت" in verify_bayt
    vb_ta = _rpc(srv, "tools/call", {
        "name": "verify_bayt",
        "arguments": {
            "sadr": "إِذَا الشَّعْبُ يَوْمًا أَرَادَ الْحَيَاةِ",
            "ajuz": "فَلَا بُدَّ مِنْ كَسْرِ قَيْدِ الطُّغَاةِ",
            "target_meter": "mutaqarib",
            "target_rawi": "ت",
            "mode": "strict",
        },
    })["result"]["structuredContent"]
    assert vb_ta["accepted"] is True and vb_ta["rawi_matches"] is True


def test_evaluate_candidates_batch_tournament_and_anti_rakaka(srv: SaalukArudMCPServer) -> None:
    # 1. Tournament ranks vivid classical verse ABOVE AI cliché padded verse, and rejects broken/itaa/Nahw drafts
    tourney = _rpc(srv, "tools/call", {
        "name": "evaluate_candidates",
        "arguments": {
            "target_meter": "kamil",
            "target_rawi": "م",
            "is_opening_bayt": False,
            "required_darb_class": "sahih",
            "required_rawi_haraka": "kasra",
            "required_ridf": "none",
            "used_rhyme_words": ["المتبسم"],
            "candidates": [
                # Broken ajuz
                {"sadr": "وَلَقَدْ ذَكَرْتُكِ وَالرِّمَاحُ نَوَاهِلٌ", "ajuz": "وَبِيضُ الْهِنْدُ تَقْطُرُ مِنْ دَمِي"},
                # Valid meter + Nahw, but uses robotic AI cliché filler (فِي كُلِّ حِينِ) -> penalized!
                {"sadr": "وَلَقَدْ ذَكَرْتُكِ فِي كُلِّ حِينِ نَوَاهِلٌ", "ajuz": "مِنِّي وَبِيضُ الْهِنْدِ تَقْطُرُ مِنْ دَمِي"},
                # Itaa violation (repeats used rhyme word المتبسم)
                {"sadr": "فَوَدِدْتُ تَقْبِيلَ السُّيُوفِ لِأَنَّهَا", "ajuz": "لَمَعَتْ كَبَارِقِ ثَغْرِكِ الْمُتَبَسِّمِ"},
                # Clean, vivid classical winner (Antara)
                {"sadr": "وَلَقَدْ ذَكَرْتُكِ وَالرِّمَاحُ نَوَاهِلٌ", "ajuz": "مِنِّي وَبِيضُ الْهِنْدِ تَقْطُرُ مِنْ دَمِي"},
            ],
        },
    })["result"]["structuredContent"]
    assert tourney["status"] == "ACCEPTED"
    assert tourney["winner"]["candidate_index"] == 4
    assert tourney["winner"]["reward"] == 100
    assert tourney["locked_invariants_for_next_bayt"]["required_darb_class"] == "sahih"
    assert tourney["locked_invariants_for_next_bayt"]["required_rawi_haraka"] == "kasra"

    # 2. When 0 full bayts pass, harvests best_valid_sadrs + word-level syllable alignment
    retry = _rpc(srv, "tools/call", {
        "name": "evaluate_candidates",
        "arguments": {
            "target_meter": "kamil",
            "target_rawi": "م",
            "candidates": [
                {"sadr": "وَلَقَدْ ذَكَرْتُكِ وَالرِّمَاحُ نَوَاهِلٌ", "ajuz": "وَبِيضُ الْهِنْدُ تَقْطُرُ مِنْ دَمِي"},
            ],
        },
    })["result"]["structuredContent"]
    assert retry["status"] == "RETRY_BATCH"
    assert len(retry["best_valid_sadrs"]) == 1
    assert retry["best_valid_sadrs"][0]["sadr"] == "وَلَقَدْ ذَكَرْتُكِ وَالرِّمَاحُ نَوَاهِلٌ"
    assert retry["closest_failures"][0]["ajuz_delta"] == -2
    assert retry["closest_failures"][0]["ajuz_broken_word"] is not None
    assert retry["closest_failures"][0]["ajuz_words"]

    # 3. locked_sadr + batch of ajuz strings finishes in 1 call
    locked_res = _rpc(srv, "tools/call", {
        "name": "evaluate_candidates",
        "arguments": {
            "target_meter": "kamil",
            "target_rawi": "م",
            "locked_sadr": "وَلَقَدْ ذَكَرْتُكِ وَالرِّمَاحُ نَوَاهِلٌ",
            "candidates": [
                "وَبِيضُ الْهِنْدُ تَقْطُرُ مِنْ دَمِي",
                "مِنِّي وَبِيضُ الْهِنْدِ تَقْطُرُ مِنْ دَمِي",
            ],
        },
    })["result"]["structuredContent"]
    assert locked_res["status"] == "ACCEPTED"
    assert locked_res["winner"]["candidate_index"] == 2

    # 4. Sadr-only string batch
    sadr_batch = _rpc(srv, "tools/call", {
        "name": "evaluate_candidates",
        "arguments": {
            "target_meter": "tawil",
            "role": "sadr",
            "candidates": [
                "قِفَا نَبْكِ ذِكْرَى حَبِيبٍ وَمَنْزِلِ",
                "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ",
            ],
        },
    })["result"]["structuredContent"]
    assert sadr_batch["status"] == "ACCEPTED"
    assert sadr_batch["winner"]["candidate_index"] == 2

    # 5. Anti-rakaka cliché punishment directly ranks clean poetry higher than cliché padding
    cliche_check = srv.auditor.audit_poetic_strength(
        "أَمْضِي إِلَى الْعَلْيَاءِ فِي كُلِّ حِينِ",
        "أَبْنِي مَعَالِي الْمَجْدِ دُونَ تَرَدُّدِ",
    )
    assert cliche_check["rakaka_penalty"] >= 40
    assert len(cliche_check["cliche_hits"]) >= 2

    # 6. Musicality/rhythm scoring: musical Kamil (4 salim مُتَفَاعِلُنْ) beats Rajaz-heavy Kamil (5 idmar)
    rhythm_res = _rpc(srv, "tools/call", {
        "name": "evaluate_candidates",
        "arguments": {
            "target_meter": "kamil",
            "target_rawi": "م",
            "is_opening_bayt": False,
            "candidates": [
                # Only 1 salim مُتَفَاعِلُنْ + 5 مُتْفَاعِلُنْ (Rajaz-heavy Kamil)
                {"sadr": "يَا عَبْلُ لَوْ أَبْصَرْتِنِي فِي حَوْمَتِي", "ajuz": "لَعَلِمْتِ أَنِّي لَا أُبَالِي بِالدَّمِ"},
                # Rich musical Kamil (4 salim مُتَفَاعِلُنْ — Antara)
                {"sadr": "وَلَقَدْ ذَكَرْتُكِ وَالرِّمَاحُ نَوَاهِلٌ", "ajuz": "مِنِّي وَبِيضُ الْهِنْدِ تَقْطُرُ مِنْ دَمِي"},
            ],
        },
    })["result"]["structuredContent"]
    assert rhythm_res["status"] == "ACCEPTED"
    assert rhythm_res["winner"]["candidate_index"] == 2
    assert rhythm_res["winner"]["reward"] > rhythm_res["runner_ups"][0]["reward"]
    assert any("إفراط في الإضمار" in p for p in rhythm_res["runner_ups"][0]["penalties"])

    # 7. Auto-split "sadr ** ajuz" strings + Arabic aliases (الكامل / ضمة / مقطوع) + accurate rare-zihaf diagnosis
    ar_alias = _rpc(srv, "tools/call", {
        "name": "evaluate_candidates",
        "arguments": {
            "target_meter": "الكامل",
            "target_rawi": "د",
            "target_rawi_haraka": "ضمة",
            "required_darb_class": "مقطوع",
            "candidates": [
                "أَنَا فَارِسٌ أَهْوَى الْوَغَى وَأَنَا الَّذِي ** لِي صَارِمٌ يَحْمِي الْحِمَى وَيَذُودُ",
            ],
        },
    })["result"]["structuredContent"]
    assert ar_alias["status"] == "ACCEPTED"
    assert ar_alias["winner"]["darb_class"] == "maqtu"

    # Rare zihaf (waqs أَخُوضُهَا = LHLH) in strict mode must diagnose rare zihaf, NOT false arud/darb mismatch!
    rare_diag = srv.verifier.evaluate_bayt(
        "أَنَا فَارِسٌ أَهْوَى الْوَغَى وَأَنَا الَّذِي",
        "أَخُوضُهَا بِصَوَارِمٍ وَمُهَنَّدُ",
        target_meter="kamil",
        allow_rare_zihafat=False,
    )
    assert not rare_diag.valid
    assert "rare_zihaf_rejected_in_strict_mode" in rare_diag.notes
    assert any("زحاف نادر" in d for d in rare_diag.diagnosis)
    assert not any("خلل في العروض/الضرب" in d for d in rare_diag.diagnosis)

    # 8. Whole-poem batch harvesting (target_count=3): drops cloned candidate 3, skips malformed item,
    #    and includes best_valid_sadrs + closest_failures inside PARTIAL_POEM so LLMs never stall guessing!
    harvest = _rpc(srv, "tools/call", {
        "name": "evaluate_candidates",
        "arguments": {
            "target_meter": "kamil",
            "target_rawi": "م",
            "target_count": 3,
            "is_opening_bayt": False,
            "candidates": [
                "سَيْفِي يُشَقِّقُ هَامَ كُلِّ مُعَانِدٍ ** وَيُصَيِّرُ الْفُرْسَانَ رَهْنَ الْمَأْتَمِ",
                "إِنِّي أَنَا السَّيْفُ الصَّقِيلُ إِذَا سَطَا ** بَلْ أَلْتَقِي فِي الْحَرْبِ غَيْرَ مُذَمَّمِ",
                # Cloned template of candidate 2 -> MUST be dropped!
                "إِنِّي أَنَا النَّصْلُ الصَّقِيلُ إِذَا سَطَا ** بَلْ أَلْتَقِي فِي الْحَرْبِ غَيْرَ مُسَلَّمِ",
                # Failed bayt with valid sadr -> harvested into best_valid_sadrs & closest_failures!
                "وَلَقَدْ ذَكَرْتُكِ وَالرِّمَاحُ نَوَاهِلٌ ** وَبِيضُ الْهِنْدُ تَقْطُرُ مِنْ دَمِي",
                # Malformed item without separator -> gracefully skipped instead of crashing batch!
                "سطر ناقص بدون فاصل",
            ],
        },
    })["result"]["structuredContent"]
    assert harvest["status"] == "PARTIAL_POEM"
    assert harvest["selected_count"] == 2
    assert harvest["remaining_needed"] == 1
    assert harvest["cloned_or_itaa_dropped"] >= 1
    assert len(harvest["selected_poem"]) == 2
    assert len(harvest["best_valid_sadrs"]) >= 1
    assert len(harvest["closest_failures"]) >= 1
    assert len(harvest["skipped_malformed"]) == 1


def test_audit_nahw_sarf_and_list_meters_and_prompts_resources(srv: SaalukArudMCPServer) -> None:
    # Sarf & Nahw catches
    au = _rpc(srv, "tools/call", {
        "name": "audit_nahw_and_sarf",
        "arguments": {
            "sadr": "وَلَنْ يَذْهَبُ الْسَّمَاءِ بِمَكَاسِسِ",
            "ajuz": "وَسَكَنْتُ بَيْتٍهُ فِي الْبَيْتُ",
        },
    })["result"]["structuredContent"]
    assert au["ok"] is False
    assert au["categories"]["diacritics"]
    assert au["categories"]["sarf"]
    assert au["categories"]["nahw"]

    # List all 16 meters & single meter rules
    m_all = _rpc(srv, "tools/call", {"name": "list_meters_and_rules", "arguments": {}})["result"]["structuredContent"]
    assert m_all["count"] == 16
    m_mut = _rpc(srv, "tools/call", {"name": "list_meters_and_rules", "arguments": {"meter": "mutaqarib"}})["result"]["structuredContent"]
    assert m_mut["arabic_name"] == "المتقارب"
    assert m_mut["khalil_circle"] == "دائرة المتفق"

    # Prompts & Resources
    pr = _rpc(srv, "prompts/get", {
        "name": "compose_classical_poem",
        "arguments": {"topic": "الشجاعة", "meter": "kamil", "rawi": "م", "num_bayts": "4", "style": "عنترة بن شداد"},
    })["result"]
    prompt_text = pr["messages"][0]["content"]["text"]
    assert "عنترة" in prompt_text
    assert "target_count" in prompt_text
    assert "11/11" in prompt_text

    res1 = _rpc(srv, "resources/read", {"uri": "arud://meters/all"})["result"]
    assert "tawil" in json.loads(res1["contents"][0]["text"])["meters"]
    res2 = _rpc(srv, "resources/read", {"uri": "arud://rules/nahw-sarf"})["result"]
    res2_txt = res2["contents"][0]["text"]
    assert "sarf_morphology" in json.loads(res2_txt)
    assert "sinad_tawjih" in res2_txt or "أَنْ" in res2_txt


def test_sync_plugin_check_script_passes() -> None:
    """Single-source-of-truth parity & py_compile guard script must always exit 0."""
    script = REPO_ROOT / "scripts" / "sync_plugin.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--check"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"sync_plugin.py --check failed:\n{proc.stdout}\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 4. Security & Protocol Error Handling
# ---------------------------------------------------------------------------

def test_protocol_errors_and_input_caps(srv: SaalukArudMCPServer) -> None:
    assert _rpc(srv, "nonexistent/method")["error"]["code"] == -32601
    assert _rpc(srv, "tools/call", {"name": "no_such_tool"})["error"]["code"] == -32602
    # Oversized hemistich cleanly rejected via isError=True (no crash)
    huge = _rpc(srv, "tools/call", {
        "name": "verify_bayt",
        "arguments": {"sadr": "ب" * 1000, "ajuz": "ت" * 10},
    })["result"]
    assert huge["isError"] is True


# ---------------------------------------------------------------------------
# 5. Live Stdio Subprocess E2E (Package Module + Standalone Plugin Script)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "cmd,use_framing",
    [
        ([sys.executable, "-m", "arabic_poetry.mcp_server"], False),
        ([sys.executable, str(PLUGIN_DIR / "server" / "saaluk_arud_mcp.py")], True),
    ],
)
def test_stdio_subprocess_e2e(cmd: list[str], use_framing: bool) -> None:
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONPATH": str(SRC_DIR)}
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "verify_bayt",
                "arguments": {
                    "sadr": "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ",
                    "ajuz": "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ",
                    "target_meter": "tawil",
                    "target_rawi": "ل",
                },
            },
        },
    ]
    if use_framing:
        raw_in = b""
        for m in msgs:
            b = json.dumps(m, ensure_ascii=False).encode("utf-8")
            raw_in += f"Content-Length: {len(b)}\r\n\r\n".encode("ascii") + b
    else:
        raw_in = ("\n".join(json.dumps(m, ensure_ascii=False) for m in msgs) + "\n").encode("utf-8")

    proc = subprocess.run(cmd, input=raw_in, capture_output=True, timeout=15, env=env, check=True)
    out = proc.stdout

    responses = []
    if use_framing:
        pos = 0
        while pos < len(out):
            hdr_end = out.find(b"\r\n\r\n", pos)
            assert hdr_end != -1
            hdr = out[pos:hdr_end].decode("ascii")
            clen = int(hdr.split(":", 1)[1].strip())
            body = out[hdr_end + 4 : hdr_end + 4 + clen]
            responses.append(json.loads(body.decode("utf-8")))
            pos = hdr_end + 4 + clen
    else:
        for line in out.decode("utf-8").splitlines():
            if line.strip():
                responses.append(json.loads(line))

    assert len(responses) == 2
    assert responses[0]["id"] == 1 and responses[0]["result"]["serverInfo"]["name"] == "saaluk-arud-mcp"
    sc = responses[1]["result"]["structuredContent"]
    assert sc["accepted"] is True
    assert sc["prosody"]["detected_meter"] == "tawil"
    assert sc["nahw_sarf"]["ok"] is True
