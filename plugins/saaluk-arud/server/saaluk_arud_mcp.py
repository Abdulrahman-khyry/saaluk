#!/usr/bin/env python3
"""
Sa'luk Al-Khalil v3 + Classical Arabic Nahw & Sarf MCP Server (zero dependencies).

Speaks standard Model Context Protocol (JSON-RPC 2.0 over stdio; supports both
newline-delimited JSON and Content-Length framing) using ONLY Python 3.10+ stdlib.
Works out of the box with Claude Desktop, Claude Code, Cursor, Antigravity,
Gemini CLI, Windsurf, VS Code, or any MCP-compatible AI agent — no torch, no GPU,
no model weights required.

Run:
    python -m arabic_poetry.mcp_server
    # or: saaluk-arud-mcp
    # or: arabic-poetry mcp
    # or standalone: python mcp_server.py (when placed beside verifier.py & fluency.py)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Support both package import (`arabic_poetry.mcp_server`) and standalone plugin folder execution.
try:
    from .fluency import ArabicFluencyAuditor, FluencyResult, PoemFluencyResult
    from .verifier import (
        ArudVerifier,
        EVAL_METER_RANKING,
        KHALIL_CIRCLES,
        KHALIL_VARIANT_RULES,
        METER_LATTICE_GRAMMAR,
        RARE_ZIHAF_MARKERS,
        TATWEEL_CH,
        _detect_corrupted_diacritics,
        _has_dangling_sadr_end,
        _rawi_matches,
        classify_tafila_zihaf,
        weights_to_khalil_symbols,
    )
except ImportError:
    _HERE = str(Path(__file__).resolve().parent)
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from fluency import ArabicFluencyAuditor, FluencyResult, PoemFluencyResult  # type: ignore[no-redef]
    from verifier import (  # type: ignore[no-redef]
        ArudVerifier,
        EVAL_METER_RANKING,
        KHALIL_CIRCLES,
        KHALIL_VARIANT_RULES,
        METER_LATTICE_GRAMMAR,
        RARE_ZIHAF_MARKERS,
        TATWEEL_CH,
        _detect_corrupted_diacritics,
        _has_dangling_sadr_end,
        _rawi_matches,
        classify_tafila_zihaf,
        weights_to_khalil_symbols,
    )

SERVER_NAME = "saaluk-arud-mcp"
SERVER_VERSION = "2.5.0"
SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")

# Strict defensive caps against accidental/malicious oversized payloads
MAX_HEMISTICH_CHARS = 300
MAX_POEM_BAYTS = 64
MAX_RPC_BYTES = 1_000_000

CLASSICAL_EXAMPLES: Dict[str, Tuple[str, str]] = {
    "tawil": ("قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ", "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ"),
    "madid": ("يَا لَبَكْرٍ أَنْشِرُوا لِي كُلَيْبًا", "يَا لَبَكْرٍ أَيْنَ أَيْنَ الْفِرَارُ"),
    "basit": ("السَّيْفُ أَصْدَقُ أَنْبَاءً مِنَ الْكُتُبِ", "فِي حَدِّهِ الْحَدُّ بَيْنَ الْجِدِّ وَاللَّعِبِ"),
    "wafir": ("أَلَا هُبِّي بِصَحْنِكِ فَاصْبَحِينَا", "وَلَا تُبْقِي خُمُورَ الْأَنْدَرِينَا"),
    "kamil": ("وَلَقَدْ ذَكَرْتُكِ وَالرِّمَاحُ نَوَاهِلٌ", "مِنِّي وَبِيضُ الْهِنْدِ تَقْطُرُ مِنْ دَمِي"),
    "hazaj": ("عَلَى الْأَحْبَابِ لَا بُدَّ", "مِنَ التَّسْلِيمِ وَالْبِرِّ"),
    "rajaz": ("قَالَ مُحَمَّدٌ هُوَ ابْنُ مَالِكِ", "أَحْمَدُ رَبِّي اللَّهَ خَيْرَ مَالِكِ"),
    "ramal": ("جَادَكَ الْغَيْثُ إِذَا الْغَيْثُ هَمَى", "يَا زَمَانَ الْوَصْلِ بِالْأَنْدَلُسِ"),
    "sari": ("هَاجَ الْهَوَى رَسْمٌ بِذَاتِ الْغَضَا", "مُخْلَوْلِقٌ مُسْتَعْجِمٌ مُحْوِلُ"),
    "munsarih": ("صَبْرًا جَمِيلًا فَكُلُّ ذِي أَمَلٍ", "يَوْمًا سَيَلْقَى مَا كَانَ يَنْتَظِرُ"),
    "khafif": ("صُنْتُ نَفْسِي عَمَّا يُدَنِّسُ نَفْسِي", "وَتَرَفَّعْتُ عَنْ جَدَا كُلِّ جِبْسِ"),
    "mudari": ("دَعَانِي إِلَى سُعَادَا", "دَوَاعِي هَوَى سُعَادَا"),
    "muqtadab": ("أَقْبَلَتْ فَلَاحَ لَهَا", "عَارِضَانِ كَالسَّبَجِ"),
    "mujtath": ("الْبَطْنُ مِنْهَا خَمِيصٌ", "وَالْوَجْهُ مِثْلُ الْهِلَالِ"),
    "mutaqarib": ("إِذَا الشَّعْبُ يَوْمًا أَرَادَ الْحَيَاةَ", "فَلَا بُدَّ أَنْ يَسْتَجِيبَ الْقَدَرْ"),
    "mutadarak": ("يَا لَيْلُ الصَّبُّ مَتَى غَدُهُ", "أَقِيَامُ السَّاعَةِ مَوْعِدُهُ"),
}


def _clean_hemistich(val: Any, field_name: str) -> str:
    if not isinstance(val, str):
        raise ValueError(f"Parameter '{field_name}' must be a string.")
    text = val.strip()
    if not text:
        raise ValueError(f"Parameter '{field_name}' cannot be empty.")
    if len(text) > MAX_HEMISTICH_CHARS:
        raise ValueError(f"Parameter '{field_name}' exceeds {MAX_HEMISTICH_CHARS} characters.")
    return text


def _clean_meter(val: Any) -> Optional[str]:
    if val is None or val == "" or str(val).strip().lower() == "auto":
        return None
    m = str(val).strip().lower()
    if m not in METER_LATTICE_GRAMMAR:
        raise ValueError(
            f"Unknown meter {val!r}. Supported 16 Khalil meters: {', '.join(EVAL_METER_RANKING)}"
        )
    return m


def _parse_mode_rare(val: Any, default_rare: bool = True) -> bool:
    if val is None or val == "":
        return default_rare
    s = str(val).strip().lower()
    if s in ("classical", "full", "khalil"):
        return True
    if s in ("strict", "generation", "clean"):
        return False
    raise ValueError("Parameter 'mode' must be 'classical' or 'strict'.")


def _parse_bayts_input(args: Dict[str, Any]) -> List[Tuple[str, str]]:
    bayts_raw = args.get("bayts")
    poem_text = args.get("poem_text")
    parsed: List[Tuple[str, str]] = []

    if bayts_raw is not None:
        if not isinstance(bayts_raw, list) or not bayts_raw:
            raise ValueError("Parameter 'bayts' must be a non-empty list of {sadr, ajuz} objects.")
        if len(bayts_raw) > MAX_POEM_BAYTS:
            raise ValueError(f"Poem exceeds maximum supported length of {MAX_POEM_BAYTS} bayts.")
        for idx, item in enumerate(bayts_raw, start=1):
            if isinstance(item, dict):
                s = _clean_hemistich(item.get("sadr", ""), f"bayts[{idx}].sadr")
                a = _clean_hemistich(item.get("ajuz", ""), f"bayts[{idx}].ajuz")
                parsed.append((s, a))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                s = _clean_hemistich(item[0], f"bayts[{idx}][0]")
                a = _clean_hemistich(item[1], f"bayts[{idx}][1]")
                parsed.append((s, a))
            else:
                raise ValueError(f"bayts[{idx}] must be an object {{'sadr': ..., 'ajuz': ...}}.")
        return parsed

    if isinstance(poem_text, str) and poem_text.strip():
        if len(poem_text) > MAX_HEMISTICH_CHARS * 2 * MAX_POEM_BAYTS:
            raise ValueError("Parameter 'poem_text' exceeds maximum allowed length.")
        for idx, raw_line in enumerate(poem_text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = re.split(r"\s{2,}|\s*(?:\*|\||//|\t)\s*", line, maxsplit=1)
            if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
                raise ValueError(
                    f"Line {idx} lacks a hemistich separator (use two spaces, '*', '|', or '//')."
                )
            parsed.append((
                _clean_hemistich(parts[0], f"line[{idx}].sadr"),
                _clean_hemistich(parts[1], f"line[{idx}].ajuz"),
            ))
            if len(parsed) > MAX_POEM_BAYTS:
                raise ValueError(f"Poem exceeds maximum supported length of {MAX_POEM_BAYTS} bayts.")
        if not parsed:
            raise ValueError("No valid verses found in 'poem_text'.")
        return parsed

    raise ValueError("Provide either 'bayts' (list of {sadr, ajuz}) or 'poem_text'.")


def _fluency_to_dict(fr: FluencyResult) -> Dict[str, Any]:
    return {
        "ok": fr.ok,
        "score": fr.score,
        "penalty": fr.penalty,
        "hard_errors": fr.hard_errors,
        "soft_warnings": fr.soft_warnings,
        "categories": fr.categories,
        "stopword_ratio": fr.stopword_ratio,
        "unique_content_ratio": fr.unique_content_ratio,
    }


def _poem_fluency_to_dict(pf: PoemFluencyResult) -> Dict[str, Any]:
    return {
        "ok": pf.ok,
        "score": pf.score,
        "valid_bayts": pf.valid_bayts,
        "num_bayts": pf.num_bayts,
        "hard_errors": pf.hard_errors,
        "soft_warnings": pf.soft_warnings,
    }


class SaalukArudMCPServer:
    """Pure-Python deterministic MCP engine for Al-Khalil v3 Prosody + Nahw & Sarf."""

    def __init__(self) -> None:
        self.verifier = ArudVerifier()
        self.auditor = ArabicFluencyAuditor()

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------

    def tool_verify_bayt(self, args: Dict[str, Any]) -> Dict[str, Any]:
        sadr = _clean_hemistich(args.get("sadr"), "sadr")
        ajuz = _clean_hemistich(args.get("ajuz"), "ajuz")
        target_meter = _clean_meter(args.get("target_meter"))
        target_rawi = str(args.get("target_rawi")).strip() if args.get("target_rawi") else None
        allow_rare = _parse_mode_rare(args.get("mode"), default_rare=True)
        allow_tasri = bool(args.get("allow_tasri", True))
        allow_kharm = bool(args.get("allow_kharm", False))
        check_nahw = bool(args.get("check_nahw", True))

        r = self.verifier.evaluate_bayt(
            sadr,
            ajuz,
            target_meter=target_meter,
            strict_arud=True,
            allow_tasri=allow_tasri,
            allow_kharm=allow_kharm,
            allow_rare_zihafat=allow_rare,
        )
        fr = self.auditor.audit_bayt(sadr, ajuz) if check_nahw else None
        rawi_ok = _rawi_matches(r.rawi, target_rawi)
        nahw_ok = True if fr is None else fr.ok
        accepted = bool(r.valid and rawi_ok and nahw_ok)

        return {
            "accepted": accepted,
            "mode": "classical" if allow_rare else "strict",
            "target_meter": target_meter,
            "target_rawi": target_rawi,
            "rawi_matches": rawi_ok,
            "prosody": {
                "valid": r.valid,
                "detected_meter": r.detected_meter,
                "detected_meter_ar": r.detected_meter_ar,
                "khalil_circle": r.khalil_circle,
                "variant": r.variant,
                "arud_tafila": r.arud_tafila,
                "darb_tafila": r.darb_tafila,
                "darb_class": r.darb_class,
                "is_tasri": r.is_tasri,
                "prosody_score": r.prosody_score,
                "vocalization_ratio": r.vocalization_ratio,
                "sadr_tafail": r.sadr_tafail,
                "sadr_zihafat": r.sadr_zihafat,
                "ajuz_tafail": r.ajuz_tafail,
                "ajuz_zihafat": r.ajuz_zihafat,
                "sadr_arud_writing": r.sadr_arud_writing,
                "ajuz_arud_writing": r.ajuz_arud_writing,
                "sadr_symbols": r.sadr_symbols,
                "ajuz_symbols": r.ajuz_symbols,
                "sadr_weights": r.sadr_weights,
                "ajuz_weights": r.ajuz_weights,
                "qafiya": r.qafiya_info,
                "all_matched_meters": r.all_matched_meters,
                "closest_meter": r.closest_meter,
                "min_edit_distance": r.min_edit_distance,
                "diagnosis": r.diagnosis,
                "notes": r.notes,
            },
            "nahw_sarf": _fluency_to_dict(fr) if fr is not None else None,
        }

    def tool_verify_poem(self, args: Dict[str, Any]) -> Dict[str, Any]:
        bayts = _parse_bayts_input(args)
        target_meter = _clean_meter(args.get("target_meter"))
        target_rawi = str(args.get("target_rawi")).strip() if args.get("target_rawi") else None
        allow_rare = _parse_mode_rare(args.get("mode"), default_rare=True)
        allow_internal_tasri = bool(args.get("allow_internal_tasri", False))
        check_nahw = bool(args.get("check_nahw", True))

        pr = self.verifier.evaluate_poem(
            bayts,
            target_meter=target_meter,
            target_rawi=target_rawi,
            strict_arud=True,
            allow_internal_tasri=allow_internal_tasri,
            allow_rare_zihafat=allow_rare,
        )
        pf = self.auditor.audit_poem(bayts) if check_nahw else None
        nahw_ok = True if pf is None else pf.ok
        accepted = bool(pr.valid and nahw_ok)

        gates = {
            "meter_unity": pr.meter_consistent,
            "darb_unity": pr.darb_consistent,
            "rawi_unity": pr.rawi_consistent,
            "no_iqwaa": not pr.iqwaa_detected,
            "no_sinad_ridf": not pr.sinad_ridf_detected,
            "no_sinad_tasis": not pr.sinad_tasis_detected,
            "no_itaa": not pr.itaa_detected,
            "ha_wasl_unity": pr.ha_wasl_consistent,
            "nahw_sarf_integrity": nahw_ok,
        }

        per_bayt = []
        failing_indices = []
        for idx, br in enumerate(pr.bayt_results, start=1):
            bfr = pf.bayt_results[idx - 1] if pf is not None else None
            b_ok = bool(br.valid and (bfr is None or bfr.ok))
            if not b_ok:
                failing_indices.append(idx)
            per_bayt.append({
                "index": idx,
                "sadr": bayts[idx - 1][0],
                "ajuz": bayts[idx - 1][1],
                "prosody_valid": br.valid,
                "nahw_sarf_ok": True if bfr is None else bfr.ok,
                "arud_tafila": br.arud_tafila,
                "darb_tafila": br.darb_tafila,
                "darb_class": br.darb_class,
                "rawi": br.rawi,
                "rawi_haraka": br.rawi_haraka,
                "sadr_tafail": br.sadr_tafail,
                "ajuz_tafail": br.ajuz_tafail,
                "diagnosis": br.diagnosis,
                "nahw_sarf_errors": [] if bfr is None else bfr.hard_errors,
                "style_warnings": [] if bfr is None else bfr.soft_warnings,
            })

        return {
            "accepted": accepted,
            "mode": "classical" if allow_rare else "strict",
            "meter": pr.meter,
            "meter_ar": pr.meter_ar,
            "khalil_circle": pr.khalil_circle,
            "variant": pr.variant,
            "darb_tafila": pr.darb_tafila,
            "darb_class": pr.darb_class,
            "qafiya": pr.qafiya_info,
            "num_bayts": pr.num_bayts,
            "valid_prosody_bayts": pr.valid_bayts,
            "valid_nahw_sarf_bayts": pf.valid_bayts if pf is not None else pr.num_bayts,
            "gates_passed": sum(1 for v in gates.values() if v),
            "gates_total": len(gates),
            "gates": gates,
            "failing_bayt_indices": failing_indices,
            "prosody_errors": pr.errors,
            "nahw_sarf": _poem_fluency_to_dict(pf) if pf is not None else None,
            "bayts": per_bayt,
        }

    def tool_scan_hemistich(self, args: Dict[str, Any]) -> Dict[str, Any]:
        text = _clean_hemistich(args.get("text"), "text")
        target_meter = _clean_meter(args.get("target_meter"))
        role = str(args.get("role", "sadr")).strip().lower()
        if role not in ("sadr", "ajuz", "any"):
            raise ValueError("Parameter 'role' must be 'sadr', 'ajuz', or 'any'.")
        allow_tasri = bool(args.get("allow_tasri", False))
        allow_rare = _parse_mode_rare(args.get("mode"), default_rare=False)

        is_tadwir = (
            text.rstrip().endswith(TATWEEL_CH) if role == "sadr" else text.lstrip().startswith(TATWEEL_CH)
        )
        corrupt_err = _detect_corrupted_diacritics(text)
        dangling_sadr = (role == "sadr" and not is_tadwir and _has_dangling_sadr_end(text))

        weights_list = self.verifier.syllabify_arabic_line(text, lengthen_final=not (role == "sadr" and is_tadwir))
        primary_w = weights_list[0] if weights_list else ""
        slash_sym, rhythm_sym = weights_to_khalil_symbols(primary_w)
        arud_writing = self.verifier.to_arud_writing(text, lengthen_final=not (role == "sadr" and is_tadwir))

        meters_to_check = [target_meter] if target_meter else list(EVAL_METER_RANKING)
        matches = []
        if not corrupt_err and not dangling_sadr:
            for m in meters_to_check:
                rules = KHALIL_VARIANT_RULES.get(m, [])
                for w in weights_list:
                    for v_idx, names, pats in self.verifier._parse_all_variant_matches(w, m):
                        if not allow_rare and self.verifier._has_rare_zihaf(names):
                            continue
                        if names and "ثلم" in names[0]:
                            continue
                        rule = rules[v_idx] if v_idx < len(rules) else None
                        end_pat = pats[-1]
                        if role == "sadr" and rule is not None:
                            if end_pat not in rule.valid_aruds and not (allow_tasri and end_pat in rule.valid_darbs):
                                continue
                        elif role == "ajuz" and rule is not None:
                            if end_pat not in rule.valid_darbs:
                                continue
                        matches.append({
                            "meter": m,
                            "meter_ar": METER_LATTICE_GRAMMAR[m][0],
                            "variant": rule.name if rule else "tam",
                            "weights": w,
                            "tafail": names,
                            "zihafat": [
                                classify_tafila_zihaf(t, m, is_end=(i == len(names) - 1))
                                for i, t in enumerate(names)
                            ],
                            "end_pattern": end_pat,
                            "darb_class": rule.darb_classes.get(end_pat) if rule else None,
                        })
                        break
                    if any(x["meter"] == m for x in matches):
                        break

        hard_errs, soft_warns = self.auditor.audit_hemistich(text, is_ajuz=(role == "ajuz"), is_tadwir=is_tadwir)
        rawi, haraka, ridf = self.verifier.analyze_qafiya(text)
        diag = None
        if corrupt_err:
            diag = f"تشكيل فاسد/مستحيل ({corrupt_err})."
        elif dangling_sadr:
            diag = "بتر أداة التعريف أو حرف متصل في نهاية الصدر بدون تدوير."
        elif target_meter and not matches:
            diag = self.verifier._diagnose_hemistich_break(
                primary_w,
                target_meter,
                "الصدر" if role == "sadr" else "العجز",
                role="arud" if role == "sadr" else "any",
            )

        return {
            "valid": bool(matches) and not hard_errs,
            "prosody_valid": bool(matches),
            "nahw_sarf_ok": not hard_errs,
            "role": role,
            "target_meter": target_meter,
            "arud_writing": arud_writing,
            "primary_weights": primary_w,
            "symbols": f"{slash_sym}  ({rhythm_sym})" if primary_w else "",
            "matches": matches,
            "qafiya": {"rawi": rawi, "haraka": haraka, "ridf": ridf},
            "diagnosis": diag,
            "nahw_sarf_errors": hard_errs,
            "style_warnings": soft_warns,
        }

    def tool_diagnose_and_guide_repair(self, args: Dict[str, Any]) -> Dict[str, Any]:
        sadr = _clean_hemistich(args.get("sadr"), "sadr")
        ajuz = _clean_hemistich(args.get("ajuz"), "ajuz")
        target_meter = _clean_meter(args.get("target_meter"))
        if not target_meter:
            raise ValueError("Parameter 'target_meter' is required for targeted repair guidance.")
        target_rawi = str(args.get("target_rawi")).strip() if args.get("target_rawi") else None
        is_opening = bool(args.get("is_opening_bayt", True))
        req_darb = str(args.get("required_darb_class")).strip() if args.get("required_darb_class") else None
        req_haraka = str(args.get("required_rawi_haraka")).strip() if args.get("required_rawi_haraka") else None
        raw_req_ridf = args.get("required_ridf")
        has_req_ridf = raw_req_ridf is not None
        norm_req_ridf: Optional[str] = None
        if has_req_ridf:
            rv = str(raw_req_ridf).strip().lower()
            if rv in ("", "none", "null", "لا يوجد"):
                norm_req_ridf = None
            elif rv in ("alif", "waw_ya"):
                norm_req_ridf = rv
            else:
                raise ValueError("Parameter 'required_ridf' must be 'alif', 'waw_ya', or ''/'none'.")
        allow_rare = _parse_mode_rare(args.get("mode"), default_rare=False)

        r = self.verifier.evaluate_bayt(
            sadr,
            ajuz,
            target_meter=target_meter,
            strict_arud=True,
            allow_tasri=is_opening,
            allow_rare_zihafat=allow_rare,
        )
        fr = self.auditor.audit_bayt(sadr, ajuz)
        s_scan = self.tool_scan_hemistich({
            "text": sadr,
            "target_meter": target_meter,
            "role": "sadr",
            "allow_tasri": is_opening,
            "mode": "classical" if allow_rare else "strict",
        })
        a_scan = self.tool_scan_hemistich({
            "text": ajuz,
            "target_meter": target_meter,
            "role": "ajuz",
            "allow_tasri": False,
            "mode": "classical" if allow_rare else "strict",
        })

        s_tafail = r.sadr_tafail or (s_scan["matches"][0]["tafail"] if s_scan["matches"] else [])
        a_tafail = r.ajuz_tafail or (a_scan["matches"][0]["tafail"] if a_scan["matches"] else [])
        actual_darb_class = r.darb_class or (a_scan["matches"][0]["darb_class"] if a_scan["matches"] else None)
        actual_darb_tafila = r.darb_tafila or (a_tafail[-1] if a_tafail else None)

        instructions: List[str] = []
        if not s_scan["prosody_valid"]:
            instructions.append(
                f"أصلِح وزن الصدر: {s_scan['diagnosis'] or 'الوزن لا يطابق أعاريض البحر.'} "
                f"(وزن الصدر الحالي: {s_scan['primary_weights']})."
            )
        if s_scan["nahw_sarf_errors"]:
            instructions.append("أصلِح أخطاء النحو/الصرف/التشكيل في الصدر: " + "؛ ".join(s_scan["nahw_sarf_errors"]))

        if not a_scan["prosody_valid"]:
            instructions.append(
                f"أصلِح وزن العجز: {a_scan['diagnosis'] or 'الوزن لا يطابق أضرب البحر.'} "
                f"(وزن العجز الحالي: {a_scan['primary_weights']})."
            )
        if a_scan["nahw_sarf_errors"]:
            instructions.append("أصلِح أخطاء النحو/الصرف/التشكيل في العجز: " + "؛ ".join(a_scan["nahw_sarf_errors"]))

        pair_mismatch_only = bool(s_scan["prosody_valid"] and a_scan["prosody_valid"] and not r.valid)
        if pair_mismatch_only:
            instructions.append(
                "الشطران صحيحان منفردين لكن اقتران العروض بالضرب أو التام/المجزوء غير متوافق: "
                + ("؛ ".join(r.diagnosis) if r.diagnosis else "تأكد من توافق العروض والضرب وعدم خلط التام بالمجزوء.")
            )

        if target_rawi and not _rawi_matches(r.rawi, target_rawi):
            instructions.append(
                f"صحّح القافية في آخر العجز: الروي الحالي ({r.rawi or '—'}) والمطلوب ({target_rawi})."
            )
        if req_haraka and r.rawi_haraka != req_haraka:
            instructions.append(
                f"صحّح حركة الروي (منعاً للإقواء): الحركة الحالية ({r.rawi_haraka}) والمطلوبة ({req_haraka})."
            )
        if req_darb and actual_darb_class is not None and actual_darb_class != req_darb:
            instructions.append(
                f"وحّد الضرب في القصيدة: الضرب الحالي ({actual_darb_tafila}/{actual_darb_class}) والمطلوب ({req_darb})."
            )
        if has_req_ridf and r.ridf != norm_req_ridf:
            instructions.append(
                f"وحّد الردف (منعاً لسناد الردف): الردف الحالي ({r.ridf or 'لا يوجد'}) والمطلوب ({norm_req_ridf or 'لا يوجد'})."
            )
        if r.vocalization_ratio < 0.7:
            instructions.append(
                f"ارفع نسبة التشكيل الكامل (الحالية {int(r.vocalization_ratio * 100)}%) لضمان دقة التقطيع."
            )

        needs_sadr = (not s_scan["prosody_valid"]) or bool(s_scan["nahw_sarf_errors"])
        needs_ajuz = (
            (not a_scan["prosody_valid"])
            or bool(a_scan["nahw_sarf_errors"])
            or (target_rawi is not None and not _rawi_matches(r.rawi, target_rawi))
            or (req_haraka is not None and r.rawi_haraka != req_haraka)
            or (req_darb is not None and actual_darb_class != req_darb)
            or (has_req_ridf and r.ridf != norm_req_ridf)
        )
        fully_valid = (
            r.valid
            and fr.ok
            and (target_rawi is None or _rawi_matches(r.rawi, target_rawi))
            and (req_haraka is None or r.rawi_haraka == req_haraka)
            and (req_darb is None or r.darb_class == req_darb)
            and (not has_req_ridf or r.ridf == norm_req_ridf)
        )

        if needs_sadr:
            sadr_action = "rewrite_sadr"
        elif pair_mismatch_only:
            sadr_action = "keep_if_pair_matches"
        else:
            sadr_action = "keep"

        if needs_ajuz:
            ajuz_action = "rewrite_ajuz"
        elif pair_mismatch_only:
            ajuz_action = "rewrite_ajuz"
        else:
            ajuz_action = "keep"

        return {
            "ready": fully_valid,
            "sadr_action": sadr_action,
            "ajuz_action": ajuz_action,
            "meter": target_meter,
            "meter_ar": METER_LATTICE_GRAMMAR[target_meter][0],
            "meter_rules": self._meter_rule_card(target_meter),
            "sadr_analysis": {
                "arud_writing": r.sadr_arud_writing,
                "weights": r.sadr_weights,
                "symbols": r.sadr_symbols,
                "tafail": s_tafail,
                "valid_alone": s_scan["prosody_valid"],
                "nahw_sarf_errors": s_scan["nahw_sarf_errors"],
            },
            "ajuz_analysis": {
                "arud_writing": r.ajuz_arud_writing,
                "weights": r.ajuz_weights,
                "symbols": r.ajuz_symbols,
                "tafail": a_tafail,
                "valid_alone": a_scan["prosody_valid"],
                "qafiya": r.qafiya_info,
                "nahw_sarf_errors": a_scan["nahw_sarf_errors"],
            },
            "prosody_diagnosis": r.diagnosis,
            "nahw_sarf_categories": fr.categories,
            "repair_instructions": instructions or ["البيت سليم عروضياً ونحوياً وصرفياً بالكامل — لا يحتاج تعديلاً."],
        }

    def tool_audit_nahw_and_sarf(self, args: Dict[str, Any]) -> Dict[str, Any]:
        if args.get("bayts") is not None or args.get("poem_text"):
            bayts = _parse_bayts_input(args)
            pf = self.auditor.audit_poem(bayts)
            return {
                "scope": "poem",
                **_poem_fluency_to_dict(pf),
                "per_bayt": [_fluency_to_dict(r) for r in pf.bayt_results],
            }
        if args.get("sadr") and args.get("ajuz"):
            s = _clean_hemistich(args.get("sadr"), "sadr")
            a = _clean_hemistich(args.get("ajuz"), "ajuz")
            return {"scope": "bayt", **_fluency_to_dict(self.auditor.audit_bayt(s, a))}
        if args.get("text"):
            t = _clean_hemistich(args.get("text"), "text")
            is_ajuz = bool(args.get("is_ajuz", False))
            hard, soft = self.auditor.audit_hemistich(t, is_ajuz=is_ajuz)
            return {
                "scope": "hemistich",
                "ok": len(hard) == 0,
                "hard_errors": hard,
                "soft_warnings": soft,
            }
        raise ValueError("Provide 'sadr'+'ajuz', 'text', or 'bayts'/'poem_text'.")

    def _meter_rule_card(self, meter: str) -> Dict[str, Any]:
        ar_name, variants = METER_LATTICE_GRAMMAR[meter]
        rules = KHALIL_VARIANT_RULES.get(meter, [])
        var_cards = []
        for idx, feet in enumerate(variants):
            rule = rules[idx] if idx < len(rules) else None
            hashw = [
                [
                    {"pattern": p, "tafila": n, "rare": any(mk in n for mk in RARE_ZIHAF_MARKERS) or "ثلم" in n}
                    for p, n in f.items()
                ]
                for f in feet[:-1]
            ]
            end_spec = feet[-1]
            var_cards.append({
                "variant": rule.name if rule else f"v{idx}",
                "feet_per_hemistich": len(feet),
                "hashw_feet": hashw,
                "strict_arud_to_darbs": {
                    f"{ar_p} ({end_spec.get(ar_p, ar_p)})": sorted(
                        f"{dp} ({end_spec.get(dp, dp)}:{rule.darb_classes.get(dp, '')})"
                        for dp in dset
                    )
                    for ar_p, dset in (rule.arud_to_darbs.items() if rule else [])
                },
                "classical_extra_pairs": {
                    f"{ar_p} ({end_spec.get(ar_p, ar_p)})": sorted(
                        f"{dp} ({end_spec.get(dp, dp)})" for dp in dset
                    )
                    for ar_p, dset in (rule.classical_extra_arud_to_darbs.items() if rule else [])
                },
                "darb_classes": dict(rule.darb_classes) if rule else {},
            })
        ex = CLASSICAL_EXAMPLES.get(meter)
        return {
            "meter": meter,
            "arabic_name": ar_name,
            "khalil_circle": KHALIL_CIRCLES.get(meter, ""),
            "variants": var_cards,
            "example": {"sadr": ex[0], "ajuz": ex[1]} if ex else None,
        }

    def tool_list_meters_and_rules(self, args: Dict[str, Any]) -> Dict[str, Any]:
        meter = _clean_meter(args.get("meter"))
        if meter:
            return self._meter_rule_card(meter)
        return {
            "count": len(EVAL_METER_RANKING),
            "meters": [
                {
                    "meter": m,
                    "arabic_name": METER_LATTICE_GRAMMAR[m][0],
                    "khalil_circle": KHALIL_CIRCLES.get(m, ""),
                    "variants": [r.name for r in KHALIL_VARIANT_RULES.get(m, [])],
                    "example": CLASSICAL_EXAMPLES.get(m),
                }
                for m in EVAL_METER_RANKING
            ],
        }

    # ------------------------------------------------------------------
    # MCP Schemas (Tools, Prompts, Resources)
    # ------------------------------------------------------------------

    def list_tools(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "verify_bayt",
                "description": (
                    "Verify a single fully vocalized Arabic verse (sadr + ajuz) using Al-Khalil v3 "
                    "(all 16 meters, strict arud/darb rules, zihafat/ilal, 8-field Qafiya anatomy, "
                    "Arud writing, pinpoint break diagnosis) AND the Classical Arabic Nahw, Sarf & "
                    "diacritics auditor."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "sadr": {"type": "string", "description": "First hemistich (الصدر), fully vocalized."},
                        "ajuz": {"type": "string", "description": "Second hemistich (العجز), fully vocalized."},
                        "target_meter": {"type": "string", "description": "Optional target meter key (e.g. 'tawil', 'kamil', 'basit', 'wafir') or 'auto'."},
                        "target_rawi": {"type": "string", "description": "Optional expected rawi consonant (e.g. 'م', 'ب', 'ل')."},
                        "mode": {"type": "string", "enum": ["classical", "strict"], "default": "classical", "description": "'classical' allows rare Khalil zihafat; 'strict' enforces clean mainstream feet."},
                        "allow_tasri": {"type": "boolean", "default": True, "description": "Allow Tasri' (opening bayt matching rhyme + meter ending). Set false for bayts 2..N."},
                        "allow_kharm": {"type": "boolean", "default": False, "description": "Allow archaic opening thalm/kharm in Tawil/Mutaqarib."},
                        "check_nahw": {"type": "boolean", "default": True, "description": "Also run Classical Arabic Nahw, Sarf & diacritic integrity checks."},
                    },
                    "required": ["sadr", "ajuz"],
                },
            },
            {
                "name": "verify_poem",
                "description": (
                    "Verify an entire multi-bayt classical Arabic poem across all 9 Al-Khalil + Nahw/Sarf gates: "
                    "meter/variant unity, darb-class unity, rawi unity, no iqwaa, no sinad al-ridf, no sinad al-tasis, "
                    "no itaa, ha-wasl unity, and Nahw/Sarf/diacritics integrity."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "bayts": {
                            "type": "array",
                            "description": "List of {sadr, ajuz} objects (alternative to poem_text).",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "sadr": {"type": "string"},
                                    "ajuz": {"type": "string"},
                                },
                                "required": ["sadr", "ajuz"],
                            },
                        },
                        "poem_text": {
                            "type": "string",
                            "description": "Multiline poem where each line separates sadr and ajuz by two spaces, '*', '|', or '//'.",
                        },
                        "target_meter": {"type": "string", "description": "Optional target meter key or 'auto'."},
                        "target_rawi": {"type": "string", "description": "Optional expected rawi consonant."},
                        "mode": {"type": "string", "enum": ["classical", "strict"], "default": "classical"},
                        "allow_internal_tasri": {"type": "boolean", "default": False},
                        "check_nahw": {"type": "boolean", "default": True},
                    },
                },
            },
            {
                "name": "scan_hemistich",
                "description": (
                    "Scan a single vocalized Arabic hemistich (sadr or ajuz) into phonological syllable weights (L/H/S), "
                    "Arud writing, Khalil symbols, matching meters/tafail, and Nahw/Sarf checks. Ideal for checking a "
                    "sadr BEFORE composing its ajuz."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "Vocalized Arabic hemistich."},
                        "target_meter": {"type": "string", "description": "Optional target meter key."},
                        "role": {"type": "string", "enum": ["sadr", "ajuz", "any"], "default": "sadr"},
                        "allow_tasri": {"type": "boolean", "default": False},
                        "mode": {"type": "string", "enum": ["strict", "classical"], "default": "strict"},
                    },
                    "required": ["text"],
                },
            },
            {
                "name": "diagnose_and_guide_repair",
                "description": (
                    "Diagnose a broken or draft Arabic verse against a target meter/rawi/poem constraints and return "
                    "a surgical, foot-by-foot repair blueprint (which hemistich to keep vs rewrite, exact broken foot #, "
                    "expected Khalil patterns, and Nahw/Sarf fixes)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "sadr": {"type": "string"},
                        "ajuz": {"type": "string"},
                        "target_meter": {"type": "string", "description": "Target meter key (e.g. 'kamil', 'tawil')."},
                        "target_rawi": {"type": "string", "description": "Optional expected rawi consonant."},
                        "is_opening_bayt": {"type": "boolean", "default": True},
                        "required_darb_class": {"type": "string", "description": "Optional darb class locked by bayt 1 (e.g. 'sahih', 'maqbud', 'maqtu')."},
                        "required_rawi_haraka": {"type": "string", "description": "Optional rawi vowel locked by bayt 1 ('fatha'|'damma'|'kasra'|'sukun')."},
                        "required_ridf": {"type": "string", "description": "Optional ridf locked by bayt 1 ('alif'|'waw_ya'|'')."},
                        "mode": {"type": "string", "enum": ["strict", "classical"], "default": "strict"},
                    },
                    "required": ["sadr", "ajuz", "target_meter"],
                },
            },
            {
                "name": "audit_nahw_and_sarf",
                "description": (
                    "Run the high-precision Classical Arabic Nahw, Sarf (morphology), and diacritic integrity auditor "
                    "on a verse (sadr+ajuz), single hemistich (text), or full poem (bayts/poem_text). Catches corrupted "
                    "diacritics, solar lam errors, non-final tanwin, al+tanwin, genitive case after prepositions, "
                    "indicative verbs after lam/lan, nominative nouns after inna/ka'anna/lakinna, demonstrative gender "
                    "mismatch, and invented unassimilated kasra rhymes."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "sadr": {"type": "string"},
                        "ajuz": {"type": "string"},
                        "text": {"type": "string"},
                        "is_ajuz": {"type": "boolean", "default": False},
                        "bayts": {"type": "array", "items": {"type": "object", "properties": {"sadr": {"type": "string"}, "ajuz": {"type": "string"}}, "required": ["sadr", "ajuz"]}},
                        "poem_text": {"type": "string"},
                    },
                },
            },
            {
                "name": "list_meters_and_rules",
                "description": (
                    "List all 16 classical Khalil meters (with Arabic names and the 5 Khalil circles) or inspect the "
                    "full foot grammar, valid (arud, darb) pairs, darb classes, and classical example for one meter."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "meter": {"type": "string", "description": "Optional meter key (e.g. 'tawil', 'kamil'). Omit to list all 16 meters."},
                    },
                },
            },
        ]

    def list_prompts(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "compose_classical_poem",
                "description": "Guided workflow to compose a 100% Khalil-verified, Nahw/Sarf-clean classical Arabic poem on any topic and poetic style.",
                "arguments": [
                    {"name": "topic", "description": "Poem subject (e.g. الشجاعة، الحكمة، الرثاء)", "required": True},
                    {"name": "meter", "description": "Meter key (e.g. kamil, tawil, basit, wafir)", "required": False},
                    {"name": "rawi", "description": "Rawi consonant (e.g. م, ل, ب, ر)", "required": False},
                    {"name": "num_bayts", "description": "Number of verses (default 4)", "required": False},
                    {"name": "style", "description": "Optional poet style (e.g. عنترة بن شداد، المتنبي)", "required": False},
                ],
            },
            {
                "name": "repair_broken_verse",
                "description": "Diagnose and surgically repair a broken Arabic verse while preserving its original meaning.",
                "arguments": [
                    {"name": "sadr", "description": "Draft first hemistich", "required": True},
                    {"name": "ajuz", "description": "Draft second hemistich", "required": True},
                    {"name": "target_meter", "description": "Target meter key", "required": True},
                    {"name": "target_rawi", "description": "Optional target rawi letter", "required": False},
                ],
            },
        ]

    def get_prompt(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if name == "compose_classical_poem":
            topic = str(arguments.get("topic") or "الشجاعة والفخر")
            meter = str(arguments.get("meter") or "kamil")
            rawi = str(arguments.get("rawi") or "م")
            num_bayts = str(arguments.get("num_bayts") or "4")
            style = str(arguments.get("style") or "فصيح كلاسيكي رصين")
            text = (
                f"اكتب قصيدة عربية فصيحة مشكولة بالكامل ({num_bayts} أبيات) عن «{topic}» "
                f"بأسلوب «{style}» على بحر `{meter}` وروي `{rawi}`.\n\n"
                "التزم بهذه الخطوات الحتمية باستخدام أدوات `saaluk-arud-mcp`:\n"
                f"1. استدعِ `list_meters_and_rules(meter='{meter}')` لمعرفة التفاعيل والأعاريض والأضرب القياسية.\n"
                "2. لكل بيت، اكتب الصدر مشكولاً بالكامل وافحصه أولاً بـ `scan_hemistich(role='sadr', mode='strict')`.\n"
                "3. أكمِل العجز وافحص البيت الكامل بـ `verify_bayt(mode='strict', check_nahw=True, allow_tasri=(bayt==1))`.\n"
                "4. إذا فشل أي بيت عروضياً أو نحوياً أو صرفياً، استدعِ `diagnose_and_guide_repair` وأصلِح الشطر/التفعيلة المكسورة فقط ثم أعد الفحص حتى يصبح `accepted=true`.\n"
                "5. بعد إتمام جميع الأبيات، استدعِ `verify_poem(mode='strict', check_nahw=True)` وتأكد من نجاح **9/9 بوابات** (وحدة البحر، توحيد الضرب، وحدة الروي، منع الإقواء، سناد الردف، سناد التأسيس، الإيطاء، هاء الوصل، والسلامة النحوية والصرفية) قبل عرض القصيدة للمستخدم."
            )
            return {
                "description": f"Compose a verified {num_bayts}-bayt poem on {topic}",
                "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
            }
        if name == "repair_broken_verse":
            sadr = str(arguments.get("sadr") or "")
            ajuz = str(arguments.get("ajuz") or "")
            target_meter = str(arguments.get("target_meter") or "tawil")
            target_rawi = str(arguments.get("target_rawi") or "")
            rawi_clause = f" وروي `{target_rawi}`" if target_rawi else ""
            text = (
                f"أصلِح هذا البيت مع الحفاظ على معناه الأصلي على بحر `{target_meter}`{rawi_clause}:\n"
                f"الصدر: {sadr}\nالعجز: {ajuz}\n\n"
                "1. استدعِ `diagnose_and_guide_repair` لمعرفة الشطر السليم (لا تغيّره) والتفعيلة المكسورة وأي خطأ نحوي/صرفي.\n"
                "2. عدّل الجزء المكسور فقط بتشكيل كامل.\n"
                "3. أعد التحقق بـ `verify_bayt(mode='strict', check_nahw=True)` حتى تحصل على `accepted=true`."
            )
            return {
                "description": "Diagnose and repair a broken Arabic verse",
                "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
            }
        raise KeyError(f"Unknown prompt: {name}")

    def list_resources(self) -> List[Dict[str, Any]]:
        return [
            {
                "uri": "arud://meters/all",
                "name": "Al-Khalil 16-Meter Prosodic Grammar",
                "description": "Complete grammar, 5 Khalil circles, arud/darb pairs, and examples for all 16 classical meters.",
                "mimeType": "application/json",
            },
            {
                "uri": "arud://rules/nahw-sarf",
                "name": "Classical Arabic Nahw, Sarf & Diacritics Rules",
                "description": "Specification of all deterministic syntactic, morphological, and vocalization checks.",
                "mimeType": "application/json",
            },
        ]

    def read_resource(self, uri: str) -> Dict[str, Any]:
        if uri == "arud://meters/all":
            payload = {
                "meters": {m: self._meter_rule_card(m) for m in EVAL_METER_RANKING},
            }
            return {
                "contents": [{
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": json.dumps(payload, ensure_ascii=False, indent=2),
                }]
            }
        if uri == "arud://rules/nahw-sarf":
            rules_doc = {
                "diacritics": [
                    "Rejects conflicting primary vowels on the same letter",
                    "Rejects shadda+sukun on the same letter and shadda on bare آ or hemistich-initial letter",
                    "Rejects vowels on bare ا/ى and sukun immediately before madd ا/ى (exempts ـَوْا)",
                    "Rejects interior double sukun and sukun on solar ال before geminated sun letters (الْسَّمَاءِ)",
                ],
                "sarf_morphology": [
                    "Rejects non-final tanwin (exempts accusative ـًا / ـًى before bare alif)",
                    "Rejects mid-word ة or ى, corrupted اأ/اإ, and 3 consecutive identical letters",
                    "Rejects definite الـ + tanwin on the same word (exempts medial ال like بَالِغًا and Form VIII الْتِزَامًا)",
                    "Rejects impossible unassimilated kasra reduplication at word end (الْغَابِبِ/مَكَاسِسِ/جَاحِحِ; exempts valid 4-letter jussive/imperative أَحْبِبْ/يَضْلِلْ/احْلِلْ)",
                ],
                "nahw_syntax": [
                    "Rejects nominative/accusative definite الـ-noun after standalone or attached prepositions (exempts مَنْ، فِيَّ، عَنَّ، المبنيات، المثنى، الجمع، الأعداد 11-19)",
                    "Rejects indicative (damma) present verbs after jussive لَمْ or subjunctive لَنْ (exempts Form I defective-waw jussives لَمْ يَعْفُ and plural pronoun ـكُمُ/ـهُمُ, excludes noun أَلَمٌ and verb لَمَّ)",
                    "Rejects nominative definite الـ-noun after إِنَّ / كَأَنَّ / لَكِنَّ (requires shadda+fatha; excludes أَنَّ and إِنْ)",
                    "Rejects masculine demonstrative هَذَا/ذَلِكَ before definite feminine الـ...ة (exempts masculine ة titles like الْخَلِيفَة)",
                    "Rejects impossible consecutive prepositions (exempts classical Kufan مِنْ عَلَى), dangling article at hemistich end, and dangling function word at ajuz end",
                ],
            }
            return {
                "contents": [{
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": json.dumps(rules_doc, ensure_ascii=False, indent=2),
                }]
            }
        raise KeyError(f"Unknown resource URI: {uri}")

    # ------------------------------------------------------------------
    # JSON-RPC 2.0 Dispatcher
    # ------------------------------------------------------------------

    def dispatch(self, req: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not isinstance(req, dict) or req.get("jsonrpc") != "2.0" or "method" not in req:
            return {
                "jsonrpc": "2.0",
                "id": req.get("id") if isinstance(req, dict) else None,
                "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 Request"},
            }

        req_id = req.get("id")
        method = str(req.get("method"))
        params = req.get("params") if isinstance(req.get("params"), dict) else {}

        # Notifications have no id -> return None (no response)
        if req_id is None and method.startswith("notifications/"):
            return None

        def _ok(result: Any) -> Dict[str, Any]:
            return {"jsonrpc": "2.0", "id": req_id, "result": result}

        def _err(code: int, message: str) -> Dict[str, Any]:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

        try:
            if method == "initialize":
                client_ver = str(params.get("protocolVersion") or "")
                proto = client_ver if client_ver in SUPPORTED_PROTOCOL_VERSIONS else "2024-11-05"
                return _ok({
                    "protocolVersion": proto,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "prompts": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                    },
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": SERVER_VERSION,
                    },
                    "instructions": (
                        "Use these deterministic Al-Khalil v3 + Classical Arabic Nahw/Sarf tools to verify "
                        "and iteratively repair vocalized classical Arabic poetry across all 16 meters until "
                        "100% prosodic, qafiya, syntactic, and morphological compliance is achieved."
                    ),
                })

            if method == "ping":
                return _ok({})

            if method == "tools/list":
                return _ok({"tools": self.list_tools()})

            if method == "tools/call":
                tname = str(params.get("name") or "")
                targs = params.get("arguments")
                if targs is None:
                    targs = {}
                if not isinstance(targs, dict):
                    return _err(-32602, "Tool arguments must be an object.")
                handlers = {
                    "verify_bayt": self.tool_verify_bayt,
                    "verify_poem": self.tool_verify_poem,
                    "scan_hemistich": self.tool_scan_hemistich,
                    "diagnose_and_guide_repair": self.tool_diagnose_and_guide_repair,
                    "audit_nahw_and_sarf": self.tool_audit_nahw_and_sarf,
                    "list_meters_and_rules": self.tool_list_meters_and_rules,
                }
                fn = handlers.get(tname)
                if fn is None:
                    return _err(-32602, f"Unknown tool: {tname}")
                try:
                    data = fn(targs)
                    return _ok({
                        "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, indent=2)}],
                        "structuredContent": data,
                        "isError": False,
                    })
                except ValueError as ve:
                    return _ok({
                        "content": [{"type": "text", "text": json.dumps({"error": str(ve)}, ensure_ascii=False)}],
                        "isError": True,
                    })

            if method == "prompts/list":
                return _ok({"prompts": self.list_prompts()})

            if method == "prompts/get":
                pname = str(params.get("name") or "")
                pargs = params.get("arguments") or {}
                try:
                    return _ok(self.get_prompt(pname, pargs if isinstance(pargs, dict) else {}))
                except KeyError as ke:
                    return _err(-32602, str(ke))

            if method == "resources/list":
                return _ok({"resources": self.list_resources()})

            if method == "resources/read":
                uri = str(params.get("uri") or "")
                try:
                    return _ok(self.read_resource(uri))
                except KeyError as ke:
                    return _err(-32602, str(ke))

            return _err(-32601, f"Method not found: {method}")
        except Exception as exc:
            return _err(-32603, f"Internal server error: {type(exc).__name__}: {exc}")


def _read_message(stream) -> Tuple[Optional[str], bool]:
    """Read one MCP message from binary stdin; supports both newline JSON and Content-Length framing.

    Returns (raw_json_str | None_on_EOF, use_content_length_framing).
    """
    while True:
        line = stream.readline(MAX_RPC_BYTES + 1)
        if not line:
            return None, False
        if len(line) > MAX_RPC_BYTES:
            return "__OVERSIZED__", False
        stripped = line.strip()
        if not stripped:
            continue
        # LSP / Content-Length framed message
        if stripped.lower().startswith(b"content-length:"):
            try:
                content_len = int(stripped.split(b":", 1)[1].strip())
            except ValueError:
                return "__BAD_HEADER__", True
            if content_len <= 0 or content_len > MAX_RPC_BYTES:
                return "__OVERSIZED__", True
            # Consume remaining header lines until blank line
            while True:
                h = stream.readline(4096)
                if not h or h in (b"\r\n", b"\n"):
                    break
            body = stream.read(content_len)
            return body.decode("utf-8", errors="replace"), True
        # Standard MCP stdio newline-delimited JSON
        return stripped.decode("utf-8", errors="replace"), False


def _write_message(stream, payload: Dict[str, Any], framed: bool) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if framed:
        header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
        stream.write(header + raw)
    else:
        stream.write(raw + b"\n")
    stream.flush()


def run_stdio_server() -> int:
    """Run the MCP JSON-RPC 2.0 server loop over stdio."""
    server = SaalukArudMCPServer()
    stdin_buf = sys.stdin.buffer
    stdout_buf = sys.stdout.buffer

    while True:
        raw, framed = _read_message(stdin_buf)
        if raw is None:
            break
        if raw == "__OVERSIZED__":
            _write_message(
                stdout_buf,
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Message exceeds size limit"}},
                framed,
            )
            continue
        if raw == "__BAD_HEADER__":
            _write_message(
                stdout_buf,
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid Content-Length header"}},
                framed,
            )
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError as exc:
            _write_message(
                stdout_buf,
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}},
                framed,
            )
            continue
        resp = server.dispatch(req)
        if resp is not None:
            _write_message(stdout_buf, resp, framed)
    return 0


def main() -> int:
    return run_stdio_server()


if __name__ == "__main__":
    raise SystemExit(main())
