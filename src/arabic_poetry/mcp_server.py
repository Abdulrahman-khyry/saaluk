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
    from .fluency import ArabicFluencyAuditor, FluencyResult, PoemFluencyResult, detect_poem_template_cloning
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
        _norm_rhyme_word,
        _rawi_matches,
        classify_tafila_zihaf,
        weights_to_khalil_symbols,
    )
except ImportError:
    _HERE = str(Path(__file__).resolve().parent)
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from fluency import ArabicFluencyAuditor, FluencyResult, PoemFluencyResult, detect_poem_template_cloning  # type: ignore[no-redef]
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
        _norm_rhyme_word,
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


_ARABIC_METER_ALIASES: Dict[str, str] = {
    "الطويل": "tawil", "طويل": "tawil",
    "المديد": "madid", "مديد": "madid",
    "البسيط": "basit", "بسيط": "basit",
    "الوافر": "wafir", "وافر": "wafir",
    "الكامل": "kamil", "كامل": "kamil",
    "الهزج": "hazaj", "هزج": "hazaj",
    "الرجز": "rajaz", "رجز": "rajaz",
    "الرمل": "ramal", "رمل": "ramal",
    "السريع": "sari", "سريع": "sari",
    "المنسرح": "munsarih", "منسرح": "munsarih",
    "الخفيف": "khafif", "خفيف": "khafif",
    "المضارع": "mudari", "مضارع": "mudari",
    "المقتضب": "muqtadab", "مقتضب": "muqtadab",
    "المجتث": "mujtath", "مجتث": "mujtath",
    "المتقارب": "mutaqarib", "متقارب": "mutaqarib",
    "المتدارك": "mutadarak", "متدارك": "mutadarak", "الخبب": "mutadarak", "خبب": "mutadarak",
}

_HARAKA_ALIASES: Dict[str, str] = {
    "fatha": "fatha", "فتحة": "fatha", "فتح": "fatha", "منصوب": "fatha", "مفتوح": "fatha", "نصب": "fatha",
    "damma": "damma", "ضمة": "damma", "ضم": "damma", "مرفوع": "damma", "مضموم": "damma", "رفع": "damma",
    "kasra": "kasra", "كسرة": "kasra", "كسر": "kasra", "مجرور": "kasra", "مكسور": "kasra", "جر": "kasra",
    "sukun": "sukun", "سكون": "sukun", "ساكن": "sukun", "مقيد": "sukun", "مقيدة": "sukun", "تقييد": "sukun",
}

_DARB_CLASS_ALIASES: Dict[str, str] = {
    "صحيح": "sahih", "صحيحة": "sahih", "سالم": "sahih",
    "مقطوع": "maqtu", "مقطوعة": "maqtu", "قطع": "maqtu",
    "مقبوض": "maqbud", "مقبوضة": "maqbud", "قبض": "maqbud",
    "محذوف": "mahdhuf", "محذوفة": "mahdhuf", "حذف": "mahdhuf",
    "أحذ": "ahadhdh", "احذ": "ahadhdh", "حذذ": "ahadhdh",
    "مقصور": "maqsur", "مقصورة": "maqsur", "قصر": "maqsur",
    "مقطوف": "maqtuf", "مقطوفة": "maqtuf", "قطف": "maqtuf",
    "أبتر": "abtar", "ابتر": "abtar", "بتر": "abtar",
    "مذيل": "mudhayyal", "مذيّل": "mudhayyal", "تذييل": "mudhayyal",
    "مرفل": "muraffal", "مرفّل": "muraffal", "ترفيل": "muraffal",
    "مخبون": "makhbun", "مخبونة": "makhbun", "خبن": "makhbun",
    "مخلع": "mukhalla", "مخلّع": "mukhalla",
    "مسبغ": "musabbagh", "مسبّغ": "musabbagh",
    "مطوي": "matwi", "طي": "matwi",
    "مكسوف": "maksuf", "مكشوف": "maksuf",
    "موقوف": "mawquf",
    "أصلم": "aslam", "اصلم": "aslam",
}

_BAYT_SEP_RE = re.compile(r"\s*(?:\*\*|\*|\||//|\t)\s*|\s{2,}")


def _clean_meter(val: Any) -> Optional[str]:
    if val is None or val == "" or str(val).strip().lower() == "auto":
        return None
    raw = str(val).strip()
    m = _ARABIC_METER_ALIASES.get(raw, raw.lower())
    if m not in METER_LATTICE_GRAMMAR:
        raise ValueError(
            f"Unknown meter {val!r}. Supported 16 Khalil meters: {', '.join(EVAL_METER_RANKING)}"
        )
    return m


def _normalize_haraka(val: Any) -> Optional[str]:
    if val is None or str(val).strip() == "":
        return None
    s = str(val).strip().lower()
    return _HARAKA_ALIASES.get(s, s)


def _normalize_darb_class(val: Any) -> Optional[str]:
    if val is None or str(val).strip() == "":
        return None
    s = str(val).strip().lower()
    return _DARB_CLASS_ALIASES.get(s, s)


def _try_split_bayt_string(text: str) -> Optional[Tuple[str, str]]:
    """If a string contains an explicit hemistich separator (**, *, |, //, tab, or 2+ spaces), split into (sadr, ajuz)."""
    parts = _BAYT_SEP_RE.split(text.strip(), maxsplit=1)
    if len(parts) == 2 and parts[0].strip() and parts[1].strip():
        return parts[0].strip(), parts[1].strip()
    return None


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
    bayts_raw = args.get("bayts") if args.get("bayts") is not None else args.get("verses")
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
            elif isinstance(item, str):
                sp = _try_split_bayt_string(item)
                if sp is None:
                    raise ValueError(f"bayts[{idx}] string must separate sadr and ajuz with '**', '|', '//', or two spaces.")
                parsed.append((
                    _clean_hemistich(sp[0], f"bayts[{idx}].sadr"),
                    _clean_hemistich(sp[1], f"bayts[{idx}].ajuz"),
                ))
            else:
                raise ValueError(f"bayts[{idx}] must be an object {{'sadr': ..., 'ajuz': ...}} or 'sadr ** ajuz'.")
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
        target_meter = _clean_meter(args.get("target_meter") or args.get("meter"))
        rawi_val = args.get("target_rawi") or args.get("rawi")
        target_rawi = str(rawi_val).strip() if rawi_val else None
        allow_rare = _parse_mode_rare(args.get("mode"), default_rare=True)
        allow_internal_tasri = bool(args.get("allow_internal_tasri", False))
        check_nahw = bool(args.get("check_nahw", True))
        check_cloning = bool(args.get("check_template_cloning", True))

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
        cloning_errs = (
            pf.template_cloning_errors
            if pf is not None
            else (detect_poem_template_cloning(bayts) if check_cloning else [])
        )
        no_cloning = (not check_cloning) or (len(cloning_errs) == 0)
        accepted = bool(pr.valid and nahw_ok and no_cloning)

        gates = {
            "meter_unity": pr.meter_consistent,
            "darb_unity": pr.darb_consistent,
            "rawi_unity": pr.rawi_consistent,
            "no_iqwaa": not pr.iqwaa_detected,
            "no_sinad_ridf": not pr.sinad_ridf_detected,
            "no_sinad_tasis": not pr.sinad_tasis_detected,
            "no_sinad_tawjih": (allow_rare or not pr.sinad_tawjih_detected),
            "no_itaa": not pr.itaa_detected,
            "ha_wasl_unity": pr.ha_wasl_consistent,
            "nahw_sarf_integrity": nahw_ok,
            "no_template_cloning": no_cloning,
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
            "template_cloning_errors": cloning_errs,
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
        req_darb = _normalize_darb_class(args.get("required_darb_class"))
        req_haraka = _normalize_haraka(args.get("required_rawi_haraka") or args.get("target_rawi_haraka"))
        raw_req_ridf = args.get("required_ridf")
        has_req_ridf = raw_req_ridf is not None
        norm_req_ridf: Optional[str] = None
        if has_req_ridf:
            rv = str(raw_req_ridf).strip().lower()
            if rv in ("", "none", "null", "لا يوجد", "بدون"):
                norm_req_ridf = None
            elif rv in ("alif", "ألف", "الف"):
                norm_req_ridf = "alif"
            elif rv in ("waw_ya", "واو", "ياء", "واو/ياء"):
                norm_req_ridf = "waw_ya"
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

        include_rules = bool(args.get("include_meter_rules", False))
        s_words = self.verifier.word_syllable_breakdown(sadr, lengthen_final=not sadr.rstrip().endswith(TATWEEL_CH))
        a_words = self.verifier.word_syllable_breakdown(ajuz, lengthen_final=True)
        s_align = None if s_scan["prosody_valid"] else self.verifier.closest_template_alignment(
            r.sadr_weights, target_meter, role="arud"
        )
        a_align = None if a_scan["prosody_valid"] else self.verifier.closest_template_alignment(
            r.ajuz_weights, target_meter, role="any"
        )
        poetic = self.auditor.audit_poetic_strength(sadr, ajuz)

        out: Dict[str, Any] = {
            "ready": fully_valid,
            "sadr_action": sadr_action,
            "ajuz_action": ajuz_action,
            "meter": target_meter,
            "meter_ar": METER_LATTICE_GRAMMAR[target_meter][0],
            "sadr_analysis": {
                "arud_writing": r.sadr_arud_writing,
                "weights": r.sadr_weights,
                "words": s_words,
                "tafail": s_tafail,
                "valid_alone": s_scan["prosody_valid"],
                "syllable_delta": s_align["syllable_delta"] if s_align else 0,
                "target_pattern": s_align["target_weights"] if s_align else r.sadr_weights,
                "nahw_sarf_errors": s_scan["nahw_sarf_errors"],
            },
            "ajuz_analysis": {
                "arud_writing": r.ajuz_arud_writing,
                "weights": r.ajuz_weights,
                "words": a_words,
                "tafail": a_tafail,
                "valid_alone": a_scan["prosody_valid"],
                "syllable_delta": a_align["syllable_delta"] if a_align else 0,
                "target_pattern": a_align["target_weights"] if a_align else r.ajuz_weights,
                "qafiya": r.qafiya_info,
                "nahw_sarf_errors": a_scan["nahw_sarf_errors"],
            },
            "poetic_strength": poetic,
            "prosody_diagnosis": r.diagnosis,
            "nahw_sarf_categories": fr.categories,
            "repair_instructions": instructions or ["البيت سليم عروضياً ونحوياً وصرفياً بالكامل — لا يحتاج تعديلاً."],
        }
        if include_rules:
            out["meter_rules"] = self._meter_rule_card(target_meter)
        return out

    def _find_broken_word(
        self, words_map: List[Dict[str, str]], broken_syl_idx: Optional[int]
    ) -> Optional[str]:
        if broken_syl_idx is None or not words_map:
            return None
        cur = 0
        for item in words_map:
            n_syl = len(item.get("weights", ""))
            if broken_syl_idx < cur + n_syl:
                return f"{item['word']} ({item['weights']})"
            cur += n_syl
        last = words_map[-1]
        return f"{last['word']} ({last['weights']})"

    def tool_evaluate_candidates(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Batch Generate-and-Punish Poetic Tournament (Anti-Loop Engine).

        Evaluates 1..12 candidate bayts or hemistichs in ONE call (<10 ms), punishing broken
        meter/qafiya/Nahw/Sarf AND robotic AI cliché filler (ركاكة), rewarding vivid classical
        poetry, and returning either the winning bayt or compact word-aligned repair guidance
        plus already-valid sadrs to lock (eliminating endless 1-by-1 LLM loops).
        """
        target_meter = _clean_meter(args.get("target_meter") or args.get("meter"))
        if not target_meter:
            raise ValueError("Parameter 'target_meter' is required.")
        raw_cands = args.get("candidates")
        if not isinstance(raw_cands, list) or not raw_cands:
            raise ValueError("Parameter 'candidates' must be a non-empty list (4-6 for 1 bayt, or 12-24 for multi-bayt poem).")
        if len(raw_cands) > 32:
            raw_cands = raw_cands[:32]

        target_count = max(1, min(32, int(args.get("target_count", 1))))
        rawi_val = args.get("target_rawi") or args.get("rawi")
        target_rawi = str(rawi_val).strip() if rawi_val else None
        locked_sadr = _clean_hemistich(args["locked_sadr"], "locked_sadr") if args.get("locked_sadr") else None
        is_opening = bool(args.get("is_opening_bayt", True))

        # Optional previous_bayts from earlier rounds (for multi-bayt anti-cloning & anti-itaa)
        prev_bayts: List[Tuple[str, str]] = []
        raw_prev = args.get("previous_bayts")
        if isinstance(raw_prev, list):
            for pi, pitem in enumerate(raw_prev, start=1):
                if isinstance(pitem, dict) and pitem.get("sadr") and pitem.get("ajuz"):
                    prev_bayts.append((str(pitem["sadr"]).strip(), str(pitem["ajuz"]).strip()))
                elif isinstance(pitem, str):
                    sp = _try_split_bayt_string(pitem)
                    if sp is not None:
                        prev_bayts.append(sp)

        req_darb = _normalize_darb_class(args.get("required_darb_class"))
        req_haraka = _normalize_haraka(args.get("required_rawi_haraka") or args.get("target_rawi_haraka"))
        raw_req_ridf = args.get("required_ridf")
        has_req_ridf = raw_req_ridf is not None
        norm_req_ridf: Optional[str] = None
        if has_req_ridf:
            rv = str(raw_req_ridf).strip().lower()
            if rv in ("", "none", "null", "لا يوجد", "بدون"):
                norm_req_ridf = None
            elif rv in ("alif", "ألف", "الف"):
                norm_req_ridf = "alif"
            elif rv in ("waw_ya", "واو", "ياء", "واو/ياء"):
                norm_req_ridf = "waw_ya"
            else:
                raise ValueError("Parameter 'required_ridf' must be 'alif', 'waw_ya', or ''/'none'.")
        req_tasis = args.get("required_tasis")
        has_req_tasis = isinstance(req_tasis, bool)
        req_tawjih = _normalize_haraka(args.get("required_tawjih"))
        used_rhymes = {
            _norm_rhyme_word(str(w))
            for w in (args.get("used_rhyme_words") or [])
            if str(w).strip()
        }
        for _, pa in prev_bayts:
            pw = pa.strip().split()
            if pw:
                used_rhymes.add(_norm_rhyme_word(pw[-1]))
        allow_rare = _parse_mode_rare(args.get("mode"), default_rare=False)
        min_quality = int(args.get("min_quality", 70))

        # Auto-detect full bayt strings separated by **, *, |, //, tab, or double-space
        has_split_bayt_strings = (
            locked_sadr is None
            and any(isinstance(c, str) and _try_split_bayt_string(c) is not None for c in raw_cands)
        )

        # Mode A: standalone hemistich-only batch when items are unsplit strings and no locked_sadr
        if locked_sadr is None and not has_split_bayt_strings and all(isinstance(c, str) for c in raw_cands):
            role = str(args.get("role", "sadr")).strip().lower()
            if role not in ("sadr", "ajuz"):
                role = "sadr"
            passed_h: List[Dict[str, Any]] = []
            failed_h: List[Dict[str, Any]] = []
            for idx, raw_s in enumerate(raw_cands, start=1):
                txt = _clean_hemistich(raw_s, f"candidates[{idx}]")
                sc = self.tool_scan_hemistich({
                    "text": txt,
                    "target_meter": target_meter,
                    "role": role,
                    "allow_tasri": is_opening if role == "sadr" else False,
                    "mode": "classical" if allow_rare else "strict",
                })
                poet = self.auditor.audit_poetic_strength(txt, "")
                penalties: List[str] = []
                reward = 100
                if not sc["prosody_valid"]:
                    reward -= 50
                    penalties.append(f"عروض (-50): {sc['diagnosis'] or 'خارج الوزن'}")
                if sc["nahw_sarf_errors"]:
                    reward -= 35 * len(sc["nahw_sarf_errors"])
                    penalties.extend(f"نحو/صرف (-35): {e}" for e in sc["nahw_sarf_errors"])
                if poet["rakaka_penalty"] > 0:
                    reward -= int(poet["rakaka_penalty"])
                    penalties.extend(f"ركاكة/حشو: {w}" for w in poet["warnings"])
                if sc["valid"]:
                    passed_h.append({
                        "candidate_index": idx,
                        "text": txt,
                        "reward": reward,
                        "poetic_score": poet["poetic_score"],
                        "tafail": sc["matches"][0]["tafail"],
                        "darb_class": sc["matches"][0]["darb_class"],
                        "penalties": penalties,
                    })
                else:
                    al = self.verifier.closest_template_alignment(
                        sc["primary_weights"], target_meter, role="arud" if role == "sadr" else "any"
                    )
                    wmap = self.verifier.word_syllable_breakdown(txt)
                    failed_h.append({
                        "candidate_index": idx,
                        "text": txt,
                        "reward": reward,
                        "edit_distance": al["edit_distance"] if al else 99,
                        "syllable_delta": al["syllable_delta"] if al else 0,
                        "broken_word": self._find_broken_word(wmap, al["broken_syllable_index"] if al else None),
                        "words": wmap,
                        "penalties": penalties,
                    })
            passed_h.sort(key=lambda x: (-x["reward"], -x["poetic_score"]))
            failed_h.sort(key=lambda x: (x["edit_distance"], -x["reward"]))
            return {
                "status": "ACCEPTED" if passed_h else "RETRY_BATCH",
                "mode": f"hemistich_batch:{role}",
                "meter": target_meter,
                "evaluated": len(raw_cands),
                "passed_count": len(passed_h),
                "winner": passed_h[0] if passed_h else None,
                "runner_ups": passed_h[1:3],
                "closest_failures": [] if passed_h else failed_h[:2],
                "next_step": (
                    "تم قبول الشطر الفائز — انتقل لتوليد 6 أعجاز قوية وتمريرها مع locked_sadr في استدعاء واحد لـ evaluate_candidates."
                    if passed_h and role == "sadr"
                    else ("تم قبول الشطر الفائز." if passed_h else "أعد إرسال دفعة واحدة من 6 أشطر شعرية قوية مع مراعاة فرق المقاطع في closest_failures (بحد أقصى 3 جولات).")
                ),
            }

        # Mode B: Full bayts ({sadr, ajuz} OR "sadr ** ajuz" strings) OR locked_sadr + ajuz batch
        # Resilient parsing: skip any single malformed item instead of crashing the whole batch!
        pairs: List[Tuple[int, str, str]] = []
        skipped_malformed: List[str] = []
        for idx, item in enumerate(raw_cands, start=1):
            try:
                if isinstance(item, dict):
                    s = _clean_hemistich(item.get("sadr") or locked_sadr, f"candidates[{idx}].sadr")
                    a = _clean_hemistich(item.get("ajuz"), f"candidates[{idx}].ajuz")
                    pairs.append((idx, s, a))
                elif isinstance(item, str) and locked_sadr:
                    pairs.append((idx, locked_sadr, _clean_hemistich(item, f"candidates[{idx}]")))
                elif isinstance(item, str):
                    split_res = _try_split_bayt_string(item)
                    if split_res is not None:
                        pairs.append((
                            idx,
                            _clean_hemistich(split_res[0], f"candidates[{idx}].sadr"),
                            _clean_hemistich(split_res[1], f"candidates[{idx}].ajuz"),
                        ))
                    else:
                        skipped_malformed.append(f"candidates[{idx}]: missing separator ('**', '|', or two spaces)")
                else:
                    skipped_malformed.append(f"candidates[{idx}]: expected {{sadr, ajuz}} or 'sadr ** ajuz'")
            except ValueError as ve:
                skipped_malformed.append(f"candidates[{idx}]: {ve}")
        if not pairs:
            raise ValueError(
                "No valid candidates could be parsed. " + ("; ".join(skipped_malformed[:3]) if skipped_malformed else "")
            )

        passed: List[Dict[str, Any]] = []
        failed: List[Dict[str, Any]] = []
        valid_sadrs_seen: Dict[str, Dict[str, Any]] = {}

        for idx, sadr, ajuz in pairs:
            r = self.verifier.evaluate_bayt(
                sadr,
                ajuz,
                target_meter=target_meter,
                strict_arud=True,
                allow_tasri=is_opening,
                allow_rare_zihafat=allow_rare,
            )
            fr = self.auditor.audit_bayt(sadr, ajuz)
            poet = self.auditor.audit_poetic_strength(sadr, ajuz)

            hard_penalties: List[str] = []
            soft_penalties: List[str] = []
            reward = 100

            if not r.valid:
                reward -= 50
                hard_penalties.append(f"كسر عروضي (-50): {'؛ '.join(r.diagnosis) or 'خارج الوزن'}")
            if target_rawi is not None and not _rawi_matches(r.rawi, target_rawi):
                reward -= 35
                hard_penalties.append(f"اختلاف الروي (-35): وُجد ({r.rawi or '—'}) والمطلوب ({target_rawi})")
            if req_haraka is not None and r.rawi_haraka != req_haraka:
                reward -= 30
                hard_penalties.append(f"إقواء (-30): حركة الروي ({r.rawi_haraka}) والمطلوب ({req_haraka})")
            if req_darb is not None and r.valid and r.darb_class != req_darb:
                reward -= 30
                hard_penalties.append(f"اختلاف الضرب (-30): ({r.darb_tafila}/{r.darb_class}) والمطلوب ({req_darb})")
            if has_req_ridf and r.ridf != norm_req_ridf:
                reward -= 25
                hard_penalties.append(f"سناد الردف (-25): وُجد ({r.ridf or 'لا يوجد'}) والمطلوب ({norm_req_ridf or 'لا يوجد'})")
            bayt_tasis = bool(r.qafiya_info.get("tasis"))
            if has_req_tasis and bayt_tasis != req_tasis:
                reward -= 25
                hard_penalties.append(f"سناد التأسيس (-25): تأسيس البيت ({bayt_tasis}) والمطلوب ({req_tasis})")
            bayt_tawjih = r.qafiya_info.get("tawjih") if r.rawi_haraka == "sukun" else None
            if req_tawjih is not None and r.rawi_haraka == "sukun" and bayt_tawjih is not None and bayt_tawjih != req_tawjih:
                reward -= 30
                hard_penalties.append(
                    f"سناد التوجيه (-30): حركة ما قبل الروي الساكن ({bayt_tawjih}) والمطلوب ({req_tawjih})"
                )
            ajuz_words_raw = ajuz.strip().split()
            rhyme_norm = _norm_rhyme_word(ajuz_words_raw[-1]) if ajuz_words_raw else ""
            if rhyme_norm and rhyme_norm in used_rhymes:
                reward -= 30
                hard_penalties.append(f"إيطاء (-30): تكرار كلمة القافية ({rhyme_norm})")
            if not fr.ok:
                reward -= 35 * len(fr.hard_errors)
                hard_penalties.extend(f"نحو/صرف/تشكيل (-35): {e}" for e in fr.hard_errors)

            # Reject candidates that clone templates/phrases from previous_bayts
            if prev_bayts:
                clone_errs = detect_poem_template_cloning(prev_bayts + [(sadr, ajuz)])
                # Only flag cloning involving the newly tested bayt (index == len(prev_bayts) + 1)
                new_idx_str = str(len(prev_bayts) + 1)
                new_clones = [ce for ce in clone_errs if new_idx_str in ce]
                if new_clones:
                    reward -= 40
                    hard_penalties.extend(f"نسخ قالب من بيت سابق (-40): {ce}" for ce in new_clones)

            if poet["rakaka_penalty"] > 0:
                reward -= int(poet["rakaka_penalty"])
                soft_penalties.extend(f"ركاكة/حشو: {w}" for w in poet["warnings"])

            # Prosodic musicality / rhythm scoring (prevents stiff Rajaz-heavy Kamil & over-zihafed verses)
            rhythm_penalty = 0
            if r.valid:
                all_taf = r.sadr_tafail + r.ajuz_tafail
                if target_meter == "kamil":
                    s_salim = sum(1 for t in r.sadr_tafail if t == "مُتَفَاعِلُنْ")
                    a_salim = sum(1 for t in r.ajuz_tafail if t == "مُتَفَاعِلُنْ")
                    tot_salim = s_salim + a_salim
                    if tot_salim <= 1:
                        rhythm_penalty += 25
                        soft_penalties.append(
                            f"إيقاع (-25): إفراط في الإضمار بالكامل ({tot_salim} تفعيلة مُتَفَاعِلُنْ سالمة فقط — البيت يميل للرجز)"
                        )
                    elif s_salim == 0 or a_salim == 0:
                        rhythm_penalty += 15
                        soft_penalties.append(
                            "إيقاع (-15): أحد الشطرين يخلو من مُتَفَاعِلُنْ السالمة (إيقاع رجز)"
                        )
                elif target_meter == "wafir":
                    hashw_taf = r.sadr_tafail[:-1] + r.ajuz_tafail[:-1]
                    w_salim = sum(1 for t in hashw_taf if t == "مُفَاعَلَتُنْ")
                    if hashw_taf and w_salim == 0:
                        rhythm_penalty += 12
                        soft_penalties.append(
                            "إيقاع (-12): إفراط في العصب بالوافر (0 تفعيلة مُفَاعَلَتُنْ سالمة)"
                        )
                else:
                    hashw_z = r.sadr_zihafat[:-1] + r.ajuz_zihafat[:-1]
                    if len(hashw_z) >= 4:
                        non_salim = sum(1 for z in hashw_z if z != "سالمة")
                        if non_salim / len(hashw_z) >= 0.75:
                            rhythm_penalty += 8
                            soft_penalties.append("إيقاع (-8): كثرة الزحافات في الحشو")
                reward -= rhythm_penalty
                if is_opening and r.is_tasri:
                    reward = min(105, reward + 5)  # Classical preference for Tasri' on opening bayt

            if not hard_penalties:
                passed.append({
                    "candidate_index": idx,
                    "sadr": sadr,
                    "ajuz": ajuz,
                    "reward": reward,
                    "poetic_score": poet["poetic_score"],
                    "variant": r.variant,
                    "darb_tafila": r.darb_tafila,
                    "darb_class": r.darb_class,
                    "rawi": r.rawi,
                    "rawi_haraka": r.rawi_haraka,
                    "ridf": r.ridf,
                    "tasis": bayt_tasis,
                    "tawjih": bayt_tawjih,
                    "rhyme_word": rhyme_norm,
                    "sadr_tafail": r.sadr_tafail,
                    "ajuz_tafail": r.ajuz_tafail,
                    "penalties": soft_penalties,
                })
            else:
                # Harvest valid sadrs so the next round only needs to rewrite ajuz!
                if sadr not in valid_sadrs_seen:
                    s_ok = self.verifier.is_valid_sadr(
                        sadr, target_meter, allow_tasri=is_opening, strict_arud=True, allow_rare_zihafat=allow_rare
                    )
                    s_hard, _ = self.auditor.audit_hemistich(sadr, is_ajuz=False)
                    if s_ok and not s_hard:
                        s_poet = self.auditor.audit_poetic_strength(sadr, "")
                        valid_sadrs_seen[sadr] = {
                            "sadr": sadr,
                            "poetic_score": s_poet["poetic_score"],
                            "warnings": s_poet["warnings"],
                        }
                failed.append({
                    "candidate_index": idx,
                    "sadr": sadr,
                    "ajuz": ajuz,
                    "reward": reward,
                    "edit_distance": r.min_edit_distance,
                    "penalties": hard_penalties + soft_penalties,
                    "_sadr_weights": r.sadr_weights,
                    "_ajuz_weights": r.ajuz_weights,
                })

        passed.sort(key=lambda x: (-x["reward"], -x["poetic_score"]))
        failed.sort(key=lambda x: (x["edit_distance"], -x["reward"]))
        best_sadrs = sorted(valid_sadrs_seen.values(), key=lambda x: -x["poetic_score"])[:4]

        def _build_closest_failures(limit: int = 2) -> List[Dict[str, Any]]:
            out_list: List[Dict[str, Any]] = []
            for fitem in failed[:limit]:
                sw = fitem["_sadr_weights"]
                aw = fitem["_ajuz_weights"]
                s_al = self.verifier.closest_template_alignment(sw, target_meter, role="arud")
                a_al = self.verifier.closest_template_alignment(aw, target_meter, role="any")
                s_wm = self.verifier.word_syllable_breakdown(fitem["sadr"])
                a_wm = self.verifier.word_syllable_breakdown(fitem["ajuz"])
                out_list.append({
                    "candidate_index": fitem["candidate_index"],
                    "sadr": fitem["sadr"],
                    "ajuz": fitem["ajuz"],
                    "reward": fitem["reward"],
                    "edit_distance": fitem["edit_distance"],
                    "sadr_delta": s_al["syllable_delta"] if s_al else 0,
                    "sadr_broken_word": self._find_broken_word(s_wm, s_al["broken_syllable_index"] if s_al else None) if (s_al and s_al["edit_distance"] > 0) else None,
                    "sadr_words": s_wm if (s_al and s_al["edit_distance"] > 0) else [],
                    "ajuz_delta": a_al["syllable_delta"] if a_al else 0,
                    "ajuz_broken_word": self._find_broken_word(a_wm, a_al["broken_syllable_index"] if a_al else None) if (a_al and a_al["edit_distance"] > 0) else None,
                    "ajuz_words": a_wm if (a_al and a_al["edit_distance"] > 0) else [],
                    "penalties": fitem["penalties"],
                })
            return out_list

        if passed:
            # Multi-bayt Whole-Poem Batch Harvesting when target_count > 1!
            if target_count > 1:
                clusters: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
                for item in passed:
                    key = (
                        item.get("variant"),
                        item["darb_class"],
                        item["rawi"],
                        item["rawi_haraka"],
                        item["ridf"],
                        item["tasis"],
                        item.get("tawjih"),
                    )
                    clusters.setdefault(key, []).append(item)

                best_selected: List[Dict[str, Any]] = []
                best_cloned_dropped = 0
                best_score_key = (-1, -1)

                for _ckey, c_items in clusters.items():
                    sel: List[Dict[str, Any]] = []
                    sel_pairs: List[Tuple[str, str]] = list(prev_bayts)
                    sel_rhymes: set[str] = set(used_rhymes)
                    dropped = 0
                    for cand in c_items:
                        rw = cand["rhyme_word"]
                        if rw and rw in sel_rhymes:
                            dropped += 1
                            continue
                        trial_pairs = sel_pairs + [(cand["sadr"], cand["ajuz"])]
                        if len(trial_pairs) >= 2 and detect_poem_template_cloning(trial_pairs):
                            dropped += 1
                            continue
                        sel.append(cand)
                        sel_pairs.append((cand["sadr"], cand["ajuz"]))
                        if rw:
                            sel_rhymes.add(rw)
                        if len(sel) >= target_count:
                            break
                    sc_key = (len(sel), sum(x["reward"] for x in sel))
                    if sc_key > best_score_key:
                        best_score_key = sc_key
                        best_selected = sel
                        best_cloned_dropped = dropped

                lead = best_selected[0]
                remaining = max(0, target_count - len(best_selected))
                all_used = sorted(used_rhymes | {x["rhyme_word"] for x in best_selected if x["rhyme_word"]})
                partial_payload: Dict[str, Any] = {
                    "status": "ACCEPTED" if remaining == 0 else "PARTIAL_POEM",
                    "meter": target_meter,
                    "meter_ar": METER_LATTICE_GRAMMAR[target_meter][0],
                    "evaluated": len(pairs),
                    "passed_count": len(passed),
                    "selected_count": len(best_selected),
                    "target_count": target_count,
                    "remaining_needed": remaining,
                    "cloned_or_itaa_dropped": best_cloned_dropped,
                    "selected_poem": best_selected,
                    "locked_invariants_for_next_bayt": {
                        "required_darb_class": lead["darb_class"],
                        "required_rawi_haraka": lead["rawi_haraka"],
                        "required_ridf": lead["ridf"] or "none",
                        "required_tasis": lead["tasis"],
                        "required_tawjih": lead.get("tawjih"),
                        "used_rhyme_words": all_used,
                    },
                    "next_step": (
                        "اكتملت جميع الأبيات المطلوبة بتنوع كامل وبدون نسخ قوالب! استدعِ verify_poem مرة واحدة للتوثيق النهائي ثم اعرض القصيدة."
                        if remaining == 0
                        else f"تم حصد {len(best_selected)}/{target_count} أبيات! راجع الصدور الجاهزة في best_valid_sadrs وأسباب الرفض في closest_failures، وأرسل فوراً بدون تفكير طويل دفعة واحدة من {min(16, remaining * 2 + 2)} أبيات جديدة مع previous_bayts وlocked_invariants_for_next_bayt."
                    ),
                }
                if remaining > 0:
                    partial_payload["best_valid_sadrs"] = best_sadrs
                    partial_payload["closest_failures"] = _build_closest_failures(limit=4)
                if skipped_malformed:
                    partial_payload["skipped_malformed"] = skipped_malformed
                return partial_payload

            winner = passed[0]
            weak_warn = winner["poetic_score"] < min_quality
            win_payload: Dict[str, Any] = {
                "status": "ACCEPTED_WEAK_WARNING" if weak_warn else "ACCEPTED",
                "meter": target_meter,
                "meter_ar": METER_LATTICE_GRAMMAR[target_meter][0],
                "evaluated": len(pairs),
                "passed_count": len(passed),
                "winner": winner,
                "runner_ups": passed[1:3],
                "locked_invariants_for_next_bayt": {
                    "required_darb_class": winner["darb_class"],
                    "required_rawi_haraka": winner["rawi_haraka"],
                    "required_ridf": winner["ridf"] or "none",
                    "required_tasis": winner["tasis"],
                    "required_tawjih": winner.get("tawjih"),
                    "add_used_rhyme_word": winner["rhyme_word"],
                },
                "next_step": (
                    "البيت سليم عروضياً ونحوياً لكن به حشو/ركاكة — يمكنك تحسينه بجولة واحدة فقط أو اعتماده والانتقال للبيت التالي."
                    if weak_warn
                    else "فاز البيت! اعتمده كما هو دون تعديل وانتقل للبيت التالي باستخدام locked_invariants_for_next_bayt."
                ),
            }
            if skipped_malformed:
                win_payload["skipped_malformed"] = skipped_malformed
            return win_payload

        # Compact surgical feedback on ONLY top 2 closest failed drafts (with per-word syllable map!)
        closest_out = _build_closest_failures(limit=2)

        if best_sadrs:
            next_msg = (
                "لديك صدر سليم جاهز في best_valid_sadrs! ثبّته في locked_sadr وأرسل فوراً 4-6 أعجاز شعرية قوية جديدة بدون إطالة في التفكير."
            )
        else:
            next_msg = (
                "أرسل فوراً دفعة سريعة من 4-6 أبيات شعرية فصيحة جديدة مع مراعاة فرق المقاطع (sadr_delta/ajuz_delta) والكلمة المكسورة — الاستدعاء فوري (5 ms) فلا تطل التفكير."
            )

        retry_payload: Dict[str, Any] = {
            "status": "RETRY_BATCH",
            "meter": target_meter,
            "meter_ar": METER_LATTICE_GRAMMAR[target_meter][0],
            "evaluated": len(pairs),
            "passed_count": 0,
            "winner": None,
            "best_valid_sadrs": best_sadrs[:2],
            "closest_failures": closest_out,
            "next_step": next_msg,
        }
        if skipped_malformed:
            retry_payload["skipped_malformed"] = skipped_malformed
        return retry_payload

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
                "name": "evaluate_candidates",
                "description": (
                    "PRIMARY COMPOSITION TOOL (Fast Anti-Loop Batch Tournament). DO NOT count syllables in your head! "
                    "Immediately draft 4 quick, vivid, vocalized candidate bayts (or 4 ajuz endings with `locked_sadr`) "
                    "and submit them in ONE call. Deterministically scores prosody, Qafiya, Nahw/Sarf, poetic rhythm "
                    "(penalizing excessive idmar/Rajaz-heavy Kamil and AI cliché fillers), and picks the best winner in <10 ms."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "target_meter": {"type": "string", "description": "Required meter key (e.g. 'kamil', 'tawil', 'basit', 'wafir')."},
                        "candidates": {
                            "type": "array",
                            "description": "Fast batch of vocalized drafts (4-6 for 1 bayt; 12-24 for a multi-bayt poem with target_count=N): [{sadr, ajuz}, ...] or ['sadr ** ajuz', ...] or [ajuz, ...] with locked_sadr.",
                            "items": {},
                        },
                        "target_count": {"type": "integer", "default": 1, "description": "Number of unique, non-cloned, Qafiya-compatible bayts to harvest in ONE call! Set to N (e.g. 4, 6, 10) for multi-bayt poems so you finish a 10-bayt poem in 1-2 calls instead of 10 sequential loops."},
                        "previous_bayts": {"type": "array", "description": "Optional list of already-accepted bayts ({sadr, ajuz} or 'sadr ** ajuz') to enforce zero itaa and zero template cloning across rounds.", "items": {}},
                        "locked_sadr": {"type": "string", "description": "Optional already-valid sadr to pair against every candidate ajuz string/object in this batch."},
                        "role": {"type": "string", "enum": ["sadr", "ajuz"], "default": "sadr", "description": "Used only when candidates are plain strings without locked_sadr."},
                        "target_rawi": {"type": "string", "description": "Optional expected rawi consonant (e.g. 'م', 'ل', 'ب')."},
                        "is_opening_bayt": {"type": "boolean", "default": True, "description": "True for Bayt 1 (allows Tasri'); False for Bayts 2..N."},
                        "required_darb_class": {"type": "string", "description": "Darb class locked by Bayt 1 (from winner's locked_invariants_for_next_bayt)."},
                        "required_rawi_haraka": {"type": "string", "description": "Rawi vowel locked by Bayt 1 ('fatha'|'damma'|'kasra'|'sukun')."},
                        "required_ridf": {"type": "string", "description": "Ridf locked by Bayt 1 ('alif'|'waw_ya'|'none')."},
                        "required_tasis": {"type": "boolean", "description": "Ta'sis boolean locked by Bayt 1 (prevents sinad al-tasis)."},
                        "used_rhyme_words": {"type": "array", "items": {"type": "string"}, "description": "Normalized rhyme words already used in previous bayts (prevents itaa)."},
                        "mode": {"type": "string", "enum": ["strict", "classical"], "default": "strict"},
                        "min_quality": {"type": "integer", "default": 70, "description": "Minimum anti-rakaka poetic score (0-100) before warning about filler clichés."},
                    },
                    "required": ["target_meter", "candidates"],
                },
            },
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
                    "Verify an entire multi-bayt classical Arabic poem across all 11 Al-Khalil + Nahw/Sarf + Anti-Cloning gates: "
                    "meter/variant unity, darb-class unity, rawi unity, no iqwaa, no sinad al-ridf, no sinad al-tasis, "
                    "no sinad al-tawjih, no itaa (including verb-prefix/stacked-clitic/pronoun swaps), ha-wasl unity, "
                    "Nahw/Sarf/diacritics integrity, and no template cloning."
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
                        "include_meter_rules": {"type": "boolean", "default": False, "description": "Include full meter_rules grammar card (default False to keep output compact)."},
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
                f"اكتب قصيدة عربية فصيحة قوية ومشكولة بالكامل ({num_bayts} أبيات) عن «{topic}» "
                f"بأسلوب «{style}» على بحر `{meter}` وروي `{rawi}`.\n\n"
                "اتبع بروتوكول حصد القصيدة الكاملة دفعة واحدة (ممنوع التقطيع في تفكيرك قبل الأداة أو التأليف بيتاً ببيت أو نسخ القوالب):\n"
                f"1. ألّف دفعة واحدة متنوعة من (عدد الأبيات + 8) بيتاً مختلف الصور والتراكيب والقوافي، وأرسلها معاً في استدعاء واحد إلى `evaluate_candidates(target_meter='{meter}', target_rawi='{rawi}', target_count={num_bayts}, mode='strict', candidates=[...])`.\n"
                "2. إذا أرجعت `PARTIAL_POEM`، راجع `best_valid_sadrs` و`closest_failures` وأرسل دفعة سريعة لاستكمال `remaining_needed` مع تمرير `previous_bayts` و`locked_invariants_for_next_bayt`.\n"
                "3. بعد اكتمال الأبيات، استدعِ `verify_poem(mode='strict', check_nahw=True)` مرة واحدة للتأكد من نجاح **11/11 بوابة** (بما فيها منع سناد التوجيه ومنع نسخ القوالب والإيطاء) ثم اعرض القصيدة النهائية مباشرة."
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
                    "Rejects nominative/accusative definite الـ-noun after standalone or attached prepositions (including وَفِي/وَمِنَ/لِلَّيْلُ/وَلِلْمَجْدُ; exempts مَنْ، فِيَّ، عَنَّ، المبنيات، المثنى، الجمع، الأعداد 11-19)",
                    "Rejects indicative (damma) present verbs after jussive لَمْ or subjunctive لَنْ / أَنْ (exempts Form I defective-waw jussives لَمْ يَعْفُ and plural pronoun ـكُمُ/ـهُمُ, excludes noun أَلَمٌ and verb لَمَّ)",
                    "Rejects nominative or non-fem-plural genitive definite الـ-noun after إِنَّ / كَأَنَّ / لَكِنَّ / لَيْتَ / لَعَلَّ",
                    "Rejects non-fem-plural definite genitive الـ-noun directly after unambiguous present verbs (يُ/تُ/نُ/أُ or يَ+Cْ) or كَانَ وأخواتها",
                    "Rejects masculine demonstrative هَذَا/ذَلِكَ before definite feminine الـ...ة, plural participle + singular definite genitive (الْخَائِنِينَ الْمُجْرِمِ), non-verb nouns after إِذَا at hemistich end (إِذَا وَغَى), كَمْ مَنْ, Form IV past kasra fakk (أَحْبِبْتُ), quiescent accusative participle pause (فَرْضًا مُحْتَتَمْ), and metric-cheating typos (الْمَرَاةُ)",
                    "Rejects impossible consecutive prepositions (exempts classical Kufan مِنْ عَلَى), dangling article at hemistich end, dangling function word at ajuz end, and cross-bayt template cloning",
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
                        "INSTANT-EMIT PROTOCOL (ZERO MENTAL SCANSION): Calling `evaluate_candidates` is FREE and takes "
                        "5 milliseconds — thinking in your head for 60 seconds is the ONLY bottleneck! Never spend more "
                        "than 1-2 short sentences thinking before calling `evaluate_candidates` with 4-6 quick vocalized "
                        "drafts (`[{sadr, ajuz}]` or `'sadr ** ajuz'`). Let Python check meter, Qafiya, rhythm, and Nahw."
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
                    "evaluate_candidates": self.tool_evaluate_candidates,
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
