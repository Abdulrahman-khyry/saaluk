"""
verifier.py — Independent Syllable-Phonology + DP Taf'ila-Lattice Prosodic Evaluator.

Completely independent from any training-side verifier, with zero heavy dependencies
(pure Python standard library).

Independent Architecture:
  1. Classical Phonological Normalizer & Syllabifier (`syllabify_arabic_line`):
     - Canonicalizes Unicode diacritic ordering (shadda/vowel/dagger order-invariant).
     - Expands classical orthographic words with unwritten long alifs and silent letters
       (اللَّه/وَاللَّه/لِلَّه/اللَّهُمَّ، هَذَا/هَذِهِ/ذَلِكَ، لَكِنْ/لَكِنَّ+ضمائر،
       إِلَه، الرَّحْمَن، السَّمَوَات، أُولَئِكَ، مِائَة، عَمْرُو، أَنَا، ألف التفريق ـُوا/ـَوْا).
     - Enforces the classical Khalil rule for pronoun hā' ishba' (إشباع هاء الغائب):
       only on pronoun ـهُ/ـهِ preceded by a short vowel (متحرك), never after sukun/madd
       or on root-hā' words like اللَّهِ.
     - Maps vocalized Arabic into phonological segments (C, V, M) -> syllable weights
       (CV -> 'L', CVC/CVM -> 'H', CVMC/CVCC -> 'S') with hamzat wasl & hiatus elision.
  2. Dynamic Programming Khalil Taf'ila-Lattice Parser (`parse_meter_lattice`, `evaluate_bayt`):
     - Covers all 16 Khalil meters with explicit per-variant (تام / مجزوء) foot grammars.
     - Separates Arud (عروض — end of sadr) from Darb (ضرب — end of ajuz) and enforces
       Khalil's valid (arud, darb) compatibility pairs + same-variant matching between
       sadr and ajuz (never mixing مجزوء sadr with تام ajuz).
     - Detects genuine Tasri' (التصريع — matching qafiya + matching metrical ending)
       and allows the arud to adopt the darb pattern only under Tasri'.
  3. Classical Qafiya & Full-Poem Auditor (`analyze_qafiya`, `evaluate_poem`):
     - Verifies meter & variant unity, darb-type unity (توحيد الضرب across all bayts),
       rawi unity, iqwaa (إقواء), sinad al-ridf (سناد الردف), itaa (إيطاء), and
       pronoun-hā' wasl consistency across multi-bayt poems.

Public API:
    from arabic_poetry.verifier import ArudVerifier, EvalArudVerifier, VerifyResult, PoemVerifyResult
    verifier = ArudVerifier()
    result = verifier.evaluate_bayt(sadr, ajuz, target_meter="tawil")
    poem_res = verifier.evaluate_poem([(s1, a1), (s2, a2)], target_meter="tawil")
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

# =============================================================================
# Standalone Phonological Constants (L = short CV [1], H = long CVC/CVV [10], S = [100])
# =============================================================================
SHADDA_CH = "\u0651"
SUKUN_CH = "\u0652"
FATHA_CH = "\u064E"
DAMMA_CH = "\u064F"
KASRA_CH = "\u0650"
TAN_F = "\u064B"
TAN_D = "\u064C"
TAN_K = "\u064D"
DAGGER_CH = "\u0670"
SILA_W_CH = "\u06E5"
SILA_Y_CH = "\u06E6"
TATWEEL_CH = "\u0640"

PRIMARY_VOWELS = frozenset({FATHA_CH, DAMMA_CH, KASRA_CH, TAN_F, TAN_D, TAN_K, SUKUN_CH})
DIACS = frozenset({
    FATHA_CH, DAMMA_CH, KASRA_CH, SUKUN_CH, SHADDA_CH,
    TAN_F, TAN_D, TAN_K, DAGGER_CH, SILA_W_CH, SILA_Y_CH,
})
LETTERS = frozenset("ءآأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىيٱ")
NON_AR_RE = re.compile(r"[^\u0621-\u063A\u0641-\u064A\u0671\u064B-\u0652\u0670\u06E5\u06E6\s]")
DIAC_STRIP_RE = re.compile(r"[\u064B-\u0652\u0670\u06E5\u06E6\u0640]")
PUNCT_STRIP = '،؛؟!.:"«»()[]{}-—'

# Root-hā' words (bare skeleton) where final ـهُ/ـهِ/ـهَ is NEVER the 3sg pronoun and
# must NEVER receive optional pronoun-hā' ishba' or be stripped as pronoun wasl in Qafiya.
# Note: bare "وله" is intentionally omitted here because وَلَهُ ("and for him") is homographic;
# definite "الوله" is unambiguously the noun الْوَلَه and is matched via _ROOT_HA_DEF_STEMS.
ROOT_HA_SKELETONS: FrozenSet[str] = frozenset({
    "الله", "ألله", "والله", "بالله", "فالله", "تالله", "لله", "ولله", "فلله",
    "إله", "اله", "وإله", "واله", "بإله", "لإله", "الإله", "الاله",
    "سفه", "بله", "شفه", "نبه", "تيه", "وجه", "فقه", "شبه",
    "كره", "شره", "عته", "نزه", "تفه",
    "جاه", "مياه", "تجاه", "متاه", "جباه", "شفاه", "وجوه", "انتباه", "اشتباه",
})

_ROOT_HA_DEF_STEMS: FrozenSet[str] = frozenset({
    "الله", "إله", "اله", "سفه", "وله", "بله", "شفه", "نبه", "تيه", "وجه", "فقه",
    "شبه", "كره", "شره", "عته", "نزه", "تفه", "جاه", "مياه", "متاه", "جباه",
    "شفاه", "وجوه", "نزاه", "انتباه", "اشتباه",
})


def _is_root_ha_word(raw_skel: str) -> bool:
    """True if `raw_skel` ends with an original lexical root hā' rather than pronoun ـهُ/ـهِ."""
    if raw_skel in ROOT_HA_SKELETONS:
        return True
    for pref in ("وال", "فال", "بال", "كال", "ولل", "فلل", "ال", "لل"):
        if raw_skel.startswith(pref) and raw_skel[len(pref):] in _ROOT_HA_DEF_STEMS:
            return True
    return False


def _rawi_matches(actual: Optional[str], expected: Optional[str]) -> bool:
    """Compare two rawi letters, equating voweled ة (/t/) with ت."""
    if expected is None or actual == expected:
        return True
    return {actual, expected} == {"ت", "ة"}

# Classical lexical phonetic overrides (keys are in canonical diacritic order: SHADDA before vowel)
_RAW_LEXICAL_PHONETIC_OVERRIDES: Dict[str, str] = {
    "هٰذَا": "هَاذَا", "هَذَا": "هَاذَا",
    "هٰذِهِ": "هَاذِهِ", "هَذِهِ": "هَاذِهِ",
    "هٰذِي": "هَاذِي", "هَذِي": "هَاذِي",
    "هٰذَانِ": "هَاذَانِ", "هَذَانِ": "هَاذَانِ",
    "هٰذَيْنِ": "هَاذَيْنِ", "هَذَيْنِ": "هَاذَيْنِ",
    "هٰؤُلَاءِ": "هَاؤُلَاءِ", "هَؤُلَاءِ": "هَاؤُلَاءِ",
    "هٰؤُلَاءُ": "هَاؤُلَاءُ", "هَؤُلَاءُ": "هَاؤُلَاءُ",
    "هٰؤُلَاءَ": "هَاؤُلَاءَ", "هَؤُلَاءَ": "هَاؤُلَاءَ",
    "هٰكَذَا": "هَاكَذَا", "هَكَذَا": "هَاكَذَا",
    "ذٰلِكَ": "ذَالِكَ", "ذَلِكَ": "ذَالِكَ",
    "ذٰلِكُمْ": "ذَالِكُمْ", "ذَلِكُمْ": "ذَالِكُمْ",
    "ذٰلِكُمَا": "ذَالِكُمَا", "ذَلِكُمَا": "ذَالِكُمَا",
    "ذٰلِكُنَّ": "ذَالِكُنَّ", "ذَلِكُنَّ": "ذَالِكُنَّ",
    "لٰكِنْ": "لَاكِنْ", "لَكِنْ": "لَاكِنْ",
    "لٰكِنِ": "لَاكِنِ", "لَكِنِ": "لَاكِنِ",
    "لٰكِنَّ": "لَاكِنَّ", "لَكِنَّ": "لَاكِنَّ",
    "إِلٰهٌ": "إِلَاهٌ", "إِلٰهٍ": "إِلَاهٍ", "إِلٰهَ": "إِلَاهَ",
    "إِلٰهُ": "إِلَاهُ", "إِلٰهِ": "إِلَاهِ", "إِلٰهًا": "إِلَاهًا",
    "إِلَهٌ": "إِلَاهٌ", "إِلَهٍ": "إِلَاهٍ", "إِلَهَ": "إِلَاهَ",
    "إِلَهُ": "إِلَاهُ", "إِلَهِ": "إِلَاهِ", "إِلَهًا": "إِلَاهًا",
    "الرَّحْمٰنُ": "الرَّحْمَانُ", "الرَّحْمٰنِ": "الرَّحْمَانِ", "الرَّحْمٰنَ": "الرَّحْمَانَ",
    "الرَّحْمَنُ": "الرَّحْمَانُ", "الرَّحْمَنِ": "الرَّحْمَانِ", "الرَّحْمَنَ": "الرَّحْمَانَ",
    "أُولَٰئِكَ": "أُلَائِكَ", "أُولَئِكَ": "أُلَائِكَ",
    "أُولُو": "أُلُو", "أُولِي": "أُلِي", "أُولَاتُ": "أُلَاتُ", "أُولَاتِ": "أُلَاتِ",
    "مِائَةٌ": "مِئَةٌ", "مِائَةٍ": "مِئَةٍ", "مِائَةَ": "مِئَةَ",
    "مِائَةُ": "مِئَةُ", "مِائَةِ": "مِئَةِ", "مِائَتَانِ": "مِئَتَانِ", "مِائَتَيْنِ": "مِئَتَيْنِ",
    "عَمْرُو": "عَمْرُ", "عَمْرٌو": "عَمْرٌ", "عَمْرٍو": "عَمْرٍ",
    "طٰهَ": "طَاهَا", "طَهَ": "طَاهَا",
    "دَاوُدُ": "دَاوُودُ", "دَاوُدَ": "دَاوُودَ", "دَاوُدِ": "دَاوُودِ",
}

_CLITIC_PREFIXES: Tuple[str, ...] = ("وَ", "فَ", "بِ", "كَ", "لِ", "أَ", "تَ")
_ALLAH_CLITICS: Dict[str, str] = {
    "وَا": "وَلْلَاه", "فَا": "فَلْلَاه", "بِا": "بِلْلَاه", "تَا": "تَلْلَاه",
    "وَٱ": "وَلْلَاه", "فَٱ": "فَلْلَاه", "بِٱ": "بِلْلَاه", "تَٱ": "تَلْلَاه",
}


def _canonicalize_word_diacritics(word: str) -> str:
    """Strip interior tatweel, sort each letter's diacritics canonically (SHADDA -> vowel -> dagger/sila),
    and normalize standard word-final tanwin-fath on alif/maqsura (صَبْراً / صَبْرَاً / هُدَىً -> صَبْرًا / هُدًى).
    """
    w = word.replace(TATWEEL_CH, "")
    letters: List[Tuple[str, List[str]]] = []
    cur_letter = ""
    cur_diacs: List[str] = []

    def _flush() -> None:
        if not cur_letter:
            return
        ordered: List[str] = []
        if cur_diacs:
            sh = [d for d in cur_diacs if d == SHADDA_CH]
            pv = [d for d in cur_diacs if d in PRIMARY_VOWELS]
            ex = [d for d in cur_diacs if d in (DAGGER_CH, SILA_W_CH, SILA_Y_CH)]
            if sh:
                ordered.append(SHADDA_CH)
            if pv:
                ordered.append(pv[0])
            if ex:
                ordered.append(ex[0])
        letters.append((cur_letter, ordered))

    for ch in w:
        if ch in DIACS:
            cur_diacs.append(ch)
        else:
            _flush()
            cur_letter = ch
            cur_diacs = []
    _flush()

    # Normalize word-final (C [optional FATHA]) + (ا/ى + TAN_F) -> (C + TAN_F) + (bare ا/ى)
    if len(letters) >= 2:
        last_ch, last_ds = letters[-1]
        prev_ch, prev_ds = letters[-2]
        if (
            last_ch in ("ا", "ى")
            and last_ds == [TAN_F]
            and prev_ch in LETTERS
            and prev_ch not in ("ا", "ى", "آ")
            and not (set(prev_ds) & {DAMMA_CH, KASRA_CH, SUKUN_CH, TAN_F, TAN_D, TAN_K})
        ):
            new_prev = [d for d in prev_ds if d == SHADDA_CH] + [TAN_F] + [
                d for d in prev_ds if d in (DAGGER_CH, SILA_W_CH, SILA_Y_CH)
            ]
            letters[-2] = (prev_ch, new_prev)
            letters[-1] = (last_ch, [])

    return "".join(ch + "".join(ds) for ch, ds in letters)


# Canonicalize every key & pattern at import time so Unicode diacritic ordering can never mismatch
LEXICAL_PHONETIC_OVERRIDES: Dict[str, str] = {
    _canonicalize_word_diacritics(k): _canonicalize_word_diacritics(v)
    for k, v in _RAW_LEXICAL_PHONETIC_OVERRIDES.items()
}
_LAKINNA_MAP: Tuple[Tuple[str, str], ...] = (
    (_canonicalize_word_diacritics("لَكِنَّ"), _canonicalize_word_diacritics("لَاكِنَّ")),
    (_canonicalize_word_diacritics("لٰكِنَّ"), _canonicalize_word_diacritics("لَاكِنَّ")),
    (_canonicalize_word_diacritics("لَكِنِّ"), _canonicalize_word_diacritics("لَاكِنِّ")),
    (_canonicalize_word_diacritics("لٰكِنِّ"), _canonicalize_word_diacritics("لَاكِنِّ")),
)
_ILAH_PREFIXES: Tuple[str, ...] = tuple(_canonicalize_word_diacritics(s) for s in ("إِلَه", "إِلٰه", "الْإِلَه", "الْإِلٰه"))
_RAHMAN_PREFIXES: Tuple[str, ...] = tuple(_canonicalize_word_diacritics(s) for s in ("الرَّحْمَن", "الرَّحْمٰن"))
_SAMAWAT_MAP: Tuple[Tuple[str, str], ...] = (
    (_canonicalize_word_diacritics("السَّمَوَات"), _canonicalize_word_diacritics("السَّمَاوَات")),
    (_canonicalize_word_diacritics("السَّمٰوَات"), _canonicalize_word_diacritics("السَّمَاوَات")),
    (_canonicalize_word_diacritics("لِلسَّمَوَات"), _canonicalize_word_diacritics("لِلسَّمَاوَات")),
    (_canonicalize_word_diacritics("لِلسَّمٰوَات"), _canonicalize_word_diacritics("لِلسَّمَاوَات")),
    (_canonicalize_word_diacritics("سَمَوَات"), _canonicalize_word_diacritics("سَمَاوَات")),
    (_canonicalize_word_diacritics("سَمٰوَات"), _canonicalize_word_diacritics("سَمَاوَات")),
)


def _expand_phonetic_word(raw_w: str) -> str:
    """Apply canonical diacritic normalization + classical Arabic phonetic spelling rules."""
    w = _canonicalize_word_diacritics(raw_w)
    if w in LEXICAL_PHONETIC_OVERRIDES:
        return LEXICAL_PHONETIC_OVERRIDES[w]

    skel = DIAC_STRIP_RE.sub("", w)

    # 1. Divine name اللَّه / اللَّهُمَّ (all diacritic variants: اللَّهِ, اللّٰهِ, اللّهِ, اللهِ, أَللَّهُ, and clitics)
    if skel in ("الله", "ٱلله"):
        tail = w[w.rfind("ه") + 1:]
        return "الْلَاه" + tail
    if skel == "ألله":
        tail = w[w.rfind("ه") + 1:]
        return "أَلْلَاه" + tail
    if skel in ("اللهم", "ٱللهم"):
        tail = w[w.rfind("ه") + 1:]
        return "الْلَاه" + tail
    if skel == "لله":
        tail = w[w.rfind("ه") + 1:]
        return "لِلْلَاه" + tail
    if skel in ("ولله", "فلله"):
        lead = w[:2] if len(w) >= 2 and w[1] in DIACS else (w[0] + FATHA_CH)
        tail = w[w.rfind("ه") + 1:]
        return lead + "لِلْلَاه" + tail
    if skel in ("والله", "فالله", "بالله", "تالله", "وٱلله", "فٱلله", "بٱلله", "تٱلله"):
        for pref, repl in _ALLAH_CLITICS.items():
            if w.startswith(pref):
                tail = w[w.rfind("ه") + 1:]
                return repl + tail
        # Unvocalized clitic fallback (e.g., واللهِ)
        c0 = skel[0]
        v0 = KASRA_CH if c0 == "ب" else FATHA_CH
        tail = w[w.rfind("ه") + 1:]
        return f"{c0}{v0}لْلَاه{tail}"

    # 2. Clitic-prefixed lexical overrides (e.g., وَهَذَا, بِهَذِهِ, كَذَلِكَ, وَلَكِنِّي, بِالرَّحْمَنِ, وَالسَّمَوَاتِ)
    for pref in _CLITIC_PREFIXES:
        if w.startswith(pref) and len(w) > len(pref) + 1:
            rest = w[len(pref):]
            if rest in LEXICAL_PHONETIC_OVERRIDES:
                return pref + LEXICAL_PHONETIC_OVERRIDES[rest]
            for lk_src, lk_dst in _LAKINNA_MAP:
                if rest.startswith(lk_src):
                    return pref + lk_dst + rest[len(lk_src):]
            for il in _ILAH_PREFIXES:
                if rest.startswith(il):
                    return pref + il[:-1] + "اه" + rest[len(il):]
            for rh in _RAHMAN_PREFIXES:
                if rest.startswith(rh):
                    return pref + _canonicalize_word_diacritics("الرَّحْمَان") + rest[len(rh):]
            for sm_src, sm_dst in _SAMAWAT_MAP:
                if rest.startswith(sm_src):
                    return pref + sm_dst + rest[len(sm_src):]

    # 3. Stem-level prefixes without clitics: لَكِنَّ/لَكِنِّ+pronoun, إِلَه+suffix, الرَّحْمَن, السَّمَوَات
    for lk_src, lk_dst in _LAKINNA_MAP:
        if w.startswith(lk_src):
            return lk_dst + w[len(lk_src):]
    for il in _ILAH_PREFIXES:
        if w.startswith(il):
            return il[:-1] + "اه" + w[len(il):]
    for rh in _RAHMAN_PREFIXES:
        if w.startswith(rh):
            return _canonicalize_word_diacritics("الرَّحْمَان") + w[len(rh):]
    for sm_src, sm_dst in _SAMAWAT_MAP:
        if w.startswith(sm_src):
            return sm_dst + w[len(sm_src):]

    return w


# Dangling definite articles / single-letter proclitics that cannot end a non-tadwir sadr
DANGLING_SADR_ENDS: FrozenSet[str] = frozenset({
    "ال", "وال", "فال", "بال", "كال", "لل", "ولل", "فلل",
    "و", "ف", "ب", "ك", "ل",
})


def _detect_corrupted_diacritics(text: str) -> Optional[str]:
    """Reject impossible Arabic vocalization (vowel on bare ا/ى, sukun+ا, consecutive sukuns, shadda+sukun)."""
    clean = NON_AR_RE.sub(" ", text.replace(TATWEEL_CH, "").strip())
    for raw_w in clean.split():
        # Check conflicting diacritics on the same letter BEFORE canonicalization drops extras
        cur_ch = ""
        cur_ds: List[str] = []

        def _check_letter(ch: str, ds: List[str]) -> Optional[str]:
            if not ch:
                return None
            pvs = [d for d in ds if d in PRIMARY_VOWELS]
            if len(set(pvs)) > 1:
                return f"conflicting_vowels:{raw_w}"
            if SHADDA_CH in ds and SUKUN_CH in ds:
                return f"shadda_with_sukun:{raw_w}"
            # Bare alif/alif-maqsura cannot carry fatha/damma/kasra/sukun/shadda (only tanwin-fath on اً)
            if ch in ("ا", "ى") and (set(ds) & {FATHA_CH, DAMMA_CH, KASRA_CH, SUKUN_CH, SHADDA_CH}):
                return f"vowel_on_bare_alif:{raw_w}"
            return None

        for c in raw_w:
            if c in DIACS:
                cur_ds.append(c)
            elif c in LETTERS:
                err = _check_letter(cur_ch, cur_ds)
                if err:
                    return err
                cur_ch = c
                cur_ds = []
        err = _check_letter(cur_ch, cur_ds)
        if err:
            return err

        # Check canonicalized graphemes: after valid word-final اً/ىً shifts to Cًا/Cًى,
        # bare ا/ى must carry NO vowel/tanwin/sukun/shadda (catches اٌ، اٍ، مُحَرَّقْاً).
        g = EvalArudVerifier._segment_word_graphemes(_canonicalize_word_diacritics(raw_w))
        n = len(g)
        for ch, ds in g:
            if ch in ("ا", "ى") and (
                ds & {FATHA_CH, DAMMA_CH, KASRA_CH, SUKUN_CH, SHADDA_CH, TAN_F, TAN_D, TAN_K}
            ):
                return f"vowel_on_bare_alif:{raw_w}"
        for i in range(n - 1):
            ch, ds = g[i]
            nch, nds = g[i + 1]
            if SUKUN_CH in ds and nch in ("ا", "ى") and not nds:
                # Allow silent alif-fariqa at word end after ـَوْا (e.g. رَأَوْا, دَعَوْا)
                if not (i + 1 == n - 1 and ch == "و" and nch == "ا"):
                    return f"sukun_before_alif:{raw_w}"
            if SUKUN_CH in ds and SUKUN_CH in nds and (i + 1 < n - 1):
                return f"double_sukun_interior:{raw_w}"
    return None


def _has_dangling_sadr_end(sadr: str) -> bool:
    """True if a non-tadwir sadr ends with a truncated article/proclitic (e.g., ال / وال / بال)."""
    words = [w for w in NON_AR_RE.sub(" ", sadr.strip()).split() if w]
    if not words:
        return False
    last_skel = DIAC_STRIP_RE.sub("", words[-1])
    return last_skel in DANGLING_SADR_ENDS


# =============================================================================
# Syllable-Weight Taf'ila Grammar (L=1, H=10, S=100)
#   فعولن   = L H H   (1 10 10)      | فعولُ  = L H L  (1 10 1)
#   مفاعيلن = L H H H (1 10 10 10)   | مفاعلن = L H L H (1 10 1 10) | مفاعيلُ = L H H L
#   مفاعلتن = L H L L H              | مفاعلتن(عصب) = L H H H
#   مستفعلن = H H L H                | متفعلن = L H L H | مستعلن = H L L H | متعلن = L L L H
#   متفاعلن = L L H L H              | متْفاعلن = H H L H
#   فاعلن   = H L H                  | فعلن   = L L H  | فعْلن = H H
#   فاعلاتن = H L H H                | فعلاتن = L L H H | فاعلاتُ = H L H L
#   مفعولات = H H H L                | مفعلات = H L H L | معولات = L H H L
# =============================================================================
FootSpec = Dict[str, str]  # weight_pattern -> Arabic taf'ila name

FT_FAULUN_HASHW: FootSpec = {"LHH": "فَعُولُنْ", "LHL": "فَعُولُ"}
FT_FAULUN_START: FootSpec = {"LHH": "فَعُولُنْ", "LHL": "فَعُولُ", "HH": "فَعْلُنْ(ثلم)"}
FT_FAULUN_END: FootSpec = {
    "LHH": "فَعُولُنْ", "LS": "فَعُولْ", "LH": "فَعُو", "H": "فَعْ", "LHL": "فَعُولُ"
}

FT_MAFAILUN_HASHW: FootSpec = {"LHHH": "مَفَاعِيلُنْ", "LHLH": "مَفَاعِلُنْ", "LHHL": "مَفَاعِيلُ"}
FT_HAZAJ_HASHW: FootSpec = {"LHHH": "مَفَاعِيلُنْ", "LHHL": "مَفَاعِيلُ"}
FT_TAWIL_END: FootSpec = {"LHHH": "مَفَاعِيلُنْ", "LHLH": "مَفَاعِلُنْ", "LHH": "فَعُولُنْ"}
FT_HAZAJ_END: FootSpec = {"LHHH": "مَفَاعِيلُنْ", "LHH": "فَعُولُنْ", "LHHL": "مَفَاعِيلُ"}

FT_MUFAALATUN: FootSpec = {"LHLLH": "مُفَاعَلَتُنْ", "LHHH": "مُفَاعَلْتُنْ"}
FT_WAFIR_END: FootSpec = {"LHH": "فَعُولُنْ"}

FT_MUSTAFILUN: FootSpec = {
    "HHLH": "مُسْتَفْعِلُنْ", "LHLH": "مُتَفْعِلُنْ", "HLLH": "مُسْتَعِلُنْ",
    "LLLH": "مُتَعِلُنْ(خبل)",
}
FT_MUSTAFILUN_RAJAZ: FootSpec = {
    "HHLH": "مُسْتَفْعِلُنْ", "LHLH": "مُتَفْعِلُنْ", "HLLH": "مُسْتَعِلُنْ", "LLLH": "مُتَعِلُنْ"
}
FT_RAJAZ_END: FootSpec = {
    "HHLH": "مُسْتَفْعِلُنْ", "LHLH": "مُتَفْعِلُنْ", "HLLH": "مُسْتَعِلُنْ",
    "LLLH": "مُتَعِلُنْ", "HHH": "مُسْتَفْعِلْ", "LHH": "مُتَفْعِلْ", "HHLS": "مُسْتَفْعِلَانْ",
}

FT_FAILUN_HASHW: FootSpec = {"HLH": "فَاعِلُنْ", "LLH": "فَعِلُنْ"}
FT_BASIT_END: FootSpec = {"LLH": "فَعِلُنْ", "HH": "فَعْلُنْ", "HLH": "فَاعِلُنْ"}
FT_BASIT_MAJZU_END: FootSpec = {
    "HHLH": "مُسْتَفْعِلُنْ", "HHH": "مَفْعُولُنْ", "LHLH": "مُتَفْعِلُنْ",
    "LHH": "فَعُولُنْ", "HHLS": "مُسْتَفْعِلَانْ",
}

FT_MUTAFAILUN: FootSpec = {
    "LLHLH": "مُتَفَاعِلُنْ", "HHLH": "مُتْفَاعِلُنْ",
    "LHLH": "مُفَاعِلُنْ(وقص)", "HLLH": "مُتْفَعِلُنْ(خزل)",
}
FT_KAMIL_END: FootSpec = {
    "LLHLH": "مُتَفَاعِلُنْ", "HHLH": "مُتْفَاعِلُنْ",
    "LLHH": "مُتَفَاعِلْ", "HHH": "مُتْفَاعِلْ",
    "LLH": "مُتَفَا", "HH": "مُتْفَا",
    "LLHLS": "مُتَفَاعِلَانْ", "HHLS": "مُتْفَاعِلَانْ",
}
FT_KAMIL_MAJZU_END: FootSpec = {
    "LLHLH": "مُتَفَاعِلُنْ", "HHLH": "مُتْفَاعِلُنْ",
    "LLHLHH": "مُتَفَاعِلَاتُنْ", "HHLHH": "مُتْفَاعِلَاتُنْ",
    "LLHLS": "مُتَفَاعِلَانْ", "HHLS": "مُتْفَاعِلَانْ",
    "LLHH": "مُتَفَاعِلْ", "HHH": "مُتْفَاعِلْ",
}

FT_FAILATUN: FootSpec = {"HLHH": "فَاعِلَاتُنْ", "LLHH": "فَعِلَاتُنْ"}
FT_FAILATUN_KAF: FootSpec = {
    "HLHH": "فَاعِلَاتُنْ", "LLHH": "فَعِلَاتُنْ",
    "HLHL": "فَاعِلَاتُ", "LLHL": "فَعِلَاتُ(شكل)",
}
FT_RAMAL_END: FootSpec = {
    "HLHH": "فَاعِلَاتُنْ", "LLHH": "فَعِلَاتُنْ",
    "HLH": "فَاعِلُنْ", "LLH": "فَعِلُنْ",
    "HLS": "فَاعِلَاتْ", "LLS": "فَعِلَاتْ", "HH": "فَعْلُنْ",
    "HLHS": "فَاعِلَاتَانْ", "LLHS": "فَعِلَاتَانْ",
}
FT_MADID_END: FootSpec = {
    "HLHH": "فَاعِلَاتُنْ", "LLHH": "فَعِلَاتُنْ",
    "HLH": "فَاعِلُنْ", "LLH": "فَعِلُنْ",
    "HH": "فَعْلُنْ", "HLS": "فَاعِلَانْ", "LLS": "فَعِلَانْ", "HLHL": "فَاعِلَاتُ",
}
# In Khafif & Mujtath, مُسْتَفْعِ لُنْ contains a separated watad (تَفْعِ), so طيّ (HLLH) is forbidden by Al-Khalil.
# Classical كفّ (HHLL) and شكل (LHLL) are allowed only in classical mode (allow_rare_zihafat=True).
FT_KHAFIF_MID: FootSpec = {
    "HHLH": "مُسْتَفْعِ لُنْ", "LHLH": "مُتَفْعِ لُنْ",
    "HHLL": "مُسْتَفْعِ لُ(كف)", "LHLL": "مُتَفْعِ لُ(شكل)",
}
FT_KHAFIF_END: FootSpec = {
    "HLHH": "فَاعِلَاتُنْ", "LLHH": "فَعِلَاتُنْ",
    "HHH": "فَالَاتُنْ(تشعيث)", "HH": "فَالُنْ", "HLH": "فَاعِلُنْ", "LLH": "فَعِلُنْ",
}

# Rare/heavy classical Khalil zihafat allowed in classical verifier mode (allow_rare_zihafat=True)
# and excluded in strict generation mode (allow_rare_zihafat=False).
RARE_ZIHAF_MARKERS: Tuple[str, ...] = ("(شكل)", "(كف)", "(خبل)", "(وقص)", "(خزل)")

FT_SARI_END: FootSpec = {
    "HLH": "فَاعِلُنْ", "HLS": "فَاعِلَانْ", "HH": "فَعْلُنْ",
    "LLH": "فَعِلُنْ", "LLS": "فَعِلَانْ", "HS": "فَعْلَانْ", "HL": "فَاعِلُ",
}

FT_MAFULATU: FootSpec = {"HHHL": "مَفْعُولَاتُ", "HLHL": "مَفْعُلَاتُ", "LHHL": "مَعُولَاتُ", "LLHL": "مَعُلَاتُ(خبل)"}
FT_MUNSARIH_END: FootSpec = {"HLLH": "مُفْتَعِلُنْ", "HHH": "مَفْعُولُنْ", "HHLH": "مُسْتَفْعِلُنْ", "LHLH": "مُتَفْعِلُنْ"}

FT_MUDARI_END: FootSpec = {"HLHH": "فَاعِ لَاتُنْ", "HLHL": "فَاعِ لَاتُ", "HLH": "فَاعِ لُنْ"}
FT_MUQTADAB_END: FootSpec = {"HLLH": "مُفْتَعِلُنْ", "HHLH": "مُسْتَفْعِلُنْ", "LHLH": "مُتَفْعِلُنْ"}
FT_MUJTATH_END: FootSpec = {
    "HLHH": "فَاعِلَاتُنْ", "LLHH": "فَعِلَاتُنْ",
    "HHH": "فَالَاتُنْ(تشعيث)", "HH": "فَالُنْ", "HLS": "فَاعِلَاتْ", "HLHL": "فَاعِلَاتُ",
}

FT_MUTADARAK_FOOT: FootSpec = {"HLH": "فَاعِلُنْ", "LLH": "فَعِلُنْ", "HH": "فَعْلُنْ"}
FT_MUTADARAK_END: FootSpec = {
    "HLH": "فَاعِلُنْ", "LLH": "فَعِلُنْ", "HH": "فَعْلُنْ",
    "HLS": "فَاعِلَانْ", "LLS": "فَعِلَانْ", "HS": "فَعْلَانْ",
}

# Lattice Grammar Definition for all 16 Khalil meters (kept backward-compatible):
# meter_id -> (arabic_name, list_of_variants_each_is_list_of_FootSpec)
METER_LATTICE_GRAMMAR: Dict[str, Tuple[str, List[List[FootSpec]]]] = {
    "tawil": ("الطويل", [[FT_FAULUN_START, FT_MAFAILUN_HASHW, FT_FAULUN_HASHW, FT_TAWIL_END]]),
    "madid": ("المديد", [[FT_FAILATUN_KAF, FT_FAILUN_HASHW, FT_MADID_END]]),
    "basit": (
        "البسيط",
        [
            [FT_MUSTAFILUN, FT_FAILUN_HASHW, FT_MUSTAFILUN, FT_BASIT_END],
            [FT_MUSTAFILUN, FT_FAILUN_HASHW, FT_BASIT_MAJZU_END],
        ],
    ),
    "wafir": (
        "الوافر",
        [
            [FT_MUFAALATUN, FT_MUFAALATUN, FT_WAFIR_END],
            [FT_MUFAALATUN, FT_MUFAALATUN],
        ],
    ),
    "kamil": (
        "الكامل",
        [
            [FT_MUTAFAILUN, FT_MUTAFAILUN, FT_KAMIL_END],
            [FT_MUTAFAILUN, FT_KAMIL_MAJZU_END],
        ],
    ),
    "hazaj": ("الهزج", [[FT_HAZAJ_HASHW, FT_HAZAJ_END]]),
    "rajaz": (
        "الرجز",
        [
            [FT_MUSTAFILUN_RAJAZ, FT_MUSTAFILUN_RAJAZ, FT_RAJAZ_END],
            [FT_MUSTAFILUN_RAJAZ, FT_RAJAZ_END],
        ],
    ),
    "ramal": (
        "الرمل",
        [
            [FT_FAILATUN_KAF, FT_FAILATUN_KAF, FT_RAMAL_END],
            [FT_FAILATUN_KAF, FT_RAMAL_END],
        ],
    ),
    "sari": ("السريع", [[FT_MUSTAFILUN, FT_MUSTAFILUN, FT_SARI_END]]),
    "munsarih": ("المنسرح", [[FT_MUSTAFILUN, FT_MAFULATU, FT_MUNSARIH_END]]),
    "khafif": (
        "الخفيف",
        [
            [FT_FAILATUN_KAF, FT_KHAFIF_MID, FT_KHAFIF_END],
            [FT_FAILATUN_KAF, FT_KHAFIF_MID],
        ],
    ),
    "mudari": ("المضارع", [[FT_MAFAILUN_HASHW, FT_MUDARI_END]]),
    "muqtadab": ("المقتضب", [[FT_MAFULATU, FT_MUQTADAB_END]]),
    "mujtath": ("المجتث", [[FT_KHAFIF_MID, FT_MUJTATH_END]]),
    "mutaqarib": (
        "المتقارب",
        [
            [FT_FAULUN_START, FT_FAULUN_HASHW, FT_FAULUN_HASHW, FT_FAULUN_END],
            [FT_FAULUN_START, FT_FAULUN_HASHW, FT_FAULUN_END],
        ],
    ),
    "mutadarak": (
        "المتدارك",
        [
            [FT_MUTADARAK_FOOT, FT_MUTADARAK_FOOT, FT_MUTADARAK_FOOT, FT_MUTADARAK_END],
            [FT_MUTADARAK_FOOT, FT_MUTADARAK_FOOT, FT_MUTADARAK_END],
        ],
    ),
}


@dataclass(frozen=True)
class KhalilVariantRule:
    """Classical Khalil (Arud, Darb) rules and canonical darb classes for one meter variant."""

    name: str                                    # "tam" | "majzu"
    arud_to_darbs: Dict[str, FrozenSet[str]]     # strict non-tasri' valid arud_pat -> allowed darb_pats
    darb_classes: Dict[str, str]                 # darb_pat -> canonical darb class (for poem unity)
    classical_extra_arud_to_darbs: Dict[str, FrozenSet[str]] = field(default_factory=dict)

    @property
    def valid_aruds(self) -> FrozenSet[str]:
        return frozenset(self.arud_to_darbs.keys())

    @property
    def valid_darbs(self) -> FrozenSet[str]:
        return frozenset(self.darb_classes.keys())

    def pair_ok(
        self,
        arud_pat: str,
        darb_pat: str,
        is_tasri: bool = False,
        allow_rare: bool = False,
    ) -> bool:
        if darb_pat not in self.darb_classes:
            return False
        allowed_darbs = self.arud_to_darbs.get(arud_pat)
        if allowed_darbs is not None and darb_pat in allowed_darbs:
            return True
        if allow_rare:
            extra_darbs = self.classical_extra_arud_to_darbs.get(arud_pat)
            if extra_darbs is not None and darb_pat in extra_darbs:
                return True
        if is_tasri and arud_pat in self.darb_classes:
            # Under Tasri', the arud may adopt the darb's canonical class (usually identical pattern)
            return self.darb_classes[arud_pat] == self.darb_classes[darb_pat]
        return False


def _p(pats: Sequence[str]) -> FrozenSet[str]:
    return frozenset(pats)


# Strict Khalil (Arud -> allowed Darbs) & canonical Darb-class mapping for every variant
# of all 16 meters (indexed to match METER_LATTICE_GRAMMAR[meter][1]).
KHALIL_VARIANT_RULES: Dict[str, List[KhalilVariantRule]] = {
    "tawil": [
        KhalilVariantRule(
            name="tam",
            # Tawil has ONE mandatory maqbud arud (مَفَاعِلُنْ = LHLH) outside tasri',
            # pairing with the 3 classical darbs: sahih (LHHH), maqbud (LHLH), mahdhuf (LHH).
            arud_to_darbs={"LHLH": _p(("LHHH", "LHLH", "LHH"))},
            darb_classes={"LHHH": "sahih", "LHLH": "maqbud", "LHH": "mahdhuf"},
        ),
    ],
    "madid": [
        KhalilVariantRule(
            name="majzu",
            arud_to_darbs={
                "HLHH": _p(("HLHH", "LLHH")),
                "LLHH": _p(("HLHH", "LLHH")),
                "HLH": _p(("HLH", "LLH", "HLS", "LLS", "HH")),
                "LLH": _p(("HLH", "LLH", "HLS", "LLS", "HH")),
            },
            darb_classes={
                "HLHH": "sahih", "LLHH": "sahih",
                "HLH": "mahdhuf", "LLH": "mahdhuf",
                "HLS": "maqsur", "LLS": "maqsur",
                "HH": "abtar",
            },
        ),
    ],
    "basit": [
        KhalilVariantRule(
            name="tam",
            # Basit tam has ONE mandatory makhbun arud (فَعِلُنْ = LLH) outside tasri',
            # pairing with the 2 classical darbs: makhbun (LLH) or maqtu (HH).
            arud_to_darbs={"LLH": _p(("LLH", "HH"))},
            darb_classes={"LLH": "makhbun", "HH": "maqtu", "HLH": "sahih_tasri"},
        ),
        KhalilVariantRule(
            name="majzu",
            arud_to_darbs={
                "HHLH": _p(("HHLH", "LHLH", "HHH", "HHLS")),
                "LHLH": _p(("HHLH", "LHLH", "HHH", "HHLS")),
                "HHH": _p(("HHH", "LHH")),
                "LHH": _p(("LHH", "HHH")),
            },
            darb_classes={
                "HHLH": "sahih", "LHLH": "sahih",
                "HHH": "maqtu", "LHH": "mukhalla",
                "HHLS": "mudhayyal",
            },
        ),
    ],
    "wafir": [
        KhalilVariantRule(
            name="tam",
            # Wafir tam has ONE classical darb: maqtuf (فَعُولُنْ = LHH).
            arud_to_darbs={"LHH": _p(("LHH",))},
            darb_classes={"LHH": "maqtuf"},
        ),
        KhalilVariantRule(
            name="majzu",
            arud_to_darbs={
                "LHLLH": _p(("LHLLH", "LHHH")),
                "LHHH": _p(("LHLLH", "LHHH")),
            },
            darb_classes={"LHLLH": "sahih", "LHHH": "sahih"},
        ),
    ],
    "kamil": [
        KhalilVariantRule(
            name="tam",
            arud_to_darbs={
                "LLHLH": _p(("LLHLH", "HHLH", "LLHH", "HHH", "HH")),
                "HHLH": _p(("LLHLH", "HHLH", "LLHH", "HHH", "HH")),
                # العروض الحذّاء (مُتَفَا = LLH) لا تُضمر قياساً خارج التصريع
                "LLH": _p(("LLH", "HH")),
            },
            darb_classes={
                "LLHLH": "sahih", "HHLH": "sahih",
                "LLHH": "maqtu", "HHH": "maqtu",
                "LLH": "ahadhdh", "HH": "ahadhdh",
                "LLHLS": "mudhayyal", "HHLS": "mudhayyal",
            },
        ),
        KhalilVariantRule(
            name="majzu",
            arud_to_darbs={
                "LLHLH": _p(("LLHLH", "HHLH", "LLHLHH", "HHLHH", "LLHLS", "HHLS", "LLHH", "HHH")),
                "HHLH": _p(("LLHLH", "HHLH", "LLHLHH", "HHLHH", "LLHLS", "HHLS", "LLHH", "HHH")),
            },
            darb_classes={
                "LLHLH": "sahih", "HHLH": "sahih",
                "LLHLHH": "muraffal", "HHLHH": "muraffal",
                "LLHLS": "mudhayyal", "HHLS": "mudhayyal",
                "LLHH": "maqtu", "HHH": "maqtu",
            },
        ),
    ],
    "hazaj": [
        KhalilVariantRule(
            name="majzu",
            arud_to_darbs={
                "LHHH": _p(("LHHH", "LHH")),
                "LHHL": _p(("LHHH", "LHH")),
            },
            darb_classes={"LHHH": "sahih", "LHH": "mahdhuf"},
        ),
    ],
    "rajaz": [
        KhalilVariantRule(
            name="tam",
            arud_to_darbs={
                p: _p(("HHLH", "LHLH", "HLLH", "LLLH", "HHH", "LHH", "HHLS"))
                for p in ("HHLH", "LHLH", "HLLH", "LLLH")
            },
            darb_classes={
                "HHLH": "sahih", "LHLH": "sahih", "HLLH": "sahih", "LLLH": "sahih",
                "HHH": "maqtu", "LHH": "maqtu",
                "HHLS": "mudhayyal",
            },
        ),
        KhalilVariantRule(
            name="majzu",
            arud_to_darbs={
                p: _p(("HHLH", "LHLH", "HLLH", "LLLH", "HHH", "LHH", "HHLS"))
                for p in ("HHLH", "LHLH", "HLLH", "LLLH")
            },
            darb_classes={
                "HHLH": "sahih", "LHLH": "sahih", "HLLH": "sahih", "LLLH": "sahih",
                "HHH": "maqtu", "LHH": "maqtu",
                "HHLS": "mudhayyal",
            },
        ),
    ],
    "ramal": [
        KhalilVariantRule(
            name="tam",
            # Ramal tam arud is mahdhuf (فَاعِلُنْ / فَعِلُنْ) outside tasri'
            arud_to_darbs={
                "HLH": _p(("HLHH", "LLHH", "HLH", "LLH", "HLS", "LLS")),
                "LLH": _p(("HLHH", "LLHH", "HLH", "LLH", "HLS", "LLS")),
            },
            darb_classes={
                "HLHH": "sahih", "LLHH": "sahih",
                "HLH": "mahdhuf", "LLH": "mahdhuf",
                "HLS": "maqsur", "LLS": "maqsur",
            },
        ),
        KhalilVariantRule(
            name="majzu",
            arud_to_darbs={
                "HLHH": _p(("HLHH", "LLHH", "HLH", "LLH", "HLS", "LLS", "HLHS", "LLHS")),
                "LLHH": _p(("HLHH", "LLHH", "HLH", "LLH", "HLS", "LLS", "HLHS", "LLHS")),
            },
            darb_classes={
                "HLHH": "sahih", "LLHH": "sahih",
                "HLH": "mahdhuf", "LLH": "mahdhuf",
                "HLS": "maqsur", "LLS": "maqsur",
                "HLHS": "musabbagh", "LLHS": "musabbagh",
            },
        ),
    ],
    "sari": [
        KhalilVariantRule(
            name="tam",
            arud_to_darbs={
                "HLH": _p(("HLH", "HLS", "LLH", "LLS", "HH")),
                "LLH": _p(("HLH", "HLS", "LLH", "LLS", "HH")),
            },
            darb_classes={
                "HLH": "maksuf", "LLH": "maksuf",
                "HLS": "mawquf", "LLS": "mawquf",
                "HH": "aslam", "HS": "aslam_mudhayyal",
            },
        ),
    ],
    "munsarih": [
        KhalilVariantRule(
            name="tam",
            arud_to_darbs={
                "HLLH": _p(("HLLH", "HHH")),
                "HHLH": _p(("HLLH", "HHH", "HHLH")),
            },
            darb_classes={"HLLH": "matwi", "HHH": "maqtu", "HHLH": "sahih"},
        ),
    ],
    "khafif": [
        KhalilVariantRule(
            name="tam",
            # Strict mode locks sahih arud -> sahih darb and mahdhuf arud -> mahdhuf darb.
            # Classical mode (allow_rare_zihafat=True) also permits Khalil's 1st-arud 2nd-darb
            # (sahih arud فَاعِلَاتُنْ + mahdhuf darb فَاعِلُنْ).
            arud_to_darbs={
                "HLHH": _p(("HLHH", "LLHH", "HHH")),
                "LLHH": _p(("HLHH", "LLHH", "HHH")),
                "HHH": _p(("HLHH", "LLHH", "HHH")),
                "HLH": _p(("HLH", "LLH")),
                "LLH": _p(("HLH", "LLH")),
            },
            darb_classes={
                "HLHH": "sahih", "LLHH": "sahih", "HHH": "sahih",
                "HLH": "mahdhuf", "LLH": "mahdhuf",
            },
            classical_extra_arud_to_darbs={
                "HLHH": _p(("HLH", "LLH")),
                "LLHH": _p(("HLH", "LLH")),
            },
        ),
        KhalilVariantRule(
            name="majzu",
            arud_to_darbs={
                "HHLH": _p(("HHLH", "LHLH")),
                "LHLH": _p(("HHLH", "LHLH")),
            },
            darb_classes={"HHLH": "sahih", "LHLH": "sahih"},
        ),
    ],
    "mudari": [
        KhalilVariantRule(
            name="majzu",
            arud_to_darbs={"HLHH": _p(("HLHH",))},
            darb_classes={"HLHH": "sahih"},
        ),
    ],
    "muqtadab": [
        KhalilVariantRule(
            name="majzu",
            arud_to_darbs={"HLLH": _p(("HLLH",))},
            darb_classes={"HLLH": "matwi"},
        ),
    ],
    "mujtath": [
        KhalilVariantRule(
            name="majzu",
            arud_to_darbs={
                "HLHH": _p(("HLHH", "LLHH", "HHH")),
                "LLHH": _p(("HLHH", "LLHH", "HHH")),
            },
            darb_classes={"HLHH": "sahih", "LLHH": "sahih", "HHH": "sahih"},
        ),
    ],
    "mutaqarib": [
        KhalilVariantRule(
            name="tam",
            # Classical Khalil rule: mahdhuf arud (فَعُو = LH) pairs ONLY with mahdhuf (LH) or abtar (H),
            # never with sahih (LHH) or maqsur (LS).
            arud_to_darbs={
                "LHH": _p(("LHH", "LS", "LH", "H")),
                "LHL": _p(("LHH", "LS", "LH", "H")),
                "LH": _p(("LH", "H")),
            },
            darb_classes={
                "LHH": "sahih", "LS": "maqsur", "LH": "mahdhuf", "H": "abtar",
            },
        ),
        KhalilVariantRule(
            name="majzu",
            arud_to_darbs={"LH": _p(("LH", "H"))},
            darb_classes={"LH": "mahdhuf", "H": "abtar"},
        ),
    ],
    "mutadarak": [
        KhalilVariantRule(
            name="tam",
            arud_to_darbs={
                p: _p(("HLH", "LLH", "HH", "HLS", "LLS", "HS"))
                for p in ("HLH", "LLH", "HH")
            },
            darb_classes={
                "HLH": "sahih_khabab", "LLH": "sahih_khabab", "HH": "sahih_khabab",
                "HLS": "mudhayyal", "LLS": "mudhayyal", "HS": "mudhayyal",
            },
        ),
        KhalilVariantRule(
            name="majzu",
            arud_to_darbs={
                p: _p(("HLH", "LLH", "HH", "HLS", "LLS", "HS"))
                for p in ("HLH", "LLH", "HH")
            },
            darb_classes={
                "HLH": "sahih_khabab", "LLH": "sahih_khabab", "HH": "sahih_khabab",
                "HLS": "mudhayyal", "LLS": "mudhayyal", "HS": "mudhayyal",
            },
        ),
    ],
}

EVAL_METER_RANKING: List[str] = [
    "tawil", "basit", "wafir", "kamil", "khafif", "mutaqarib", "ramal",
    "munsarih", "sari", "madid", "rajaz", "mutadarak", "hazaj",
    "mujtath", "muqtadab", "mudari",
]

# Al-Khalil ibn Ahmad's Five Prosodic Circles (دوائر الخليل الخمس)
KHALIL_CIRCLES: Dict[str, str] = {
    "tawil": "دائرة المختلف",
    "madid": "دائرة المختلف",
    "basit": "دائرة المختلف",
    "wafir": "دائرة المؤتلف",
    "kamil": "دائرة المؤتلف",
    "hazaj": "دائرة المجتلب",
    "rajaz": "دائرة المجتلب",
    "ramal": "دائرة المجتلب",
    "sari": "دائرة المشتبه",
    "munsarih": "دائرة المشتبه",
    "khafif": "دائرة المشتبه",
    "mudari": "دائرة المشتبه",
    "muqtadab": "دائرة المشتبه",
    "mujtath": "دائرة المشتبه",
    "mutaqarib": "دائرة المتفق",
    "mutadarak": "دائرة المتفق",
}

HARAKA_AR: Dict[str, str] = {
    "fatha": "فتحة (نصب)",
    "damma": "ضمة (رفع)",
    "kasra": "كسرة (جر)",
    "sukun": "سكون (تقييد)",
}

# Classical Khalil zihafat / ilal label per taf'ila name
TAFILA_ZIHAF_DEFAULT: Dict[str, str] = {
    "فَعُولُنْ": "سالمة",
    "فَعُولُ": "قبض",
    "فَعْلُنْ(ثلم)": "ثلم",
    "فَعُولْ": "قصر",
    "فَعُو": "حذف",
    "فَعْ": "بتر",
    "فَعُولَانْ": "تذييل",
    "مَفَاعِيلُنْ": "سالمة",
    "مَفَاعِلُنْ": "قبض",
    "مَفَاعِيلُ": "كف",
    "مَفَاعِيلْ": "قصر",
    "مُفَاعَلَتُنْ": "سالمة",
    "مُفَاعَلْتُنْ": "عصب",
    "مُسْتَفْعِلُنْ": "سالمة",
    "مُتَفْعِلُنْ": "خبن",
    "مُسْتَعِلُنْ": "طي",
    "مُتَعِلُنْ": "خبل",
    "مُتَعِلُنْ(خبل)": "خبل (زحاف نادر)",
    "مُسْتَفْعِلْ": "قطع",
    "مُتَفْعِلْ": "خبن وقطع",
    "مُسْتَفْعِلَانْ": "تذييل",
    "مَفْعُولُنْ": "قطع",
    "فَاعِلُنْ": "سالمة",
    "فَعِلُنْ": "خبن",
    "فَعْلُنْ": "قطع",
    "فَعْلَانْ": "قطع وتذييل",
    "مُتَفَاعِلُنْ": "سالمة",
    "مُتْفَاعِلُنْ": "إضمار",
    "مُفَاعِلُنْ(وقص)": "وقص (زحاف نادر)",
    "مُتْفَعِلُنْ(خزل)": "خزل (زحاف نادر)",
    "مُتَفَاعِلْ": "قطع",
    "مُتْفَاعِلْ": "إضمار وقطع",
    "مُتَفَا": "حذذ",
    "مُتْفَا": "حذذ وإضمار",
    "مُتَفَاعِلَانْ": "تذييل",
    "مُتْفَاعِلَانْ": "إضمار وتذييل",
    "مُتَفَاعِلَاتُنْ": "ترفيل",
    "مُتْفَاعِلَاتُنْ": "إضمار وترفيل",
    "فَاعِلَاتُنْ": "سالمة",
    "فَعِلَاتُنْ": "خبن",
    "فَاعِلَاتُ": "كف",
    "فَعِلَاتُ(شكل)": "شكل (زحاف نادر)",
    "فَاعِلَاتْ": "قصر",
    "فَعِلَاتْ": "خبن وقصر",
    "فَاعِلَاتَانْ": "تسبيغ",
    "فَعِلَاتَانْ": "خبن وتسبيغ",
    "فَاعِلَانْ": "قصر",
    "فَعِلَانْ": "خبن وقصر",
    "مُسْتَفْعِ لُنْ": "سالمة",
    "مُتَفْعِ لُنْ": "خبن",
    "مُسْتَفْعِ لُ(كف)": "كف (زحاف نادر)",
    "مُتَفْعِ لُ(شكل)": "شكل (زحاف نادر)",
    "مُسْتَعِ لُنْ": "طي",
    "فَالَاتُنْ(تشعيث)": "تشعيث",
    "فَالُنْ": "حذف وتشعيث",
    "مَفْعُولَاتُ": "سالمة",
    "مَفْعُلَاتُ": "طي",
    "مَعُولَاتُ": "خبن",
    "مَعُلَاتُ(خبل)": "خبل (زحاف نادر)",
    "مُفْتَعِلُنْ": "طي",
    "فَاعِ لَاتُنْ": "سالمة",
    "فَاعِ لَاتُ": "كف",
    "فَاعِ لُنْ": "حذف",
    "فَاعِلُ": "كشف",
}


def classify_tafila_zihaf(tafila: str, meter: Optional[str], is_end: bool = False) -> str:
    """Return exact Khalil zihaf/illa label, accounting for meter-specific derived end feet."""
    if is_end:
        if meter in ("tawil", "hazaj") and tafila == "فَعُولُنْ":
            return "حذف (مفاعي)"
        if meter == "wafir" and tafila == "فَعُولُنْ":
            return "قطف"
        if meter == "wafir" and tafila == "فَعُولَانْ":
            return "قطف وتذييل"
        if meter in ("ramal", "madid", "khafif") and tafila == "فَاعِلُنْ":
            return "حذف"
        if meter in ("ramal", "madid", "khafif") and tafila == "فَعِلُنْ":
            return "حذف وخبن"
        if meter in ("ramal", "madid") and tafila == "فَعْلُنْ":
            return "بتر"
        if meter == "sari" and tafila == "فَاعِلُنْ":
            return "طي وكشف"
        if meter == "sari" and tafila == "فَعِلُنْ":
            return "خبل وكشف"
        if meter == "sari" and tafila == "فَعْلُنْ":
            return "صلم"
        if meter == "basit" and tafila == "فَعُولُنْ":
            return "خلع (خبن وقطع)"
    return TAFILA_ZIHAF_DEFAULT.get(tafila, "جائزة")


def weights_to_khalil_symbols(weights: str) -> Tuple[str, str]:
    """Convert L/H/S weights into (Khalil '/0' binary notation, classical 'ᴗ —' rhythmic notation)."""
    slash_map = {"L": "/", "H": "/0", "S": "/00"}
    rhythm_map = {"L": "ᴗ", "H": "—", "S": "—ْ"}
    return (
        "".join(slash_map.get(c, "") for c in weights),
        "".join(rhythm_map.get(c, "") for c in weights),
    )


def vocalization_ratio(text: str) -> float:
    """Fraction of vocalizable Arabic letters carrying an explicit diacritic (0.0 .. 1.0)."""
    clean = NON_AR_RE.sub("", text.replace(TATWEEL_CH, ""))
    if not clean:
        return 0.0
    g = EvalArudVerifier._segment_word_graphemes(clean)
    vocalizable = 0
    vocalized = 0
    for idx, (ch, ds) in enumerate(g):
        # Bare madd letters ا/ى/و/ي and hamzat wasl ا/ٱ naturally have no diacritic
        if ch in ("ا", "ى", "ٱ") and not ds:
            continue
        if ch in ("و", "ي") and not ds and idx > 0:
            prev_ds = g[idx - 1][1]
            if (ch == "و" and DAMMA_CH in prev_ds) or (ch == "ي" and KASRA_CH in prev_ds):
                continue
        vocalizable += 1
        if ds:
            vocalized += 1
    if vocalizable == 0:
        return 0.0
    return round(vocalized / vocalizable, 3)


@dataclass
class EvalVerifyResult:
    valid: bool
    detected_meter: Optional[str]
    detected_meter_ar: Optional[str]
    all_matched_meters: List[str]
    sadr_weights: str
    ajuz_weights: str
    sadr_tafail: List[str]
    ajuz_tafail: List[str]
    rawi: Optional[str]
    rawi_haraka: Optional[str]
    ridf: Optional[str]
    min_edit_distance: int
    notes: List[str] = field(default_factory=list)
    variant: Optional[str] = None
    arud_tafila: Optional[str] = None
    darb_tafila: Optional[str] = None
    darb_class: Optional[str] = None
    is_tasri: bool = False
    khalil_circle: Optional[str] = None
    sadr_arud_writing: str = ""
    ajuz_arud_writing: str = ""
    sadr_symbols: str = ""
    ajuz_symbols: str = ""
    sadr_zihafat: List[str] = field(default_factory=list)
    ajuz_zihafat: List[str] = field(default_factory=list)
    qafiya_info: Dict[str, object] = field(default_factory=dict)
    prosody_score: int = 0
    vocalization_ratio: float = 1.0
    closest_meter: Optional[str] = None
    diagnosis: List[str] = field(default_factory=list)


@dataclass
class PoemVerifyResult:
    """Full poem-level prosodic & qafiya verification report."""

    valid: bool
    meter: Optional[str]
    meter_ar: Optional[str]
    variant: Optional[str]
    rawi: Optional[str]
    rawi_haraka: Optional[str]
    ridf: Optional[str]
    darb_class: Optional[str]
    darb_tafila: Optional[str]
    num_bayts: int
    valid_bayts: int
    meter_consistent: bool
    darb_consistent: bool
    rawi_consistent: bool
    iqwaa_detected: bool
    sinad_ridf_detected: bool
    itaa_detected: bool
    ha_wasl_consistent: bool
    bayt_results: List[EvalVerifyResult] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    sinad_tasis_detected: bool = False
    sinad_tawjih_detected: bool = False
    khalil_circle: Optional[str] = None
    qafiya_info: Dict[str, object] = field(default_factory=dict)


def _norm_rhyme_word(word: str) -> str:
    """Normalize a rhyme word for Itaa (إيطاء) detection.

    Handles:
      1. Imperfect verb person prefixes (أ/ي/ت/ن) across ALL verb shapes — sound Form I/IV/VII/VIII/X
         (أَحْتَكِمُ/نَحْتَكِمُ/وَيَحْتَكِمُ -> v:حتكم), Form II/V (أُقَدِّمُ/نُقَدِّمُ), Form III/VI (أُسَاجِلُ/نُسَاجِلُ),
         hollow verbs (أَقُولُ/يَقُولُ/نَقُولُ, أَسِيرُ/يَسِيرُ), and doubled verbs (أَرُدُّ/يَرُدُّ/أَحُبُّ/يَحُبُّ).
      2. Single and stacked noun proclitics (وبال/فبال/وكال/فكال/ولل/فلل/وال/فال/بال/كال/لل/ال/وب/فب/وك/فك/ول/فل/و/ف/ب/ل/ك)
         so الْمَجْدِ / بِالْمَجْدِ / وَبِالْمَجْدِ / لِلْمَجْدِ all map to the same stem.
      3. Trailing non-root pronoun hā'-wasl (نَصْرُهُ / نَصْرُهَا -> نصر) so swapping ـهُ for ـهَا cannot bypass Itaa.
    """
    raw = word.strip(PUNCT_STRIP)
    canon = _canonicalize_word_diacritics(raw)
    g = EvalArudVerifier._segment_word_graphemes(canon)
    w_bare = DIAC_STRIP_RE.sub("", raw)
    is_root_ha = _is_root_ha_word(w_bare)

    # Strip trailing non-root pronoun hā'-wasl (ـهُ / ـهِ / ـهَا) on grapheme list FIRST
    # so both nouns (نَصْرُهُ / نَصْرُهَا -> نَصْرُ) and verbs (يَنْصُرُهُ / أَنْصُرُهَا -> يَنْصُرُ/أَنْصُرُ) normalize cleanly.
    g_core = list(g)
    stripped_pron_len = 0
    if not is_root_ha and len(g_core) >= 3:
        last_c, last_ds = g_core[-1]
        if last_c == "ه" and len(g_core) >= 4:
            p_ds = g_core[-2][1]
            if bool(p_ds & {FATHA_CH, DAMMA_CH, KASRA_CH}) and SUKUN_CH not in p_ds:
                g_core = g_core[:-1]
                stripped_pron_len = 1
        elif last_c == "ا" and not last_ds and g_core[-2][0] == "ه" and len(g_core) >= 5:
            p_ds = g_core[-3][1]
            if bool(p_ds & {FATHA_CH, DAMMA_CH, KASRA_CH}) and SUKUN_CH not in p_ds:
                g_core = g_core[:-2]
                stripped_pron_len = 2

    if g_core:
        # Strip optional leading conjunction/future particle وَ / فَ / سَ (with fatha) before verb check
        st = 1 if (len(g_core) >= 4 and g_core[0][0] in ("و", "ف", "س") and FATHA_CH in g_core[0][1]) else 0
        sub = g_core[st:]
        if len(sub) >= 3:
            c0, d0 = sub[0]
            last_c, last_ds = sub[-1]
            has_tanwin = bool(last_ds & {TAN_F, TAN_D, TAN_K})
            if (
                c0 in ("أ", "ي", "ت", "ن")
                and bool(d0 & {FATHA_CH, DAMMA_CH})
                and not has_tanwin
                and last_c != "ة"
            ):
                is_imperfect_pattern = (
                    (len(sub) >= 4 and SUKUN_CH in sub[1][1])  # Form I/IV/VII/VIII/X: أَحْتَكِمُ / نَنْتَقِمُ / يَكْتُبُ
                    or (len(sub) >= 5 and SHADDA_CH in sub[2][1])  # Form II/V: أُقَدِّمُ / نَتَقَدَّمُ
                    or (len(sub) >= 4 and sub[2][0] in ("ا", "و", "ي") and not sub[2][1])  # Form III/VI & hollow: أَقُولُ/يَسِيرُ/أُسَاجِلُ
                    or (len(sub) == 3 and SHADDA_CH in sub[2][1])  # Doubled verbs: أَرُدُّ / يَرُدُّ / أَحُبُّ / نَظُنُّ
                )
                if is_imperfect_pattern:
                    stem = "".join(ch for ch, _ in sub[1:])
                    return "v:" + stem

    w = w_bare[:-stripped_pron_len] if stripped_pron_len else w_bare
    for pref in (
        "وبال", "فبال", "وكال", "فكال", "أبال", "ولل", "فلل",
        "وال", "فال", "بال", "كال", "لل", "ال",
        "وب", "فب", "وك", "فك", "ول", "فل",
        "و", "ف", "ب", "ل", "ك",
    ):
        if w.startswith(pref) and len(w) - len(pref) >= 2:
            w = w[len(pref):]
            break
    return w


def _ends_with_ha_wasl(ajuz: str, rawi: Optional[str]) -> bool:
    words = ajuz.strip().split()
    if not words or not rawi:
        return False
    stripped = DIAC_STRIP_RE.sub("", words[-1]).strip(PUNCT_STRIP)
    return (rawi != "ه") and (stripped.endswith("ه") or stripped.endswith("ها"))


class EvalArudVerifier:
    """
    Independent Syllable-Phonology + DP Taf'ila-Lattice Arud Evaluator.
    Enforces Khalil ibn Ahmad's classical rules across all 16 meters,
    both at the single-bayt level (`evaluate_bayt`) and full-poem level (`evaluate_poem`).
    """

    def __init__(self) -> None:
        self._grammar = METER_LATTICE_GRAMMAR
        self._rules = KHALIL_VARIANT_RULES
        # Pre-expand exact target weight sets per meter (mainstream non-rare feet for fast DP distance & clean diagnostics)
        self._expanded_targets: Dict[str, List[str]] = {}
        self._expanded_arud_targets: Dict[str, List[str]] = {}
        for m, (_, variants) in self._grammar.items():
            targets: List[str] = []
            arud_targets: List[str] = []
            rules = self._rules.get(m, [])
            for v_idx, foot_list in enumerate(variants):
                clean_feet = [
                    {p: n for p, n in f.items() if not any(mk in n for mk in RARE_ZIHAF_MARKERS)} or f
                    for f in foot_list
                ]
                for combo in itertools.product(*(f.keys() for f in clean_feet)):
                    targets.append("".join(combo))
                if v_idx < len(rules):
                    valid_aruds = rules[v_idx].valid_aruds
                    arud_spec = {p: n for p, n in clean_feet[-1].items() if p in valid_aruds}
                    if arud_spec:
                        for combo in itertools.product(*(f.keys() for f in clean_feet[:-1]), arud_spec.keys()):
                            arud_targets.append("".join(combo))
            self._expanded_targets[m] = targets
            self._expanded_arud_targets[m] = arud_targets or targets

    @staticmethod
    def _segment_word_graphemes(word: str) -> List[Tuple[str, Set[str]]]:
        """Decompose word into (letter, set_of_diacritics) pairs (order-invariant)."""
        out: List[Tuple[str, Set[str]]] = []
        for ch in word:
            if ch in DIACS:
                if out:
                    out[-1][1].add(ch)
            elif ch in LETTERS:
                out.append((ch, set()))
        return out

    @staticmethod
    def _starts_with_wasl(graphemes: List[Tuple[str, Set[str]]]) -> bool:
        if not graphemes:
            return False
        c0, d0 = graphemes[0]
        if c0 == "ٱ":
            return True
        if c0 != "ا" or d0:
            return False
        if len(graphemes) < 2:
            return False
        c1, d1 = graphemes[1]
        return c1 == "ل" or (SUKUN_CH in d1) or (not d1)

    def _phonemes_from_hemistich(
        self,
        text: str,
        lengthen_final_vowel: bool = True,
    ) -> List[List[str]]:
        """
        Convert vocalized Arabic hemistich into a stream of abstract phonological segments:
          'C' = consonant onset/coda
          'V' = short vowel nucleus
          'M' = vowel lengthening / madd coda (equivalent in weight to C coda, droppable in hiatus)
        Returns up to 16 valid phonological readings (accounting for optional pronoun-hā'/mīm ishba').
        """
        clean = NON_AR_RE.sub(" ", text.replace(TATWEEL_CH, "").strip())
        words = [w for w in clean.split() if w]
        if not words:
            return [[]]

        # Each item is a tuple of alternative phoneme fragments, e.g. (("C","V"),) or (("C","V"), ("C","V","M"))
        stream: List[Tuple[Tuple[str, ...], ...]] = []

        for w_idx, raw_w in enumerate(words):
            raw_skel = DIAC_STRIP_RE.sub("", raw_w)
            w = _expand_phonetic_word(raw_w)
            g = self._segment_word_graphemes(w)
            if not g:
                continue

            # Hiatus resolution before hamzat wasl (word-internal elision of previous long vowel 'M',
            # and epenthetic kasra on preceding tanwin 'N_TAN' -> CV)
            wasl_here = (w_idx > 0) and self._starts_with_wasl(g)
            if wasl_here and stream:
                if stream[-1] == (("M",),):
                    stream.pop()
                elif stream[-1] == (("C", "V", "N_TAN"),):
                    stream[-1] = (("C", "V", "C", "V"),)
                elif len(stream[-1]) == 2 and ("C", "V") in stream[-1] and ("C", "V", "M") in stream[-1]:
                    stream[-1] = (("C", "V"),)

            # Special classical rule for pronoun أَنَا: short أَنَ (L L) by default, optional أَنَا (L H)
            if raw_skel == "أنا" and len(g) == 3 and g[2][0] == "ا" and not g[2][1]:
                stream.append((("C", "V"),))
                stream.append((("C", "V"), ("C", "V", "M")))
                continue

            n = len(g)
            i = 0
            while i < n:
                ch, ds = g[i]
                next_ch, next_ds = g[i + 1] if i + 1 < n else ("", set())
                prev_ch, prev_ds = g[i - 1] if i > 0 else ("", set())

                # 1. Word-initial hamzat wasl & definite article ال
                if i == 0 and self._starts_with_wasl(g):
                    if w_idx == 0:
                        stream.append((("C", "V"),))  # Epenthetic glottal onset at start of hemistich
                    if n >= 2 and next_ch == "ل":
                        # Solar assimilation: ال + C+shadda -> drop lam completely
                        if i + 2 < n and SHADDA_CH in g[i + 2][1] and not next_ds:
                            i += 2
                            continue
                        # الَّذِي / اللَّيْل / اللّٰه: lam itself is geminated
                        if SHADDA_CH in next_ds:
                            stream.append((("C",),))
                            stream.append((("C", "V"),))
                            if DAGGER_CH in next_ds:
                                stream.append((("M",),))
                            i += 2
                            continue
                        # Lunar lam: single coda C
                        stream.append((("C",),))
                        i += 2
                        continue
                    i += 1
                    continue

                # 2. Post-prefix hamzat wasl: single (وَ/فَ/بِ/كَ/لِ + ال/اسْ) or stacked (وَبِالْ/فَبِالْ/وَكَالْ/أَبِالْ)
                if (
                    ch in ("ا", "ٱ")
                    and not ds
                    and (
                        (i == 1 and prev_ch in ("و", "ف", "ب", "ك", "ل", "أ"))
                        or (i == 2 and g[0][0] in ("و", "ف", "أ") and prev_ch in ("ب", "ك", "ل"))
                    )
                    and bool(prev_ds & {FATHA_CH, DAMMA_CH, KASRA_CH})
                ):
                    if next_ch == "ل" and (
                        SUKUN_CH in next_ds or (i + 2 < n and SHADDA_CH in g[i + 2][1])
                    ):
                        if i + 2 < n and SHADDA_CH in g[i + 2][1] and not next_ds:
                            i += 2
                            continue
                        stream.append((("C",),))
                        i += 2
                        continue
                    if next_ch == "ل" and SHADDA_CH in next_ds:
                        stream.append((("C",),))
                        stream.append((("C", "V"),))
                        if DAGGER_CH in next_ds:
                            stream.append((("M",),))
                        i += 2
                        continue
                    if SUKUN_CH in next_ds or SHADDA_CH in next_ds:
                        i += 1
                        continue

                # 3. Alif madda آ -> C V M
                if ch == "آ":
                    stream.append((("C", "V"),))
                    stream.append((("M",),))
                    i += 1
                    continue

                # 4. Bare letter (no diacritics): madd vowel, silent orthography, or quiescent C
                if not ds:
                    if ch in ("ا", "ى"):
                        if TAN_F in prev_ds:
                            i += 1
                            continue
                        # Silent alif-fariqa after plural waw: both ـُوا (كَتَبُوا) and ـَوْا (رَأَوْا/دَعَوْا)
                        if ch == "ا" and prev_ch == "و" and i == n - 1:
                            if (not prev_ds and i >= 2 and DAMMA_CH in g[i - 2][1]) or (SUKUN_CH in prev_ds):
                                i += 1
                                continue
                        stream.append((("M",),))
                        i += 1
                        continue
                    if ch == "و":
                        if DAMMA_CH in prev_ds:
                            stream.append((("M",),))
                        elif i == n - 1 and prev_ch == "ر":
                            pass  # silent waw in عمرو
                        else:
                            stream.append((("C",),))
                        i += 1
                        continue
                    if ch == "ي":
                        if KASRA_CH in prev_ds:
                            stream.append((("M",),))
                        else:
                            stream.append((("C",),))
                        i += 1
                        continue
                    if ch == "ل" and i + 1 < n and SHADDA_CH in next_ds:
                        i += 1
                        continue
                    stream.append((("C",),))
                    i += 1
                    continue

                # 5. Geminate (Shadda): coda C + onset C + nucleus
                if SHADDA_CH in ds:
                    stream.append((("C",),))
                    if ds & {TAN_F, TAN_D, TAN_K}:
                        stream.append((("C", "V", "N_TAN"),))
                    elif ds & {DAGGER_CH, SILA_W_CH, SILA_Y_CH}:
                        stream.append((("C", "V"),))
                        stream.append((("M",),))
                    else:
                        stream.append((("C", "V"),))
                    i += 1
                    continue

                # 6. Tanwin: C V N_TAN (nunation; becomes C V C V before hamzat wasl)
                if ds & {TAN_F, TAN_D, TAN_K}:
                    stream.append((("C", "V", "N_TAN"),))
                    i += 1
                    continue

                # 7. Sukun: C coda
                if SUKUN_CH in ds:
                    stream.append((("C",),))
                    i += 1
                    continue

                # 8. Dagger alif or Sila: C V M
                if ds & {DAGGER_CH, SILA_W_CH, SILA_Y_CH}:
                    stream.append((("C", "V"),))
                    stream.append((("M",),))
                    i += 1
                    continue

                # 9. Short vowel
                if ds & {FATHA_CH, DAMMA_CH, KASRA_CH}:
                    # Classical Khalil rule for إشباع هاء الضمير (pronoun hā' lengthening):
                    # ONLY permitted when:
                    #   (a) final ـهُ / ـهِ inside a hemistich,
                    #   (b) NOT a root-hā' word (e.g. اللَّهِ, إِلَهِ, وَجْهِ), and
                    #   (c) the immediately preceding segment is a SHORT VOWEL 'V' (متحرك),
                    #       NEVER a sukun 'C' (عَلَيْهِ/مِنْهُ) or long madd 'M' (فِيهِ/اللَّاهِ).
                    prev_is_short_vowel = bool(stream) and all(
                        bool(opt) and opt[-1] == "V" for opt in stream[-1]
                    )
                    if (
                        i == n - 1
                        and w_idx < len(words) - 1
                        and ch == "ه"
                        and bool(ds & {DAMMA_CH, KASRA_CH})
                        and prev_is_short_vowel
                        and not _is_root_ha_word(raw_skel)
                    ):
                        stream.append((("C", "V", "M"), ("C", "V")))
                    elif (
                        i == n - 1
                        and w_idx < len(words) - 1
                        and ch == "م"
                        and DAMMA_CH in ds
                        and prev_ch in ("ه", "ك", "ت")
                    ):
                        stream.append((("C", "V"), ("C", "V", "M")))
                    else:
                        stream.append((("C", "V"),))
                    i += 1
                    continue

                i += 1

        # Hemistich-final pause lengthening (ishba')
        if lengthen_final_vowel and stream:
            if stream[-1] == (("C", "V"),):
                stream[-1] = (("C", "V", "M"),)
            elif len(stream[-1]) == 2 and ("C", "V") in stream[-1] and ("C", "V", "M") in stream[-1]:
                stream[-1] = (("C", "V", "M"),)

        # Limit branching to <= 4 positions (max 16 variants)
        branches = [idx for idx, opts in enumerate(stream) if len(opts) > 1]
        for idx in branches[4:]:
            stream[idx] = (stream[idx][0],)

        readings: List[List[str]] = []
        for combo in itertools.product(*stream):
            flat: List[str] = []
            for frag in combo:
                flat.extend("C" if x == "N_TAN" else x for x in frag)
            readings.append(flat)
            if len(readings) >= 16:
                break
        return readings

    @staticmethod
    def phonemes_to_syllable_weights(phonemes: Sequence[str]) -> str:
        """
        Syllabify a stream of phonological segments ('C', 'V', 'M') into Arabic syllable weights:
          - CV          -> 'L' (light, 1 mora)
          - CVC or CVM  -> 'H' (heavy, 2 morae)
          - CVMC / CVCC -> 'S' (superheavy pause syllable, 3 morae = 100)
        """
        weights: List[str] = []
        n = len(phonemes)
        i = 0
        while i < n:
            if phonemes[i] == "C":
                if i + 1 < n and phonemes[i + 1] == "V":
                    codas = 0
                    j = i + 2
                    while j < n:
                        if phonemes[j] == "M":
                            codas += 1
                            j += 1
                        elif phonemes[j] == "C" and (j + 1 >= n or phonemes[j + 1] != "V"):
                            codas += 1
                            j += 1
                        else:
                            break
                    if codas == 0:
                        weights.append("L")
                    elif codas == 1:
                        weights.append("H")
                    else:
                        weights.append("S")
                    i = j
                else:
                    if weights and weights[-1] == "L":
                        weights[-1] = "H"
                    elif weights and weights[-1] == "H":
                        weights[-1] = "S"
                    i += 1
            elif phonemes[i] == "M":
                if weights and weights[-1] == "L":
                    weights[-1] = "H"
                elif weights and weights[-1] == "H":
                    weights[-1] = "S"
                i += 1
            else:
                i += 1
        return "".join(weights)

    def word_syllable_breakdown(self, text: str, lengthen_final: bool = True) -> List[Dict[str, str]]:
        """Align each Arabic word in `text` with its exact Arud writing and L/H/S syllable weights.

        Guarantees `"".join(item["weights"] for item in result) == primary_weights` (the first
        reading of `syllabify_arabic_line(text, lengthen_final)`), accounting for hamzat-wasl
        hiatus and cross-word syllable codas so an AI agent can see which exact word broke the meter.
        """
        clean = NON_AR_RE.sub(" ", text.replace(TATWEEL_CH, "").strip())
        words = [w for w in clean.split() if w]
        if not words:
            return []

        # Replicate primary phoneme stream while tagging each phoneme with its source word index
        tagged_stream: List[Tuple[int, Tuple[str, ...]]] = []
        for w_idx, raw_w in enumerate(words):
            raw_skel = DIAC_STRIP_RE.sub("", raw_w)
            w = _expand_phonetic_word(raw_w)
            g = self._segment_word_graphemes(w)
            if not g:
                continue

            wasl_here = (w_idx > 0) and self._starts_with_wasl(g)
            if wasl_here and tagged_stream:
                prev_wi, prev_frag = tagged_stream[-1]
                if prev_frag == ("M",):
                    tagged_stream.pop()
                elif prev_frag == ("C", "V", "N_TAN"):
                    tagged_stream[-1] = (prev_wi, ("C", "V", "C", "V"))
                elif prev_frag == ("C", "V", "M") and len(words[prev_wi]) <= 8:
                    # Mirrors primary-branch shortening before wasl for optional ishba'
                    pass

            if raw_skel == "أنا" and len(g) == 3 and g[2][0] == "ا" and not g[2][1]:
                tagged_stream.append((w_idx, ("C", "V")))
                tagged_stream.append((w_idx, ("C", "V")))
                continue

            n = len(g)
            i = 0
            while i < n:
                ch, ds = g[i]
                next_ch, next_ds = g[i + 1] if i + 1 < n else ("", set())
                prev_ch, prev_ds = g[i - 1] if i > 0 else ("", set())

                if i == 0 and self._starts_with_wasl(g):
                    if w_idx == 0:
                        tagged_stream.append((w_idx, ("C", "V")))
                    if n >= 2 and next_ch == "ل":
                        if i + 2 < n and SHADDA_CH in g[i + 2][1] and not next_ds:
                            i += 2
                            continue
                        if SHADDA_CH in next_ds:
                            tagged_stream.append((w_idx, ("C",)))
                            tagged_stream.append((w_idx, ("C", "V")))
                            if DAGGER_CH in next_ds:
                                tagged_stream.append((w_idx, ("M",)))
                            i += 2
                            continue
                        tagged_stream.append((w_idx, ("C",)))
                        i += 2
                        continue
                    i += 1
                    continue

                if (
                    ch in ("ا", "ٱ")
                    and not ds
                    and (
                        (i == 1 and prev_ch in ("و", "ف", "ب", "ك", "ل", "أ"))
                        or (i == 2 and g[0][0] in ("و", "ف", "أ") and prev_ch in ("ب", "ك", "ل"))
                    )
                    and bool(prev_ds & {FATHA_CH, DAMMA_CH, KASRA_CH})
                ):
                    if next_ch == "ل" and (
                        SUKUN_CH in next_ds or (i + 2 < n and SHADDA_CH in g[i + 2][1])
                    ):
                        if i + 2 < n and SHADDA_CH in g[i + 2][1] and not next_ds:
                            i += 2
                            continue
                        tagged_stream.append((w_idx, ("C",)))
                        i += 2
                        continue
                    if next_ch == "ل" and SHADDA_CH in next_ds:
                        tagged_stream.append((w_idx, ("C",)))
                        tagged_stream.append((w_idx, ("C", "V")))
                        if DAGGER_CH in next_ds:
                            tagged_stream.append((w_idx, ("M",)))
                        i += 2
                        continue
                    if SUKUN_CH in next_ds or SHADDA_CH in next_ds:
                        i += 1
                        continue

                if ch == "آ":
                    tagged_stream.append((w_idx, ("C", "V")))
                    tagged_stream.append((w_idx, ("M",)))
                    i += 1
                    continue

                if not ds:
                    if ch in ("ا", "ى"):
                        if TAN_F in prev_ds:
                            i += 1
                            continue
                        if ch == "ا" and prev_ch == "و" and i == n - 1:
                            if (not prev_ds and i >= 2 and DAMMA_CH in g[i - 2][1]) or (SUKUN_CH in prev_ds):
                                i += 1
                                continue
                        tagged_stream.append((w_idx, ("M",)))
                        i += 1
                        continue
                    if ch == "و":
                        if DAMMA_CH in prev_ds:
                            tagged_stream.append((w_idx, ("M",)))
                        elif i == n - 1 and prev_ch == "ر":
                            pass
                        else:
                            tagged_stream.append((w_idx, ("C",)))
                        i += 1
                        continue
                    if ch == "ي":
                        if KASRA_CH in prev_ds:
                            tagged_stream.append((w_idx, ("M",)))
                        else:
                            tagged_stream.append((w_idx, ("C",)))
                        i += 1
                        continue
                    if ch == "ل" and i + 1 < n and SHADDA_CH in next_ds:
                        i += 1
                        continue
                    tagged_stream.append((w_idx, ("C",)))
                    i += 1
                    continue

                if SHADDA_CH in ds:
                    tagged_stream.append((w_idx, ("C",)))
                    if ds & {TAN_F, TAN_D, TAN_K}:
                        tagged_stream.append((w_idx, ("C", "V", "N_TAN")))
                    elif ds & {DAGGER_CH, SILA_W_CH, SILA_Y_CH}:
                        tagged_stream.append((w_idx, ("C", "V")))
                        tagged_stream.append((w_idx, ("M",)))
                    else:
                        tagged_stream.append((w_idx, ("C", "V")))
                    i += 1
                    continue

                if ds & {TAN_F, TAN_D, TAN_K}:
                    tagged_stream.append((w_idx, ("C", "V", "N_TAN")))
                    i += 1
                    continue

                if SUKUN_CH in ds:
                    tagged_stream.append((w_idx, ("C",)))
                    i += 1
                    continue

                if ds & {DAGGER_CH, SILA_W_CH, SILA_Y_CH}:
                    tagged_stream.append((w_idx, ("C", "V")))
                    tagged_stream.append((w_idx, ("M",)))
                    i += 1
                    continue

                if ds & {FATHA_CH, DAMMA_CH, KASRA_CH}:
                    prev_is_short_v = bool(tagged_stream) and bool(tagged_stream[-1][1]) and tagged_stream[-1][1][-1] == "V"
                    if (
                        i == n - 1
                        and w_idx < len(words) - 1
                        and ch == "ه"
                        and bool(ds & {DAMMA_CH, KASRA_CH})
                        and prev_is_short_v
                        and not _is_root_ha_word(raw_skel)
                    ):
                        # Primary branch for pronoun hā' matches _phonemes_from_hemistich option 0
                        next_g = self._segment_word_graphemes(_expand_phonetic_word(words[w_idx + 1]))
                        if self._starts_with_wasl(next_g):
                            tagged_stream.append((w_idx, ("C", "V")))
                        else:
                            tagged_stream.append((w_idx, ("C", "V", "M")))
                    else:
                        tagged_stream.append((w_idx, ("C", "V")))
                    i += 1
                    continue

                i += 1

        if lengthen_final and tagged_stream:
            last_wi, last_frag = tagged_stream[-1]
            if last_frag == ("C", "V"):
                tagged_stream[-1] = (last_wi, ("C", "V", "M"))

        flat_ph: List[Tuple[int, str]] = []
        for wi, frag in tagged_stream:
            for p in frag:
                flat_ph.append((wi, "C" if p == "N_TAN" else p))

        # Syllabify while tracking which word owns each syllable onset
        word_weights: List[List[str]] = [[] for _ in words]
        last_owner: Optional[int] = None
        m = len(flat_ph)
        i = 0
        while i < m:
            wi, ph = flat_ph[i]
            if ph == "C":
                if i + 1 < m and flat_ph[i + 1][1] == "V":
                    codas = 0
                    j = i + 2
                    while j < m:
                        _, pj = flat_ph[j]
                        if pj == "M":
                            codas += 1
                            j += 1
                        elif pj == "C" and (j + 1 >= m or flat_ph[j + 1][1] != "V"):
                            codas += 1
                            j += 1
                        else:
                            break
                    sym = "L" if codas == 0 else ("H" if codas == 1 else "S")
                    word_weights[wi].append(sym)
                    last_owner = wi
                    i = j
                else:
                    if last_owner is not None and word_weights[last_owner]:
                        if word_weights[last_owner][-1] == "L":
                            word_weights[last_owner][-1] = "H"
                        elif word_weights[last_owner][-1] == "H":
                            word_weights[last_owner][-1] = "S"
                    i += 1
            elif ph == "M":
                if last_owner is not None and word_weights[last_owner]:
                    if word_weights[last_owner][-1] == "L":
                        word_weights[last_owner][-1] = "H"
                    elif word_weights[last_owner][-1] == "H":
                        word_weights[last_owner][-1] = "S"
                i += 1
            else:
                i += 1

        return [
            {"word": w, "weights": "".join(ww), "syllables": str(len(ww))}
            for w, ww in zip(words, word_weights)
        ]

    def closest_template_alignment(
        self,
        weight_str: str,
        meter: str,
        *,
        role: str = "any",
    ) -> Optional[Dict[str, object]]:
        """Return closest valid Khalil template, edit distance, syllable delta, and first broken foot index."""
        if not weight_str or meter not in self._grammar:
            return None
        _, variants = self._grammar[meter]
        rules = self._rules.get(meter, [])
        best_dist = 999
        best_feet: List[Tuple[str, str]] = []
        for v_idx, foot_specs in enumerate(variants):
            rule = rules[v_idx] if v_idx < len(rules) else None
            clean_specs = [
                {p: n for p, n in f.items() if not any(mk in n for mk in RARE_ZIHAF_MARKERS)} or f
                for f in foot_specs
            ]
            last_spec = clean_specs[-1]
            if role == "arud" and rule is not None:
                filtered = {p: n for p, n in last_spec.items() if p in rule.valid_aruds}
                if filtered:
                    last_spec = filtered
            specs = list(clean_specs[:-1]) + [last_spec]
            for combo in itertools.product(*(s.items() for s in specs)):
                tgt = "".join(p for p, _ in combo)
                if abs(len(tgt) - len(weight_str)) >= best_dist:
                    continue
                d = self._edit_distance(weight_str, tgt)
                if d < best_dist:
                    best_dist = d
                    best_feet = list(combo)
                    if d == 0:
                        break
        if not best_feet:
            return None
        target_str = "".join(p for p, _ in best_feet)
        pos = 0
        broken_foot: Optional[int] = None
        broken_pos: Optional[int] = None
        expected_foot_name: Optional[str] = None
        expected_foot_pat: Optional[str] = None
        actual_foot_pat: Optional[str] = None
        for f_idx, (pat, name) in enumerate(best_feet, start=1):
            actual = weight_str[pos : pos + len(pat)]
            if actual != pat:
                broken_foot = f_idx
                broken_pos = pos
                expected_foot_name = name
                expected_foot_pat = pat
                actual_foot_pat = actual or "(ناقص)"
                break
            pos += len(pat)
        if broken_foot is None and pos < len(weight_str):
            broken_foot = len(best_feet)
            broken_pos = pos
            expected_foot_name = best_feet[-1][1]
            expected_foot_pat = best_feet[-1][0]
            actual_foot_pat = weight_str[pos:]
        return {
            "edit_distance": best_dist,
            "syllable_delta": len(weight_str) - len(target_str),
            "actual_syllables": len(weight_str),
            "target_syllables": len(target_str),
            "target_weights": target_str,
            "target_tafail": [n for _, n in best_feet],
            "broken_foot": broken_foot,
            "broken_syllable_index": broken_pos,
            "expected_foot": expected_foot_name,
            "expected_pattern": expected_foot_pat,
            "actual_pattern": actual_foot_pat,
        }

    def syllabify_arabic_line(self, text: str, lengthen_final: bool = True) -> List[str]:
        """Return unique candidate L/H/S syllable-weight strings for a vocalized hemistich."""
        readings = self._phonemes_from_hemistich(text, lengthen_final_vowel=lengthen_final)
        out: List[str] = []
        seen: Set[str] = set()
        for ph in readings:
            w = self.phonemes_to_syllable_weights(ph)
            if w not in seen:
                seen.add(w)
                out.append(w)
        return out

    def _parse_all_variant_matches(
        self,
        weight_str: str,
        meter: str,
    ) -> List[Tuple[int, List[str], List[str]]]:
        """
        Return all valid (variant_idx, tafail_names, foot_patterns) parses of `weight_str`
        for `meter`, preserving distinct final-foot patterns per variant so strict (arud, darb)
        matching can pick the exact Khalil pair.
        """
        _, variants = self._grammar[meter]
        n = len(weight_str)
        results: List[Tuple[int, List[str], List[str]]] = []
        for v_idx, foot_specs in enumerate(variants):
            k = len(foot_specs)
            # DP over prefix hashw feet (0 .. k-1); keep first valid path per position
            dp: List[Dict[int, Tuple[List[str], List[str]]]] = [{} for _ in range(k)]
            dp[0][0] = ([], [])
            for f_idx in range(k - 1):
                f_spec = foot_specs[f_idx]
                for pos, (names, pats) in dp[f_idx].items():
                    for pat, name in f_spec.items():
                        end = pos + len(pat)
                        if end <= n and weight_str[pos:end] == pat and end not in dp[f_idx + 1]:
                            dp[f_idx + 1][end] = (names + [name], pats + [pat])
            # Final foot (arud or darb): collect EVERY valid final pattern reaching n
            last_spec = foot_specs[k - 1]
            seen_last: Set[str] = set()
            for pos, (names, pats) in dp[k - 1].items():
                rem = weight_str[pos:]
                if rem in last_spec and rem not in seen_last:
                    seen_last.add(rem)
                    results.append((v_idx, names + [last_spec[rem]], pats + [rem]))
        return results

    def parse_meter_lattice(
        self,
        weight_str: str,
        meter: str,
    ) -> Optional[List[str]]:
        """
        Dynamic Programming Taf'ila Lattice Parser:
        Attempt to segment `weight_str` (over {L,H,S}) into the exact sequence of FootSpecs
        defined for `meter`. Returns list of Arabic Taf'ila names on exact match, else None.
        """
        matches = self._parse_all_variant_matches(weight_str, meter)
        return matches[0][1] if matches else None

    def is_valid_sadr(
        self,
        sadr: str,
        meter: str,
        *,
        allow_tasri: bool = False,
        variant: Optional[str] = None,
        strict_arud: bool = True,
        allow_kharm: bool = False,
        allow_rare_zihafat: bool = False,
    ) -> bool:
        """Check whether a candidate sadr is a valid first hemistich for `meter`.

        With `strict_arud=True` (default), requires the final foot to be a valid Khalil arud
        for `meter` (or a valid darb if `allow_tasri=True` for an opening bayt), rejects corrupted
        diacritics and dangling `الْ/وَالْ` endings, and optionally locks `variant` ("tam" / "majzu").
        By default (`allow_rare_zihafat=False`), excludes rare/heavy zihafat for clean generation.
        """
        if meter not in self._grammar or not sadr or not sadr.strip():
            return False
        if strict_arud:
            if _detect_corrupted_diacritics(sadr) is not None:
                return False
            if not sadr.rstrip().endswith(TATWEEL_CH) and _has_dangling_sadr_end(sadr):
                return False
        weights_list = self.syllabify_arabic_line(sadr, lengthen_final=True)
        rules = self._rules.get(meter, [])
        for sw in weights_list:
            for v_idx, names, pats in self._parse_all_variant_matches(sw, meter):
                if strict_arud and not allow_kharm and names and "ثلم" in names[0]:
                    continue
                if strict_arud and not allow_rare_zihafat and any(
                    any(m in nm for m in RARE_ZIHAF_MARKERS) for nm in names
                ):
                    continue
                rule = rules[v_idx] if v_idx < len(rules) else None
                if variant is not None and rule is not None and rule.name != variant:
                    continue
                if not strict_arud or rule is None:
                    return True
                arud_pat = pats[-1]
                if arud_pat in rule.valid_aruds:
                    return True
                if allow_tasri and arud_pat in rule.valid_darbs:
                    return True
        return False

    @staticmethod
    def _edit_distance(a: str, b: str) -> int:
        if a == b:
            return 0
        la, lb = len(a), len(b)
        prev = list(range(lb + 1))
        for i in range(1, la + 1):
            curr = [i] + [0] * lb
            ca = a[i - 1]
            for j in range(1, lb + 1):
                cost = 0 if ca == b[j - 1] else 1
                curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            prev = curr
        return prev[lb]

    def closest_meter_distance(
        self,
        weight_str: str,
        meter: Optional[str] = None,
        *,
        role: str = "any",
    ) -> int:
        """Compute exact minimum syllable-weight edit distance to valid Khalil lattice."""
        if not weight_str:
            return 99
        pool = self._expanded_arud_targets if role == "arud" else self._expanded_targets
        meters = [meter] if (meter and meter in pool) else list(pool.keys())
        best = 99
        for m in meters:
            for tgt in pool[m]:
                if abs(len(tgt) - len(weight_str)) >= best:
                    continue
                d = self._edit_distance(weight_str, tgt)
                if d < best:
                    best = d
                    if best == 0:
                        return 0
        return best

    @staticmethod
    def analyze_qafiya(ajuz: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """
        Classical Khalil Qafiya analyzer returning (rawi, haraka, ridf).
        Ridf is 'alif' if preceded by long ا, 'waw_ya' if preceded by long و/ي, else None.
        """
        clean = NON_AR_RE.sub(" ", ajuz.replace(TATWEEL_CH, "").strip())
        words = [w for w in clean.split() if w]
        if not words:
            return None, None, None
        raw_last = words[-1]
        raw_skel = DIAC_STRIP_RE.sub("", raw_last)
        is_root_ha = _is_root_ha_word(raw_skel)
        g = EvalArudVerifier._segment_word_graphemes(_expand_phonetic_word(raw_last))
        if not g:
            return None, None, None

        idx = len(g) - 1
        haraka = "sukun"

        # Strip wasl letters (alif-fariqa ـُوا, final madd ا/ى/ي/و, or pronoun/pause ه/ة)
        # Classical Khalil Qafiya laws:
        #   1. Pronoun hā' (ـه / ـها) is wasl ONLY when NOT a lexical root hā' (اللَّهِ / السَّفَهِ / كَرِهَ)
        #      AND preceded by a short vowel (متحرك); after sukun/madd (فَانْتَفَتْهُ / تَعُقْهَا / فِيهِ), ه IS the rawi.
        #   2. Ta-marbuta (ة) is silent pause hā'-wasl ONLY when quiescent (رَحْمَةْ); when voweled
        #      (الْحَيَاةَ / السَّلَامَةِ / الْكِتَابَةِ), it is pronounced /t/ and is itself the rawi.
        def _prev_is_voweled(pos: int) -> bool:
            if pos < 0:
                return False
            pc, pds = g[pos]
            if pc in ("ا", "ى", "آ") and not pds:
                return False
            if DAGGER_CH in pds:
                return False
            return bool(pds & {FATHA_CH, DAMMA_CH, KASRA_CH}) and (SUKUN_CH not in pds)

        c, ds = g[idx]
        if (
            c == "ا"
            and not ds
            and idx >= 2
            and g[idx - 1][0] == "و"
            and not g[idx - 1][1]
            and DAMMA_CH in g[idx - 2][1]
        ):
            idx -= 2
            c, ds = g[idx]
            haraka = "damma"
        elif c in ("ا", "ى") and not ds and idx > 0:
            idx -= 1
            c, ds = g[idx]
            haraka = "fatha"
        elif c == "ي" and not ds and idx > 0 and KASRA_CH in g[idx - 1][1]:
            idx -= 1
            c, ds = g[idx]
            haraka = "kasra"
        elif c == "و" and not ds and idx > 0 and DAMMA_CH in g[idx - 1][1]:
            idx -= 1
            c, ds = g[idx]
            haraka = "damma"
        elif c == "ه" and not is_root_ha and idx > 0 and _prev_is_voweled(idx - 1):
            idx -= 1
            c, ds = g[idx]
        elif c == "ة" and (SUKUN_CH in ds or not ds) and idx > 0 and _prev_is_voweled(idx - 1):
            idx -= 1
            c, ds = g[idx]

        # Handle ـهَا suffix: strip ه only when not root hā' and letter before ه is voweled (not تَعُقْهَا / مِيَاهَا!)
        if c == "ه" and not is_root_ha and idx > 0 and g[-1][0] == "ا" and _prev_is_voweled(idx - 1):
            idx -= 1
            c, ds = g[idx]

        if FATHA_CH in ds or TAN_F in ds:
            haraka = "fatha"
        elif DAMMA_CH in ds or TAN_D in ds:
            haraka = "damma"
        elif KASRA_CH in ds or TAN_K in ds:
            haraka = "kasra"
        elif SUKUN_CH in ds:
            haraka = "sukun"

        # Detect Ridf (long vowel immediately preceding Rawi, including آ = أَ+ا and dagger alif ـٰ)
        ridf: Optional[str] = None
        if idx >= 1:
            pc, pds = g[idx - 1]
            if (pc == "ا" and not pds) or pc == "آ" or (DAGGER_CH in pds):
                ridf = "alif"
            elif pc in ("و", "ي") and not pds:
                ridf = "waw_ya"

        return c, haraka, ridf

    @staticmethod
    def to_arud_writing(text: str, lengthen_final: bool = True) -> str:
        """Render classical Arabic Arud writing (الكتابة العروضية: ما يُنطق يُكتب وما لا يُنطق يُحذف)."""
        clean = NON_AR_RE.sub(" ", text.replace(TATWEEL_CH, "").strip())
        words = [w for w in clean.split() if w]
        if not words:
            return ""
        out_words: List[str] = []
        for w_idx, raw_w in enumerate(words):
            w = _expand_phonetic_word(raw_w)
            g = EvalArudVerifier._segment_word_graphemes(w)
            if not g:
                continue
            wasl_here = (w_idx > 0) and EvalArudVerifier._starts_with_wasl(g)
            if wasl_here and out_words:
                prev = out_words[-1]
                if prev.endswith("نْ"):
                    out_words[-1] = prev[:-1] + KASRA_CH  # epenthetic kasra on tanwin before wasl
                elif len(prev) >= 2 and prev[-1] in ("ا", "ى", "ي", "و"):
                    out_words[-1] = prev[:-1]  # elide long vowel before wasl

            buf: List[str] = []
            n = len(g)
            i = 0
            while i < n:
                ch, ds = g[i]
                next_ch, next_ds = g[i + 1] if i + 1 < n else ("", set())
                prev_ch, prev_ds = g[i - 1] if i > 0 else ("", set())

                if i == 0 and EvalArudVerifier._starts_with_wasl(g):
                    if w_idx == 0:
                        buf.append("أَ" if next_ch == "ل" else "إِ")
                    if n >= 2 and next_ch == "ل":
                        if i + 2 < n and SHADDA_CH in g[i + 2][1] and not next_ds:
                            i += 2
                            continue
                        if SHADDA_CH in next_ds:
                            v = FATHA_CH if FATHA_CH in next_ds else (KASRA_CH if KASRA_CH in next_ds else DAMMA_CH)
                            buf.append("لْ" + "ل" + v + ("ا" if DAGGER_CH in next_ds else ""))
                            i += 2
                            continue
                        buf.append("لْ")
                        i += 2
                        continue
                    i += 1
                    continue

                if (
                    ch in ("ا", "ٱ")
                    and not ds
                    and (
                        (i == 1 and prev_ch in ("و", "ف", "ب", "ك", "ل", "أ"))
                        or (i == 2 and g[0][0] in ("و", "ف", "أ") and prev_ch in ("ب", "ك", "ل"))
                    )
                    and bool(prev_ds & {FATHA_CH, DAMMA_CH, KASRA_CH})
                ):
                    if next_ch == "ل" and (SUKUN_CH in next_ds or (i + 2 < n and SHADDA_CH in g[i + 2][1])):
                        if i + 2 < n and SHADDA_CH in g[i + 2][1] and not next_ds:
                            i += 2
                            continue
                        buf.append("لْ")
                        i += 2
                        continue
                    if next_ch == "ل" and SHADDA_CH in next_ds:
                        v = FATHA_CH if FATHA_CH in next_ds else (KASRA_CH if KASRA_CH in next_ds else DAMMA_CH)
                        buf.append("لْ" + "ل" + v + ("ا" if DAGGER_CH in next_ds else ""))
                        i += 2
                        continue
                    if SUKUN_CH in next_ds or SHADDA_CH in next_ds:
                        i += 1
                        continue

                if ch == "آ":
                    buf.append("أَا")
                    i += 1
                    continue

                if not ds:
                    if ch in ("ا", "ى"):
                        if TAN_F in prev_ds:
                            i += 1
                            continue
                        if ch == "ا" and prev_ch == "و" and i == n - 1:
                            if (not prev_ds and i >= 2 and DAMMA_CH in g[i - 2][1]) or (SUKUN_CH in prev_ds):
                                i += 1
                                continue
                        buf.append("ا")
                    elif ch == "ل" and i + 1 < n and SHADDA_CH in next_ds:
                        pass
                    elif ch == "و" and i == n - 1 and prev_ch == "ر":
                        pass
                    else:
                        buf.append(ch)
                    i += 1
                    continue

                if SHADDA_CH in ds:
                    buf.append(ch + SUKUN_CH)
                    if TAN_F in ds:
                        buf.append(ch + FATHA_CH + "نْ")
                    elif TAN_D in ds:
                        buf.append(ch + DAMMA_CH + "نْ")
                    elif TAN_K in ds:
                        buf.append(ch + KASRA_CH + "نْ")
                    else:
                        v = FATHA_CH if FATHA_CH in ds else (DAMMA_CH if DAMMA_CH in ds else (KASRA_CH if KASRA_CH in ds else FATHA_CH))
                        buf.append(ch + v + ("ا" if DAGGER_CH in ds else ""))
                    i += 1
                    continue

                if TAN_F in ds:
                    buf.append(ch + FATHA_CH + "نْ")
                elif TAN_D in ds:
                    buf.append(ch + DAMMA_CH + "نْ")
                elif TAN_K in ds:
                    buf.append(ch + KASRA_CH + "نْ")
                elif SUKUN_CH in ds:
                    buf.append(ch + SUKUN_CH)
                else:
                    v = FATHA_CH if FATHA_CH in ds else (DAMMA_CH if DAMMA_CH in ds else (KASRA_CH if KASRA_CH in ds else ""))
                    ext = "ا" if DAGGER_CH in ds else ("و" if SILA_W_CH in ds else ("ي" if SILA_Y_CH in ds else ""))
                    buf.append(ch + v + ext)
                i += 1

            if buf:
                out_words.append("".join(buf))

        # Hemistich-final pause ishba' (إشباع حركة الروي/العروض)
        if lengthen_final and out_words:
            last = out_words[-1]
            if last.endswith(FATHA_CH):
                out_words[-1] = last + "ا"
            elif last.endswith(DAMMA_CH):
                out_words[-1] = last + "و"
            elif last.endswith(KASRA_CH):
                out_words[-1] = last + "ي"
        return " ".join(out_words)

    @staticmethod
    def analyze_qafiya_full(ajuz: str, ajuz_weights: str = "") -> Dict[str, object]:
        """Full classical Khalil Qafiya anatomy (الروي، المجرى، النوع، الاسم، الوصل، الردف، التأسيس، الدخيل)."""
        rawi, haraka, ridf = EvalArudVerifier.analyze_qafiya(ajuz)
        clean = NON_AR_RE.sub(" ", ajuz.replace(TATWEEL_CH, "").strip())
        words = [w for w in clean.split() if w]
        g = EvalArudVerifier._segment_word_graphemes(_expand_phonetic_word(words[-1])) if words else []

        # Locate rawi index for ta'sis / wasl analysis
        rawi_idx = len(g) - 1
        wasl = "لا يوجد"
        if g:
            last_c, last_ds = g[-1]
            if (
                last_c == "ا"
                and not last_ds
                and len(g) >= 3
                and g[-2][0] == "و"
                and not g[-2][1]
                and DAMMA_CH in g[-3][1]
                and rawi != "و"
            ):
                wasl = "واو جماعة (وصل)"
                rawi_idx -= 2
            elif last_c == "ه" and rawi != "ه":
                wasl = "هاء وصل"
                rawi_idx -= 1
            elif last_c == "ة" and rawi != "ة":
                wasl = "هاء تأنيث (وقفاً)"
                rawi_idx -= 1
            elif last_c == "ا" and not last_ds and len(g) >= 2 and g[-2][0] == "ه" and rawi != "ه":
                wasl = "هاء وصل وألف خروج"
                rawi_idx -= 2
            elif last_c in ("ا", "ى") and not last_ds and rawi != last_c:
                wasl = "ألف إطلاق"
                rawi_idx -= 1
            elif last_c == "ي" and not last_ds and rawi != "ي":
                wasl = "ياء إشباع"
                rawi_idx -= 1
            elif last_c == "و" and not last_ds and rawi != "و":
                wasl = "واو إشباع"
                rawi_idx -= 1
            elif haraka == "fatha":
                wasl = "ألف إشباع (وقفاً)"
            elif haraka == "damma":
                wasl = "واو إشباع (وقفاً)"
            elif haraka == "kasra":
                wasl = "ياء إشباع (وقفاً)"

        # Detect ألف التأسيس (alif — including آ = أَ+ا and dagger alif ـٰ — separated from rawi by 1 consonant = الدخيل)
        tasis = False
        dakhil: Optional[str] = None
        if rawi_idx >= 2 and ridf is None:
            tc, tds = g[rawi_idx - 2]
            if (tc == "ا" and not tds) or tc == "آ" or (DAGGER_CH in tds):
                tasis = True
                dakhil = g[rawi_idx - 1][0]

        # Classical Qafiya Name (اسم القافية من عدد المتحركات بين آخر ساكنين)
        qafiya_name = "—"
        if ajuz_weights:
            if ajuz_weights.endswith("S"):
                qafiya_name = "المترادف (0 متحرك)"
            elif ajuz_weights.endswith("H"):
                # Count trailing 'L' syllables immediately preceding final 'H'
                lights = 0
                for ch in reversed(ajuz_weights[:-1]):
                    if ch == "L":
                        lights += 1
                    else:
                        break
                qafiya_name = {
                    0: "المتواتر (متحرك واحد)",
                    1: "المتدارك (متحركان)",
                    2: "المتراكب (3 متحركات)",
                    3: "المتكاوس (4 متحركات)",
                }.get(lights, f"المتكاوس ({lights + 1} متحركات)")

        # Detect حركة التوجيه (vowel immediately before quiescent rawi in muqayyada rhyme without ridf)
        tawjih: Optional[str] = None
        if haraka == "sukun" and ridf is None and rawi_idx >= 1:
            _, pds = g[rawi_idx - 1]
            if FATHA_CH in pds:
                tawjih = "fatha"
            elif DAMMA_CH in pds:
                tawjih = "damma"
            elif KASRA_CH in pds:
                tawjih = "kasra"

        ridf_ar = {"alif": "ألف ردف", "waw_ya": "واو/ياء ردف", None: "لا يوجد"}.get(ridf, "لا يوجد")
        qafiya_type = "مقيدة (ساكنة)" if haraka == "sukun" else "مطلقة (متحركة)"

        return {
            "rawi": rawi,
            "haraka": haraka,
            "haraka_ar": HARAKA_AR.get(haraka or "", "—"),
            "type": qafiya_type,
            "name": qafiya_name,
            "wasl": wasl,
            "ridf": ridf,
            "ridf_ar": ridf_ar,
            "tasis": tasis,
            "dakhil": dakhil,
            "tawjih": tawjih,
        }

    def _diagnose_hemistich_break(
        self,
        weight_str: str,
        meter: str,
        label_ar: str,
        *,
        role: str = "any",
    ) -> Optional[str]:
        """Align a broken hemistich foot-by-foot against the closest valid Khalil template."""
        if not weight_str or meter not in self._grammar:
            return None
        _, variants = self._grammar[meter]
        rules = self._rules.get(meter, [])
        best_dist = 999
        best_feet: List[Tuple[str, str]] = []
        for v_idx, foot_specs in enumerate(variants):
            rule = rules[v_idx] if v_idx < len(rules) else None
            clean_specs = [
                {p: n for p, n in f.items() if not any(mk in n for mk in RARE_ZIHAF_MARKERS)} or f
                for f in foot_specs
            ]
            last_spec = clean_specs[-1]
            if role == "arud" and rule is not None:
                filtered = {p: n for p, n in last_spec.items() if p in rule.valid_aruds}
                if filtered:
                    last_spec = filtered
            specs = list(clean_specs[:-1]) + [last_spec]
            for combo in itertools.product(*(s.items() for s in specs)):
                tgt = "".join(p for p, _ in combo)
                if abs(len(tgt) - len(weight_str)) >= best_dist:
                    continue
                d = self._edit_distance(weight_str, tgt)
                if d < best_dist:
                    best_dist = d
                    best_feet = list(combo)
                    if d == 0:
                        return None
        if not best_feet:
            return None

        # Find first foot where actual weight_str diverges from the closest valid template
        pos = 0
        for f_idx, (pat, name) in enumerate(best_feet, start=1):
            actual = weight_str[pos : pos + len(pat)]
            if actual != pat:
                actual_disp = actual or "(ناقص)"
                return (
                    f"كسر في {label_ar} عند التفعيلة #{f_idx}: وُجد ({actual_disp}) "
                    f"بدل ({name} = {pat}) [فرق {best_dist} مقطع]"
                )
            pos += len(pat)
        if pos < len(weight_str):
            extra = weight_str[pos:]
            return f"زيادة في نهاية {label_ar}: مقاطع زائدة ({extra}) [فرق {best_dist} مقطع]"
        return f"خلل وزني في {label_ar} [فرق {best_dist} مقطع]"

    @staticmethod
    def _has_rare_zihaf(names: Sequence[str]) -> bool:
        return any(any(m in nm for m in RARE_ZIHAF_MARKERS) for nm in names)

    def _match_hemistich_pair(
        self,
        meter: str,
        s_weights: Sequence[str],
        a_weights: Sequence[str],
        *,
        qafiya_matches: bool,
        allow_tasri: bool,
        strict_arud: bool,
        allow_kharm: bool = False,
        allow_rare_zihafat: bool = True,
    ) -> Optional[Tuple[List[str], List[str], str, str, str, str, bool]]:
        """
        Match (sadr_weights, ajuz_weights) against `meter`.
        Returns (sadr_tafail, ajuz_tafail, sw_used, aw_used, variant_name, darb_class, used_tasri).
        Prefers mainstream (non-rare-zihaf) parses before falling back to rare classical zihafat.
        """
        rules = self._rules.get(meter, [])
        s_parsed: List[Tuple[str, int, List[str], List[str]]] = []
        for sw in s_weights:
            for v_idx, names, pats in self._parse_all_variant_matches(sw, meter):
                s_parsed.append((sw, v_idx, names, pats))
        if not s_parsed:
            return None

        a_parsed: List[Tuple[str, int, List[str], List[str]]] = []
        for aw in a_weights:
            for v_idx, names, pats in self._parse_all_variant_matches(aw, meter):
                a_parsed.append((aw, v_idx, names, pats))
        if not a_parsed:
            return None

        if not strict_arud:
            sw, sv, s_names, _ = s_parsed[0]
            aw, av, a_names, a_pats = a_parsed[0]
            rule = rules[av] if av < len(rules) else None
            v_name = rule.name if rule else "tam"
            d_cls = rule.darb_classes.get(a_pats[-1], a_pats[-1]) if rule else a_pats[-1]
            return s_names, a_names, sw, aw, v_name, d_cls, False

        # Prefer mainstream parses first; try rare classical zihafat only when allow_rare_zihafat=True
        tiers = (False, True) if allow_rare_zihafat else (False,)
        for use_rare in tiers:
            # Pass 1: standard non-tasri' Khalil (arud, darb) pair within the SAME variant
            for sw, sv, s_names, s_pats in s_parsed:
                if sv >= len(rules):
                    continue
                if not allow_kharm and s_names and "ثلم" in s_names[0]:
                    continue
                if not use_rare and self._has_rare_zihaf(s_names):
                    continue
                rule = rules[sv]
                arud_pat = s_pats[-1]
                for aw, av, a_names, a_pats in a_parsed:
                    if av != sv:
                        continue
                    # Classical Khalil rule: kharm/thalm (فَعْلُنْ(ثلم)) is NEVER permitted at start of ajuz.
                    if a_names and "ثلم" in a_names[0]:
                        continue
                    if not use_rare and self._has_rare_zihaf(a_names):
                        continue
                    darb_pat = a_pats[-1]
                    if rule.pair_ok(arud_pat, darb_pat, is_tasri=False, allow_rare=use_rare):
                        used_tasri = qafiya_matches and (arud_pat == darb_pat)
                        d_cls = rule.darb_classes[darb_pat]
                        return s_names, a_names, sw, aw, rule.name, d_cls, used_tasri

            # Pass 2: if sadr & ajuz rhyme (genuine Tasri') and allow_tasri is enabled,
            # permit the arud to adopt the darb's canonical pattern within the SAME variant.
            if allow_tasri and qafiya_matches:
                for sw, sv, s_names, s_pats in s_parsed:
                    if sv >= len(rules):
                        continue
                    if not allow_kharm and s_names and "ثلم" in s_names[0]:
                        continue
                    if not use_rare and self._has_rare_zihaf(s_names):
                        continue
                    rule = rules[sv]
                    arud_pat = s_pats[-1]
                    for aw, av, a_names, a_pats in a_parsed:
                        if av != sv:
                            continue
                        if a_names and "ثلم" in a_names[0]:
                            continue
                        if not use_rare and self._has_rare_zihaf(a_names):
                            continue
                        darb_pat = a_pats[-1]
                        if rule.pair_ok(arud_pat, darb_pat, is_tasri=True, allow_rare=use_rare):
                            d_cls = rule.darb_classes[darb_pat]
                            return s_names, a_names, sw, aw, rule.name, d_cls, True

        return None

    def evaluate_bayt(
        self,
        sadr: str,
        ajuz: str,
        target_meter: Optional[str] = None,
        *,
        strict_arud: bool = True,
        allow_tasri: bool = True,
        allow_kharm: bool = False,
        allow_rare_zihafat: bool = True,
    ) -> EvalVerifyResult:
        """Independently evaluate a vocalized Arabic bayt via Khalil Syllable-DP Taf'ila Lattice.

        Args:
            sadr: Vocalized first hemistich (الصدر).
            ajuz: Vocalized second hemistich (العجز).
            target_meter: Optional target meter ID (e.g. "tawil").
            strict_arud: Enforce Khalil's valid (arud, darb) pairs, same-variant matching,
                diacritic integrity, and non-dangling sadr endings (default True).
                Set False only for legacy v2.5 compatibility.
            allow_tasri: Allow Tasri' (التصريع) when sadr and ajuz share the exact qafiya
                (default True; `evaluate_poem` sets False for bayts 2..N).
            allow_kharm: Allow archaic opening kharm/thalm (فَعْلُنْ at start of Tawil/Mutaqarib,
                default False).
            allow_rare_zihafat: Allow rare/heavy classical Khalil zihafat (الشكل، كف مستفعِ لُ،
                الخبل في البسيط، الوقص والخزل في الكامل، وضرب الخفيف المحذوف مع العروض الصحيحة).
                Defaults to True for classical verification; generators set False for strict quality.
        """
        notes: List[str] = []
        is_tadwir = sadr.rstrip().endswith(TATWEEL_CH) or ajuz.lstrip().startswith(TATWEEL_CH)

        s_rawi, s_haraka, s_ridf = self.analyze_qafiya(sadr)
        rawi, haraka, ridf = self.analyze_qafiya(ajuz)
        qafiya_matches = (
            not is_tadwir
            and rawi is not None
            and _rawi_matches(s_rawi, rawi)
            and s_haraka == haraka
            and s_ridf == ridf
        )

        # Pre-check orthographic integrity & dangling definite article at end of sadr
        corrupt_s = _detect_corrupted_diacritics(sadr) if strict_arud else None
        corrupt_a = _detect_corrupted_diacritics(ajuz) if strict_arud else None
        dangling_sadr = (strict_arud and not is_tadwir and _has_dangling_sadr_end(sadr))

        if is_tadwir:
            s_clean = sadr.rstrip().rstrip(TATWEEL_CH)
            a_clean = ajuz.lstrip().lstrip(TATWEEL_CH)
            s_weights = self.syllabify_arabic_line(s_clean, lengthen_final=False)
            a_weights = self.syllabify_arabic_line(a_clean, lengthen_final=True)
        else:
            s_weights = self.syllabify_arabic_line(sadr, lengthen_final=True)
            a_weights = self.syllabify_arabic_line(ajuz, lengthen_final=True)

        matched_map: Dict[str, Tuple[List[str], List[str], str, str, str, str, bool]] = {}

        if not (corrupt_s or corrupt_a or dangling_sadr):
            for m in EVAL_METER_RANKING:
                hit = self._match_hemistich_pair(
                    m, s_weights, a_weights,
                    qafiya_matches=qafiya_matches,
                    allow_tasri=allow_tasri,
                    strict_arud=strict_arud,
                    allow_kharm=allow_kharm,
                    allow_rare_zihafat=allow_rare_zihafat,
                )
                if hit is not None:
                    matched_map[m] = hit

            # Handle tadwir boundary syllable sharing if direct split didn't match
            if is_tadwir and not matched_map:
                s_clean = sadr.rstrip().rstrip(TATWEEL_CH)
                a_clean = ajuz.lstrip().lstrip(TATWEEL_CH)
                joined_candidates = [s_clean + a_clean, s_clean + " " + a_clean]
                full_weights: List[str] = []
                for jc in joined_candidates:
                    for fw in self.syllabify_arabic_line(jc, lengthen_final=True):
                        if fw not in full_weights:
                            full_weights.append(fw)
                for fw in full_weights:
                    for m in EVAL_METER_RANKING:
                        for cut in range(4, len(fw) - 3):
                            hit = self._match_hemistich_pair(
                                m, [fw[:cut]], [fw[cut:]],
                                qafiya_matches=False,
                                allow_tasri=False,
                                strict_arud=strict_arud,
                                allow_kharm=allow_kharm,
                                allow_rare_zihafat=allow_rare_zihafat,
                            )
                            if hit is not None:
                                matched_map[m] = hit
                                notes.append("tadwir_joined")
                                break
                        if m in matched_map:
                            break

        # Disambiguate kamil vs rajaz using presence of LLHLH (مُتَفَاعِلُنْ)
        if "kamil" in matched_map and "rajaz" in matched_map:
            k_tafail = matched_map["kamil"][0] + matched_map["kamil"][1]
            if any("مُتَفَا" in t for t in k_tafail):
                del matched_map["rajaz"]
            else:
                del matched_map["kamil"]

        ordered = [m for m in EVAL_METER_RANKING if m in matched_map]

        detected: Optional[str] = None
        if target_meter and target_meter in matched_map:
            detected = target_meter
        elif ordered:
            detected = ordered[0]

        valid = bool(detected) if target_meter is None else (target_meter in matched_map)
        voc_ratio = round(0.5 * (vocalization_ratio(sadr) + vocalization_ratio(ajuz)), 3)

        variant: Optional[str] = None
        darb_class: Optional[str] = None
        used_tasri = False
        diagnosis: List[str] = []
        closest_meter: Optional[str] = detected

        if detected:
            s_taf, a_taf, sw_out, aw_out, variant, darb_class, used_tasri = matched_map[detected]
            min_dist = 0
            if used_tasri:
                notes.append("tasri")
            prosody_score = 100
        else:
            s_taf, a_taf = [], []
            sw_out = s_weights[0] if s_weights else ""
            aw_out = a_weights[0] if a_weights else ""

            # Find closest meter for break diagnostics
            if target_meter and target_meter in self._grammar:
                closest_meter = target_meter
            else:
                best_m, best_d = None, 999
                for m in EVAL_METER_RANKING:
                    dm = (
                        self.closest_meter_distance(sw_out, m, role="arud" if strict_arud else "any")
                        + self.closest_meter_distance(aw_out, m, role="any")
                    )
                    if dm < best_d:
                        best_d, best_m = dm, m
                closest_meter = best_m

            if corrupt_s or corrupt_a:
                notes.append("corrupted_diacritics")
                for lbl, ce in (("الصدر", corrupt_s), ("العجز", corrupt_a)):
                    if ce:
                        diagnosis.append(f"تشكيل فاسد/مستحيل في {lbl} ({ce}).")
            if dangling_sadr:
                notes.append("dangling_sadr_article")
                diagnosis.append("بتر أداة التعريف أو حرف متصل (الْ / وَالْ) في نهاية الصدر بدون تدوير.")

            if voc_ratio < 0.45:
                notes.append("low_vocalization")
                diagnosis.append(
                    f"تنبيه: نسبة التشكيل منخفضة ({int(voc_ratio * 100)}%) — التحقق العروضي الدقيق يحتاج نصاً مشكّلاً."
                )

            # Check if hemistichs only failed due to rare zihaf in strict mode, kharm, or illegal arud/darb/variant
            arud_or_var_issue = bool(corrupt_s or corrupt_a or dangling_sadr)
            if strict_arud and not arud_or_var_issue and closest_meter in self._grammar:
                legacy_hit = self._match_hemistich_pair(
                    closest_meter, s_weights, a_weights,
                    qafiya_matches=False, allow_tasri=False, strict_arud=False,
                )
                if legacy_hit is not None:
                    arud_or_var_issue = True
                    leg_s, leg_a = legacy_hit[0], legacy_hit[1]
                    rare_feet = [t for t in (leg_s + leg_a) if any(mk in t for mk in RARE_ZIHAF_MARKERS)]
                    if not allow_rare_zihafat and rare_feet:
                        notes.append("rare_zihaf_rejected_in_strict_mode")
                        diagnosis.append(
                            f"زحاف نادر/ثقيل مرفوض في الوضع الصارم ({'، '.join(rare_feet)}) — "
                            "استبدل الكلمة المسببة للزحاف النادر بتفعيلة قياسية سالمة."
                        )
                    elif not allow_kharm and leg_s and "ثلم" in leg_s[0]:
                        notes.append("kharm_rejected")
                        diagnosis.append("خرم/ثلم في بداية الصدر غير مسموح في الوضع القياسي.")
                    elif len(leg_s) != len(leg_a):
                        notes.append("invalid_arud_or_variant_mismatch")
                        diagnosis.append(
                            f"خلط بين التام والمجزوء في بحر {self._grammar[closest_meter][0]}: "
                            f"الصدر ({len(leg_s)} تفعيلات) والعجز ({len(leg_a)} تفعيلات)."
                        )
                    else:
                        notes.append("invalid_arud_or_variant_mismatch")
                        diagnosis.append(
                            f"خلل في العروض/الضرب على بحر {self._grammar[closest_meter][0]}: "
                            f"الصدر انتهى بـ ({leg_s[-1]}) والعجز بـ ({leg_a[-1]}) خارج التصريع."
                        )

            min_dist = (
                self.closest_meter_distance(sw_out, closest_meter, role="arud" if strict_arud else "any")
                + self.closest_meter_distance(aw_out, closest_meter, role="any")
            )
            if not valid and min_dist == 0:
                min_dist = 1  # Ensure failed arud/variant rule never reports distance 0

            if not arud_or_var_issue and closest_meter:
                d_s = self._diagnose_hemistich_break(sw_out, closest_meter, "الصدر", role="arud" if strict_arud else "any")
                d_a = self._diagnose_hemistich_break(aw_out, closest_meter, "العجز", role="any")
                if d_s:
                    diagnosis.append(d_s)
                if d_a:
                    diagnosis.append(d_a)

            total_syl = max(1, len(sw_out) + len(aw_out))
            prosody_score = min(95, max(0, round(100 * (1.0 - min_dist / total_syl))))

        s_slash, s_rhythm = weights_to_khalil_symbols(sw_out)
        a_slash, a_rhythm = weights_to_khalil_symbols(aw_out)
        s_zihafat = [
            classify_tafila_zihaf(t, detected, is_end=(i == len(s_taf) - 1))
            for i, t in enumerate(s_taf)
        ]
        a_zihafat = [
            classify_tafila_zihaf(t, detected, is_end=(i == len(a_taf) - 1))
            for i, t in enumerate(a_taf)
        ]
        qafiya_info = self.analyze_qafiya_full(ajuz, aw_out)

        return EvalVerifyResult(
            valid=valid,
            detected_meter=detected,
            detected_meter_ar=self._grammar[detected][0] if detected else None,
            all_matched_meters=ordered,
            sadr_weights=sw_out,
            ajuz_weights=aw_out,
            sadr_tafail=s_taf,
            ajuz_tafail=a_taf,
            rawi=rawi,
            rawi_haraka=haraka,
            ridf=ridf,
            min_edit_distance=min_dist,
            notes=notes,
            variant=variant,
            arud_tafila=s_taf[-1] if s_taf else None,
            darb_tafila=a_taf[-1] if a_taf else None,
            darb_class=darb_class,
            is_tasri=used_tasri,
            khalil_circle=KHALIL_CIRCLES.get(detected or closest_meter or ""),
            sadr_arud_writing=self.to_arud_writing(sadr, lengthen_final=not is_tadwir),
            ajuz_arud_writing=self.to_arud_writing(ajuz, lengthen_final=True),
            sadr_symbols=f"{s_slash}  ({s_rhythm})" if sw_out else "",
            ajuz_symbols=f"{a_slash}  ({a_rhythm})" if aw_out else "",
            sadr_zihafat=s_zihafat,
            ajuz_zihafat=a_zihafat,
            qafiya_info=qafiya_info,
            prosody_score=prosody_score,
            vocalization_ratio=voc_ratio,
            closest_meter=closest_meter,
            diagnosis=diagnosis,
        )

    def evaluate_poem(
        self,
        bayts: Sequence[Tuple[str, str]],
        target_meter: Optional[str] = None,
        target_rawi: Optional[str] = None,
        *,
        strict_arud: bool = True,
        allow_internal_tasri: bool = False,
        allow_rare_zihafat: bool = True,
        strict_tawjih: Optional[bool] = None,
    ) -> PoemVerifyResult:
        """Verify an entire multi-bayt poem under Khalil's poem-level constraints.

        Enforces:
          1. Every bayt passes `evaluate_bayt` (Tasri' allowed on bayt 1 by default).
          2. Meter & structural variant (تام / مجزوء) unity across all bayts.
          3. Darb-type unity (توحيد الضرب — e.g. never mixing مَفَاعِلُنْ with مَفَاعِيلُنْ in Tawil).
          4. Rawi letter unity, no iqwaa (توحيد حركة الروي), no sinad al-ridf (توحيد الردف),
             no itaa (عدم تكرار كلمة القافية), and consistent pronoun-hā' wasl.
        """
        if not bayts:
            return PoemVerifyResult(
                valid=False, meter=target_meter,
                meter_ar=self._grammar[target_meter][0] if target_meter in self._grammar else None,
                variant=None, rawi=target_rawi, rawi_haraka=None, ridf=None,
                darb_class=None, darb_tafila=None, num_bayts=0, valid_bayts=0,
                meter_consistent=False, darb_consistent=False, rawi_consistent=False,
                iqwaa_detected=False, sinad_ridf_detected=False, itaa_detected=False,
                ha_wasl_consistent=True, bayt_results=[], errors=["empty_poem"],
            )

        bayt_results: List[EvalVerifyResult] = []
        errors: List[str] = []

        # Bayt 1 establishes target meter (if auto), variant, darb_class, rawi, haraka, ridf, ha-wasl
        first_res = self.evaluate_bayt(
            bayts[0][0], bayts[0][1],
            target_meter=target_meter,
            strict_arud=strict_arud,
            allow_tasri=True,
            allow_rare_zihafat=allow_rare_zihafat,
        )
        bayt_results.append(first_res)

        poem_meter = target_meter or first_res.detected_meter
        poem_variant = first_res.variant
        poem_darb_class = first_res.darb_class
        poem_darb_tafila = first_res.darb_tafila
        poem_rawi = target_rawi or first_res.rawi
        poem_haraka = first_res.rawi_haraka
        poem_ridf = first_res.ridf
        poem_tasis = bool(first_res.qafiya_info.get("tasis"))
        poem_tawjih = first_res.qafiya_info.get("tawjih") if poem_haraka == "sukun" else None
        enforce_tawjih = (not allow_rare_zihafat) if strict_tawjih is None else bool(strict_tawjih)
        poem_ha_wasl = _ends_with_ha_wasl(bayts[0][1], poem_rawi)

        if not first_res.valid:
            errors.append(f"bayt_1: prosody invalid ({', '.join(first_res.notes) or 'meter_mismatch'})")
        if target_rawi and not _rawi_matches(first_res.rawi, target_rawi):
            errors.append(f"bayt_1: rawi mismatch (got {first_res.rawi}, expected {target_rawi})")

        used_rhymes: Set[str] = set()
        first_ajuz_words = bayts[0][1].strip().split()
        if first_ajuz_words:
            used_rhymes.add(_norm_rhyme_word(first_ajuz_words[-1]))

        meter_consistent = first_res.valid
        darb_consistent = True
        rawi_consistent = (target_rawi is None) or _rawi_matches(first_res.rawi, target_rawi)
        iqwaa_detected = False
        sinad_ridf_detected = False
        sinad_tasis_detected = False
        sinad_tawjih_detected = False
        itaa_detected = False
        ha_wasl_consistent = True

        for idx, (sadr, ajuz) in enumerate(bayts[1:], start=2):
            res = self.evaluate_bayt(
                sadr, ajuz,
                target_meter=poem_meter,
                strict_arud=strict_arud,
                allow_tasri=allow_internal_tasri,
                allow_rare_zihafat=allow_rare_zihafat,
            )
            bayt_results.append(res)

            if not res.valid:
                meter_consistent = False
                errors.append(f"bayt_{idx}: prosody invalid ({', '.join(res.notes) or 'meter_mismatch'})")
            else:
                if poem_variant is None:
                    poem_variant = res.variant
                elif res.variant != poem_variant:
                    meter_consistent = False
                    errors.append(f"bayt_{idx}: variant mismatch ({res.variant} != {poem_variant})")

                if poem_darb_class is None:
                    poem_darb_class = res.darb_class
                    poem_darb_tafila = res.darb_tafila
                elif res.darb_class != poem_darb_class:
                    darb_consistent = False
                    errors.append(
                        f"bayt_{idx}: darb mismatch ({res.darb_tafila}/{res.darb_class} "
                        f"!= {poem_darb_tafila}/{poem_darb_class})"
                    )

            if poem_rawi is not None and not _rawi_matches(res.rawi, poem_rawi):
                rawi_consistent = False
                errors.append(f"bayt_{idx}: rawi mismatch ({res.rawi} != {poem_rawi})")
            if poem_haraka is not None and res.rawi_haraka != poem_haraka:
                iqwaa_detected = True
                errors.append(f"bayt_{idx}: iqwaa ({res.rawi_haraka} != {poem_haraka})")
            if res.ridf != poem_ridf:
                sinad_ridf_detected = True
                errors.append(f"bayt_{idx}: sinad_ridf ({res.ridf} != {poem_ridf})")
            if bool(res.qafiya_info.get("tasis")) != poem_tasis:
                sinad_tasis_detected = True
                errors.append(f"bayt_{idx}: sinad_tasis (تأسيس غير موحّد)")
            if poem_haraka == "sukun" and poem_tawjih is not None:
                cur_tawjih = res.qafiya_info.get("tawjih")
                if cur_tawjih is not None and cur_tawjih != poem_tawjih:
                    sinad_tawjih_detected = True
                    if enforce_tawjih:
                        errors.append(
                            f"bayt_{idx}: sinad_tawjih (اختلاف حركة ما قبل الروي الساكن: {cur_tawjih} != {poem_tawjih})"
                        )
            if _ends_with_ha_wasl(ajuz, poem_rawi) != poem_ha_wasl:
                ha_wasl_consistent = False
                errors.append(f"bayt_{idx}: ha_wasl mismatch")

            ajuz_words = ajuz.strip().split()
            if ajuz_words:
                rw = _norm_rhyme_word(ajuz_words[-1])
                if rw and rw in used_rhymes:
                    itaa_detected = True
                    errors.append(f"bayt_{idx}: itaa (repeated rhyme '{rw}')")
                if rw:
                    used_rhymes.add(rw)

        valid_bayts = sum(1 for r in bayt_results if r.valid)
        poem_valid = (
            valid_bayts == len(bayts)
            and meter_consistent
            and darb_consistent
            and rawi_consistent
            and not iqwaa_detected
            and not sinad_ridf_detected
            and not sinad_tasis_detected
            and not (enforce_tawjih and sinad_tawjih_detected)
            and not itaa_detected
            and ha_wasl_consistent
        )

        return PoemVerifyResult(
            valid=poem_valid,
            meter=poem_meter,
            meter_ar=self._grammar[poem_meter][0] if poem_meter in self._grammar else None,
            variant=poem_variant,
            rawi=poem_rawi,
            rawi_haraka=poem_haraka,
            ridf=poem_ridf,
            darb_class=poem_darb_class,
            darb_tafila=poem_darb_tafila,
            num_bayts=len(bayts),
            valid_bayts=valid_bayts,
            meter_consistent=meter_consistent,
            darb_consistent=darb_consistent,
            rawi_consistent=rawi_consistent,
            iqwaa_detected=iqwaa_detected,
            sinad_ridf_detected=sinad_ridf_detected,
            itaa_detected=itaa_detected,
            ha_wasl_consistent=ha_wasl_consistent,
            bayt_results=bayt_results,
            errors=errors,
            sinad_tasis_detected=sinad_tasis_detected,
            sinad_tawjih_detected=sinad_tawjih_detected,
            khalil_circle=KHALIL_CIRCLES.get(poem_meter or ""),
            qafiya_info=first_res.qafiya_info,
        )


# Friendly aliases used in the published package / documentation.
ArudVerifier = EvalArudVerifier
VerifyResult = EvalVerifyResult

__all__ = [
    "ArudVerifier",
    "EvalArudVerifier",
    "VerifyResult",
    "EvalVerifyResult",
    "PoemVerifyResult",
    "KhalilVariantRule",
    "METER_LATTICE_GRAMMAR",
    "KHALIL_VARIANT_RULES",
    "KHALIL_CIRCLES",
    "EVAL_METER_RANKING",
    "weights_to_khalil_symbols",
    "classify_tafila_zihaf",
    "vocalization_ratio",
]
