"""
verifier.py — Independent Syllable-Phonology + DP Taf'ila-Lattice Prosodic Evaluator.

Original source: verifier_eval.py (Poetry M0 deliverable) from the Arabic Poetry
Model v2.5 project. Completely independent from the training-side verifier, with
zero heavy dependencies (pure Python standard library).

Independent Architecture:
  1. Phonological Segmenter & Syllabifier (`syllabify_arabic_line`):
     Maps vocalized Arabic into explicit phonological phonemes (C, V) -> Arabic syllable
     structures (CV -> light 'L', CVC/CVV -> heavy 'H', CVVC/CVCC -> superheavy 'S')
     with classical phonology (assimilation, gemination, elision of hamzat wasl & hiatus).
  2. Dynamic Programming Taf'ila Lattice Parser (`parse_meter_lattice`):
     Uses explicit foot-by-foot Khalil grammar (Hashw feet + Arud/Darb feet expressed in
     L/H/S syllable weights) via DP backtracking to recover exact named Taf'ilat
     (e.g. ['فعولن', 'مفاعيلن', 'فعولن', 'مفاعلن']) and compute exact prosodic edit distance.
  3. Classical Qafiya Auditor (Rawi, Haraka/Iqwaa, Ridf, Itaa) operating on final syllables.

Public API:
    from arabic_poetry.verifier import ArudVerifier, EvalArudVerifier
    verifier = ArudVerifier()
    result = verifier.evaluate_bayt(sadr, ajuz, target_meter="tawil")
    result.valid, result.detected_meter, result.rawi, result.rawi_haraka, result.ridf
"""


from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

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

DIACS = frozenset({
    FATHA_CH, DAMMA_CH, KASRA_CH, SUKUN_CH, SHADDA_CH,
    TAN_F, TAN_D, TAN_K, DAGGER_CH, SILA_W_CH, SILA_Y_CH,
})
LETTERS = frozenset("ءآأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىيٱ")
NON_AR_RE = re.compile(r"[^\u0621-\u063A\u0641-\u064A\u0671\u064B-\u0652\u0670\u06E5\u06E6\s]")

# Classical lexical phonetic spelling overrides (independent dictionary)
LEXICAL_PHONETIC_OVERRIDES: Dict[str, str] = {
    "أَنَا": "أَنَ",
    "هٰذَا": "هَاذَا", "هَذَا": "هَاذَا",
    "هٰذِهِ": "هَاذِهِ", "هَذِهِ": "هَاذِهِ",
    "هٰذِي": "هَاذِي", "هَذِي": "هَاذِي",
    "ذٰلِكَ": "ذَالِكَ", "ذَلِكَ": "ذَالِكَ",
    "لٰكِنْ": "لَاكِنْ", "لَكِنْ": "لَاكِنْ",
    "لٰكِنَّ": "لَاكِنَّ", "لَكِنَّ": "لَاكِنَّ",
    "وَلٰكِنْ": "وَلَاكِنْ", "وَلَكِنْ": "وَلَاكِنْ",
    "وَلٰكِنَّ": "وَلَاكِنَّ", "وَلَكِنَّ": "وَلَاكِنَّ",
    "إِلٰهٌ": "إِلَاهٌ", "إِلٰهٍ": "إِلَاهٍ", "إِلٰهَ": "إِلَاهَ",
    "إِلٰهُ": "إِلَاهُ", "إِلٰهِ": "إِلَاهِ",
    "الرَّحْمٰنُ": "الرَّحْمَانُ", "الرَّحْمٰنِ": "الرَّحْمَانِ",
    "أُولَٰئِكَ": "أُلَائِكَ", "أُولَئِكَ": "أُلَائِكَ",
    "أُولُو": "أُلُو", "أُولِي": "أُلِي",
    "مِائَةٌ": "مِئَةٌ", "مِائَةٍ": "مِئَةٍ", "مِائَةَ": "مِئَةَ",
    "عَمْرُو": "عَمْرُ", "عَمْرٍو": "عَمْرٍ", "طٰهَ": "طَاهَا",
    "اللّٰهُ": "الْلَاهُ", "اللّٰهِ": "الْلَاهِ", "اللّٰهَ": "الْلَاهَ",
    "اللَّهُ": "الْلَاهُ", "اللَّهِ": "الْلَاهِ", "اللَّهَ": "الْلَاهَ",
    "وَاللّٰهُ": "وَلْلَاهُ", "وَاللّٰهِ": "وَلْلَاهِ", "وَاللّٰهَ": "وَلْلَاهَ",
    "بِاللّٰهِ": "بِلْلَاهِ", "فَاللّٰهُ": "فَلْلَاهُ",
    "تَاللّٰهِ": "تَلْلَاهِ", "لِلّٰهِ": "لِلْلَاهِ", "لِلَّهِ": "لِلْلَاهِ",
}


# =============================================================================
# Syllable-Weight Taf'ila Grammar (L=1, H=10, S=100)
# Notice: Every foot is represented in pure syllable weights (L/H/S), NOT binary!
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
    "LHH": "فَعُولُنْ", "LHS": "فَعُولْ", "LH": "فَعُو", "H": "فَعْ", "LHL": "فَعُولُ", "LHHS": "فَعُولَانْ"
}

FT_MAFAILUN_HASHW: FootSpec = {"LHHH": "مَفَاعِيلُنْ", "LHLH": "مَفَاعِلُنْ", "LHHL": "مَفَاعِيلُ"}
FT_TAWIL_END: FootSpec = {"LHHH": "مَفَاعِيلُنْ", "LHLH": "مَفَاعِلُنْ", "LHH": "فَعُولُنْ", "LHHS": "مَفَاعِيلْ"}
FT_HAZAJ_END: FootSpec = {"LHHH": "مَفَاعِيلُنْ", "LHH": "فَعُولُنْ", "LHHL": "مَفَاعِيلُ", "LHLH": "مَفَاعِلُنْ"}

FT_MUFAALATUN: FootSpec = {"LHLLH": "مُفَاعَلَتُنْ", "LHHH": "مُفَاعَلْتُنْ"}
FT_WAFIR_END: FootSpec = {"LHH": "فَعُولُنْ", "LHHS": "فَعُولَانْ"}

FT_MUSTAFILUN: FootSpec = {"HHLH": "مُسْتَفْعِلُنْ", "LHLH": "مُتَفْعِلُنْ", "HLLH": "مُسْتَعِلُنْ"}
FT_MUSTAFILUN_RAJAZ: FootSpec = {
    "HHLH": "مُسْتَفْعِلُنْ", "LHLH": "مُتَفْعِلُنْ", "HLLH": "مُسْتَعِلُنْ", "LLLH": "مُتَعِلُنْ"
}
FT_RAJAZ_END: FootSpec = {
    "HHLH": "مُسْتَفْعِلُنْ", "LHLH": "مُتَفْعِلُنْ", "HLLH": "مُسْتَعِلُنْ",
    "LLLH": "مُتَعِلُنْ", "HHH": "مُسْتَفْعِلْ", "LHH": "مُتَفْعِلْ", "HHLS": "مُسْتَفْعِلَانْ",
}

FT_FAILUN_HASHW: FootSpec = {"HLH": "فَاعِلُنْ", "LLH": "فَعِلُنْ"}
FT_BASIT_END: FootSpec = {"LLH": "فَعِلُنْ", "HH": "فَعْلُنْ", "HLH": "فَاعِلُنْ", "HS": "فَعْلَانْ"}
FT_BASIT_MAJZU_END: FootSpec = {"HHLH": "مُسْتَفْعِلُنْ", "HHH": "مَفْعُولُنْ", "LHLH": "مُتَفْعِلُنْ", "HHLS": "مُسْتَفْعِلَانْ"}

FT_MUTAFAILUN: FootSpec = {"LLHLH": "مُتَفَاعِلُنْ", "HHLH": "مُتْفَاعِلُنْ"}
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
FT_FAILATUN_KAF: FootSpec = {"HLHH": "فَاعِلَاتُنْ", "LLHH": "فَعِلَاتُنْ", "HLHL": "فَاعِلَاتُ"}
FT_RAMAL_END: FootSpec = {
    "HLHH": "فَاعِلَاتُنْ", "LLHH": "فَعِلَاتُنْ",
    "HLH": "فَاعِلُنْ", "LLH": "فَعِلُنْ",
    "HLS": "فَاعِلَاتْ", "LLS": "فَعِلَاتْ", "HH": "فَعْلُنْ",
}
FT_MADID_END: FootSpec = {
    "HLHH": "فَاعِلَاتُنْ", "LLHH": "فَعِلَاتُنْ",
    "HLH": "فَاعِلُنْ", "LLH": "فَعِلُنْ",
    "HH": "فَعْلُنْ", "HLS": "فَاعِلَانْ", "LLS": "فَعِلَانْ", "HLHL": "فَاعِلَاتُ",
}
FT_KHAFIF_MID: FootSpec = {"HHLH": "مُسْتَفْعِ لُنْ", "LHLH": "مُتَفْعِ لُنْ", "HLLH": "مُسْتَعِ لُنْ"}
FT_KHAFIF_END: FootSpec = {
    "HLHH": "فَاعِلَاتُنْ", "LLHH": "فَعِلَاتُنْ",
    "HHH": "فَالَاتُنْ(تشعيث)", "HH": "فَالُنْ", "HLH": "فَاعِلُنْ", "LLH": "فَعِلُنْ",
    "HLS": "فَاعِلَاتْ", "LLS": "فَعِلَاتْ",
}

FT_SARI_END: FootSpec = {
    "HLH": "فَاعِلُنْ", "HLS": "فَاعِلَانْ", "HH": "فَعْلُنْ",
    "LLH": "فَعِلُنْ", "LLS": "فَعِلَانْ", "HS": "فَعْلَانْ", "HL": "فَاعِلُ",
}

FT_MAFULATU: FootSpec = {"HHHL": "مَفْعُولَاتُ", "HLHL": "مَفْعُلَاتُ", "LHHL": "مَعُولَاتُ", "LLHL": "مَعُلَاتُ(خبل)"}
FT_MUNSARIH_END: FootSpec = {"HLLH": "مُفْتَعِلُنْ", "HHH": "مَفْعُولُنْ", "HHLH": "مُسْتَفْعِلُنْ", "LHLH": "مُتَفْعِلُنْ"}

FT_MUDARI_END: FootSpec = {"HLHH": "فَاعِ لَاتُنْ", "HLHL": "فَاعِ لَاتُ", "HLH": "فَاعِ لُنْ"}
FT_MUQTADAB_END: FootSpec = {"HLLH": "مُفْتَعِلُنْ", "HHLH": "مُسْتَفْعِلُنْ", "LHLH": "مُتَفْعِلُنْ"}
FT_MUJTATH_END: FootSpec = {"HLHH": "فَاعِلَاتُنْ", "LLHH": "فَعِلَاتُنْ", "HH": "فَالُنْ", "HLS": "فَاعِلَاتْ", "HLHL": "فَاعِلَاتُ"}

FT_MUTADARAK_FOOT: FootSpec = {"HLH": "فَاعِلُنْ", "LLH": "فَعِلُنْ", "HH": "فَعْلُنْ"}
FT_MUTADARAK_END: FootSpec = {
    "HLH": "فَاعِلُنْ", "LLH": "فَعِلُنْ", "HH": "فَعْلُنْ",
    "HLS": "فَاعِلَانْ", "LLS": "فَعِلَانْ", "HS": "فَعْلَانْ",
}

# Lattice Grammar Definition for all 16 Khalil meters:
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
    "hazaj": ("الهزج", [[FT_MAFAILUN_HASHW, FT_HAZAJ_END]]),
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
            [FT_FAILATUN, FT_FAILATUN, FT_RAMAL_END],
            [FT_FAILATUN, FT_RAMAL_END],
        ],
    ),
    "sari": ("السريع", [[FT_MUSTAFILUN, FT_MUSTAFILUN, FT_SARI_END]]),
    "munsarih": ("المنسرح", [[FT_MUSTAFILUN, FT_MAFULATU, FT_MUNSARIH_END]]),
    "khafif": (
        "الخفيف",
        [
            [FT_FAILATUN, FT_KHAFIF_MID, FT_KHAFIF_END],
            [FT_FAILATUN, FT_KHAFIF_MID],
        ],
    ),
    "mudari": ("المضارع", [[FT_MAFAILUN_HASHW, FT_MUDARI_END]]),
    "muqtadab": ("المقتضب", [[FT_MAFULATU, FT_MUQTADAB_END]]),
    "mujtath": ("المجتث", [[FT_KHAFIF_MID, FT_MUJTATH_END]]),
    "mutaqarib": (
        "المتقارب",
        [
            [FT_FAULUN_HASHW, FT_FAULUN_HASHW, FT_FAULUN_HASHW, FT_FAULUN_END],
            [FT_FAULUN_HASHW, FT_FAULUN_HASHW, FT_FAULUN_END],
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

EVAL_METER_RANKING: List[str] = [
    "tawil", "basit", "wafir", "kamil", "khafif", "mutaqarib", "ramal",
    "munsarih", "sari", "madid", "rajaz", "mutadarak", "hazaj",
    "mujtath", "muqtadab", "mudari",
]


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


class EvalArudVerifier:
    """
    Independent Syllable-Phonology + DP Taf'ila-Lattice Arud Evaluator.
    Used exclusively for clean evaluation (ArudBench-OOD) & anti-reward-hacking audit.
    """

    def __init__(self) -> None:
        self._grammar = METER_LATTICE_GRAMMAR
        # Pre-expand exact target weight sets per meter for fast DP distance computation
        self._expanded_targets: Dict[str, List[str]] = {}
        for m, (_, variants) in self._grammar.items():
            targets: List[str] = []
            for foot_list in variants:
                for combo in itertools.product(*(f.keys() for f in foot_list)):
                    targets.append("".join(combo))
            self._expanded_targets[m] = targets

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
          'M' = vowel lengthening / madd coda (equivalent in weight to C coda, droppable in hiatus!)
        Returns up to 16 valid phonological readings (accounting for optional ha/mim ishba').
        """
        clean = NON_AR_RE.sub(" ", text.strip())
        words = [w for w in clean.split() if w]
        if not words:
            return [[]]

        # Each item is a tuple of alternative phoneme fragments, e.g. (("C","V"),) or (("C","V"), ("C","V","M"))
        stream: List[Tuple[Tuple[str, ...], ...]] = []

        for w_idx, raw_w in enumerate(words):
            w = LEXICAL_PHONETIC_OVERRIDES.get(raw_w, raw_w)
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
                elif stream[-1] == (("C", "V"), ("C", "V", "M")):
                    stream[-1] = (("C", "V"),)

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

                # 2. Post-prefix hamzat wasl (وَ/فَ/بِ/كَ/لِ + ال / اسْ)
                if (
                    i == 1
                    and ch in ("ا", "ٱ")
                    and not ds
                    and prev_ch in ("و", "ف", "ب", "ك", "ل")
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
                        if ch == "ا" and prev_ch == "و" and not prev_ds and i >= 2 and DAMMA_CH in g[i - 2][1]:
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
                        stream.append((("C", "V", "C"),))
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
                    # Optional ishba' on word-final ـهُ/ـهِ (or هُمُ/كُمُ) inside hemistich
                    if (
                        i == n - 1
                        and w_idx < len(words) - 1
                        and ch == "ه"
                        and bool(ds & {DAMMA_CH, KASRA_CH})
                        and stream
                    ):
                        stream.append((("C", "V"), ("C", "V", "M")))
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
            elif stream[-1] == (("C", "V"), ("C", "V", "M")):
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
                    # Found syllable nucleus CV; inspect trailing codas (M or C not followed by V)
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
                    # Stray consonant onset without vowel (rare); skip or attach to previous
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
        _, variants = self._grammar[meter]
        n = len(weight_str)
        for foot_specs in variants:
            k = len(foot_specs)
            # DP table: dp[foot_idx][pos] = list of matched taf'ila names reaching pos
            dp: List[Dict[int, List[str]]] = [{} for _ in range(k + 1)]
            dp[0][0] = []
            for f_idx, f_spec in enumerate(foot_specs):
                for pos, path in dp[f_idx].items():
                    for pat, name in f_spec.items():
                        end = pos + len(pat)
                        if end <= n and weight_str[pos:end] == pat:
                            if end not in dp[f_idx + 1]:
                                dp[f_idx + 1][end] = path + [name]
            if n in dp[k]:
                return dp[k][n]
        return None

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

    def closest_meter_distance(self, weight_str: str, meter: Optional[str] = None) -> int:
        """Compute exact minimum syllable-weight edit distance to valid Khalil lattice."""
        if not weight_str:
            return 99
        meters = [meter] if (meter and meter in self._expanded_targets) else list(self._expanded_targets.keys())
        best = 99
        for m in meters:
            for tgt in self._expanded_targets[m]:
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
        clean = NON_AR_RE.sub(" ", ajuz.strip())
        words = [w for w in clean.split() if w]
        if not words:
            return None, None, None
        g = EvalArudVerifier._segment_word_graphemes(words[-1])
        if not g:
            return None, None, None

        idx = len(g) - 1
        haraka = "sukun"

        # Strip wasl letters (alif-fariqa ـُوا, final madd ا/ى/ي/و, or pronoun/pause ه/ة)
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
        elif c == "ه" and idx > 0 and (g[idx - 1][0] not in ("ا", "و", "ي") or SHADDA_CH in g[idx - 1][1]):
            idx -= 1
            c, ds = g[idx]
        elif c == "ة" and idx > 0:
            idx -= 1
            c, ds = g[idx]

        # Handle ـهَا suffix
        if c == "ه" and idx > 0 and g[-1][0] == "ا" and g[idx - 1][0] not in ("ا", "و", "ي"):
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

        # Detect Ridf (long vowel immediately preceding Rawi)
        ridf: Optional[str] = None
        if idx >= 1:
            pc, pds = g[idx - 1]
            if pc == "ا" and not pds:
                ridf = "alif"
            elif pc in ("و", "ي") and not pds:
                ridf = "waw_ya"

        return c, haraka, ridf

    def evaluate_bayt(
        self,
        sadr: str,
        ajuz: str,
        target_meter: Optional[str] = None,
    ) -> EvalVerifyResult:
        """Independently evaluate a vocalized Arabic bayt via Syllable-DP Taf'ila Lattice."""
        notes: List[str] = []
        is_tadwir = sadr.rstrip().endswith("ـ") or ajuz.lstrip().startswith("ـ")

        if is_tadwir:
            s_clean = sadr.rstrip().rstrip("ـ")
            a_clean = ajuz.lstrip().lstrip("ـ")
            s_weights = self.syllabify_arabic_line(s_clean, lengthen_final=False)
            a_weights = self.syllabify_arabic_line(a_clean, lengthen_final=True)
        else:
            s_weights = self.syllabify_arabic_line(sadr, lengthen_final=True)
            a_weights = self.syllabify_arabic_line(ajuz, lengthen_final=True)

        matched_map: Dict[str, Tuple[List[str], List[str], str, str]] = {}

        for m in EVAL_METER_RANKING:
            s_parse = None
            s_used = s_weights[0] if s_weights else ""
            for sw in s_weights:
                p = self.parse_meter_lattice(sw, m)
                if p is not None:
                    s_parse = p
                    s_used = sw
                    break
            a_parse = None
            a_used = a_weights[0] if a_weights else ""
            for aw in a_weights:
                p = self.parse_meter_lattice(aw, m)
                if p is not None:
                    a_parse = p
                    a_used = aw
                    break
            if s_parse is not None and a_parse is not None:
                matched_map[m] = (s_parse, a_parse, s_used, a_used)

        # Handle tadwir boundary syllable sharing if direct split didn't match
        if is_tadwir and not matched_map:
            # Concatenate phonemes directly across tadwir boundary, syllabify whole bayt, then split
            s_clean = sadr.rstrip().rstrip("ـ")
            a_clean = ajuz.lstrip().lstrip("ـ")
            full_weights = self.syllabify_arabic_line(s_clean + a_clean, lengthen_final=True)
            for fw in full_weights:
                for m in EVAL_METER_RANKING:
                    for cut in range(4, len(fw) - 3):
                        sp = self.parse_meter_lattice(fw[:cut], m)
                        if sp is not None:
                            ap = self.parse_meter_lattice(fw[cut:], m)
                            if ap is not None:
                                matched_map[m] = (sp, ap, fw[:cut], fw[cut:])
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

        if detected:
            s_taf, a_taf, sw_out, aw_out = matched_map[detected]
            min_dist = 0
        else:
            s_taf, a_taf = [], []
            sw_out = s_weights[0] if s_weights else ""
            aw_out = a_weights[0] if a_weights else ""
            min_dist = (
                self.closest_meter_distance(sw_out, target_meter)
                + self.closest_meter_distance(aw_out, target_meter)
            )

        rawi, haraka, ridf = self.analyze_qafiya(ajuz)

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
        )


# Friendly aliases used in the published package / documentation.
ArudVerifier = EvalArudVerifier
VerifyResult = EvalVerifyResult

__all__ = [
    "ArudVerifier",
    "EvalArudVerifier",
    "VerifyResult",
    "EvalVerifyResult",
    "METER_LATTICE_GRAMMAR",
    "EVAL_METER_RANKING",
]
