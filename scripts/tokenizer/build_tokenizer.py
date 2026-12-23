#!/usr/bin/env python3
"""
Build tokenizer-shair-hybrid-36k.json (M0 Deliverable).

Architecture: Syllabic-Constrained Grapheme-Atomic Dual-Regime BPE
  - Base (IDs 0..32767): Exact v2 tokenizer-32k-balanced.json preserved bit-for-bit
    so unvocalized prose retains 100% identical token IDs & 1.43 tok/word fertility.
  - Expansion (IDs 32768..36863, +4,096 tokens -> total 36,864, mod 64 == 0):
      * Tier 0 (96 tokens): Special structural, prosodic, meter, rawi & task tokens.
      * Tier 1 (~740 tokens): Complete Grapheme-Atomic vocalized base (C+V, C+sukun,
        C+shadda+V, C+tanwin, C+tanwin+alif, C+dagger_alif, C+sila, Al-, and word-initial ĠC+V).
      * Tier 2 (~3,260 tokens): Prosody-respecting single-syllable units (CVV, ĠCVV,
        shadda+CVV, alif-fariqa -ُوا, and frequency/phonotactically ranked CVC & ĠCVC).
  - PreTokenizer: Dual-Regime Sequence([Stage1_WordSplit, Stage2_ProsodicSyllabifier, ByteLevel(use_regex=False)])
      * Unvocalized words bypass Stage 2 completely -> 100% identical to v2.
      * Vocalized words are segmented into prosodic single-syllable units with explicit
        Rhyme/Rawi boundary protection (final rawi never fused into preceding stem).
"""
from __future__ import annotations

import os
import sys

import copy
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from tokenizers import Regex, Tokenizer, pre_tokenizers

# Release-package bootstrap: prefer the copies bundled in this repository
# (normalizer / leakage_guard / verifier_eval) over the archival poetry-m0
# layout, so this script also runs from the repository root.
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _bundled in (_REPO_ROOT / "scripts" / "tokenizer",
                 _REPO_ROOT / "eval" / "arudbench_ood",
                 _REPO_ROOT / "app" / "core"):
    if str(_bundled) not in sys.path:
        sys.path.insert(0, str(_bundled))

from normalizer import (
    DAGGER_ALIF,
    DAMMA,
    FATHA,
    KASRA,
    SHADDA,
    SILA_WAW,
    SILA_YA,
    SUKUN,
    TANWIN_FATH,
    normalize_poetry_canonical,
)

BASE_TOKENIZER_PATH = Path(os.environ.get("ARABIC_BASE_TOKENIZER", "work_dir/base_v2_tokenizer.json"))
OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR.parent / "data"
OUTPUT_TOKENIZER_PATH = OUT_DIR / "tokenizer-shair-hybrid-36k.json"
MANIFEST_PATH = OUT_DIR / "vocab_manifest.json"

TARGET_VOCAB_SIZE = 36864  # 32,768 + 4,096 (mod 64 == 0 for Tensor Cores)
BASE_VOCAB_SIZE = 32768
EXPANSION_BUDGET = TARGET_VOCAB_SIZE - BASE_VOCAB_SIZE  # 4,096

# =============================================================================
# Dual-Regime PreTokenizer Regexes (Pure Rust fancy-regex inside tokenizer.json)
# =============================================================================
_C = r"[\u0621-\u063A\u0641-\u064A\u0671]"
_V = r"[\u064E\u064F\u0650]"
_DIAC = r"[\u064B-\u065F\u0670\u06E5\u06E6]"
_AR = r"[\u0621-\u063A\u0641-\u064A\u0671\u064B-\u065F\u0670\u06E5\u06E6]"

STAGE1_REGEX = (
    rf" ?{_AR}*{_DIAC}{_AR}*"
    r"|'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)

STAGE2_REGEX = "|".join([
    # 1. Prefix وَ/فَ/كَ before hamzat wasl (prevents وَا stealing ا of الْ/الشَّ/اسْ)
    rf"^ ?[وفك]\u064E(?=[اٱ](?:ل\u0652|ل{_C}\u0651|{_C}\u0652))",
    # 2. Lunar definite article الْ / ٱلْ
    r"(?:^ ?)?[اٱ]ل\u0652",
    # 3. Solar definite article ال / ٱل before shadda consonant
    rf"(?:^ ?)?[اٱ]ل(?={_C}\u0651)",
    # 4. Word-initial bare hamzat wasl ا/ٱ before C+sukun (e.g., اسْتَقْبَلَ)
    rf"^ ?[اٱ](?={_C}\u0652)",
    # 5. Alif fariqa (waw al-jama'a: C+shadda?+damma+waw+alif)
    rf" ?{_C}\u0651?\u064Fوا(?!{_DIAC})",
    # 6. Tanwin fath + alif / alif maqsura (10)
    rf" ?{_C}\u0651?\u064B[اى](?!{_DIAC})",
    # 7. Ishba' sila markers (هُۥ, هِۦ, مُۥ)
    rf" ?{_C}\u0651?(?:\u064F\u06E5|\u0650\u06E6)",
    # 8. Dagger alif (هٰ, ذٰ, لٰ, رٰ)
    rf" ?{_C}\u0651?\u064E?\u0670",
    # 9. Long open syllable CVV (10)
    rf" ?{_C}\u0651?(?:\u064E[اى]|\u064Fو|\u0650ي)(?!{_DIAC})",
    # 10. Monosyllabic CVC particle (entire word is C+V+C+sukun, e.g. مِنْ قَدْ عَنْ لَمْ)
    rf"^ ?{_C}{_V}{_C}\u0652$",
    # 11. Non-final closed syllable CVC (rhyme-protected: never fuses final sukun rawi!)
    rf" ?{_C}{_V}{_C}\u0652(?!$)",
    # 12. Grapheme-Atomic unit (C + optional shadda + diacritic, or C + shadda)
    rf" ?{_C}\u0651?(?:[\u064B-\u0650\u0652]|\u0651)",
    # 13. Bare Alif-madda آ inside a vocalized word (e.g. آمَالُ)
    rf" ?آ(?={_AR}*{_DIAC})",
])


# =============================================================================
# ByteLevel Encoder / Decoder Utilities (exact GPT-2 / HF ByteLevel bijection)
# =============================================================================
def _bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


B2U = _bytes_to_unicode()
U2B = {v: k for k, v in B2U.items()}


def text_to_bytelevel(s: str) -> str:
    return "".join(B2U[b] for b in s.encode("utf-8"))


def bytelevel_to_text(bl: str) -> str:
    return bytes(U2B[c] for c in bl).decode("utf-8", errors="replace")


# =============================================================================
# Tier 0: 96 Special Structural, Prosodic, Meter, Rawi & Control Tokens
# =============================================================================
SPECIAL_TOKENS_96: List[str] = [
    # 16 structural & task tokens
    "<|sadr|>", "<|tadwir|>", "<|ajuz|>",
    "<|arud|>", "</arud>",
    "<|bayt|>", "</bayt>",
    "<|poem|>", "</poem>",
    "<|meter|>", "<|rhyme|>", "<|theme|>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",
    "<|fix|>",
    # 16 classical Khalil meters
    "<|bahr:tawil|>", "<|bahr:madid|>", "<|bahr:basit|>", "<|bahr:wafir|>",
    "<|bahr:kamil|>", "<|bahr:hazaj|>", "<|bahr:rajaz|>", "<|bahr:ramal|>",
    "<|bahr:sari|>", "<|bahr:munsarih|>", "<|bahr:khafif|>", "<|bahr:mudari|>",
    "<|bahr:muqtadab|>", "<|bahr:mujtath|>", "<|bahr:mutaqarib|>", "<|bahr:mutadarak|>",
    # 34 Rawi letter tags (ASCII-safe names for 100% tokenizers 0.23 + 1.0 parity)
    "<|rawi:hamza|>", "<|rawi:alif|>", "<|rawi:alif_hamza_above|>", "<|rawi:alif_hamza_below|>",
    "<|rawi:ba|>", "<|rawi:ta|>", "<|rawi:tha|>", "<|rawi:jim|>",
    "<|rawi:ha_dotless|>", "<|rawi:kha|>", "<|rawi:dal|>", "<|rawi:dhal|>",
    "<|rawi:ra|>", "<|rawi:zay|>", "<|rawi:sin|>", "<|rawi:shin|>",
    "<|rawi:sad|>", "<|rawi:dad|>", "<|rawi:ta_emph|>", "<|rawi:za_emph|>",
    "<|rawi:ayn|>", "<|rawi:ghayn|>", "<|rawi:fa|>", "<|rawi:qaf|>",
    "<|rawi:kaf|>", "<|rawi:lam|>", "<|rawi:mim|>", "<|rawi:nun|>",
    "<|rawi:ha|>", "<|rawi:waw|>", "<|rawi:ya|>", "<|rawi:ta_marbuta|>",
    "<|rawi:alif_maqsura|>", "<|rawi:alif_madda|>",
    # 8 Qafiya & Haraka tags
    "<|haraka:fatha|>", "<|haraka:damma|>", "<|haraka:kasra|>", "<|haraka:sukun|>",
    "<|qafiya:mutlaqa|>", "<|qafiya:muqayyada|>", "<|ridf:a|>", "<|ridf:uy|>",
    # 22 Taf'ila & Poem-Length control tags
    "<|tafila:faulun|>", "<|tafila:mafailun|>", "<|tafila:mustafilun|>",
    "<|tafila:failatun|>", "<|tafila:mutafailun|>", "<|tafila:mufaalatun|>",
    "<|tafila:failun|>", "<|tafila:mafulatu|>", "<|tafila:faalun|>",
    "<|tafila:faul|>", "<|tafila:mutfailun|>", "<|tafila:failat|>",
    "<|tafila:mufaltun|>", "<|tafila:mustaf_ilun|>",
    "<|count:2|>", "<|count:4|>", "<|count:6|>", "<|count:8|>",
    "<|count:10|>", "<|count:12|>", "<|count:15|>", "<|count:20|>",
]
assert len(SPECIAL_TOKENS_96) == 96, f"Expected 96 special tokens, got {len(SPECIAL_TOKENS_96)}"

# =============================================================================
# Arabic Phonological Inventory & Phonotactic Weights (Classical Arabic)
# =============================================================================
# Letters that take full vocalization (34 consonants; excluding bare madd-only ى/آ/ا/ٱ)
CONSONANTS_FULL = list("أإؤئءبتثجحخدذرزسشصضطظعغفقكلمنهوي")
CONSONANTS_WITH_TA_MARBUTA = CONSONANTS_FULL + ["ة"]
SHADDA_CONSONANTS = list("بتثجحخدذرزسشصضطظعغفقكلمنهوي")

# Relative frequencies of Arabic consonants in classical Arabic poetry (for ranking unseen CVCs)
ONSET_WEIGHT: Dict[str, float] = {
    "ل": 10.0, "م": 9.8, "و": 9.5, "ب": 9.2, "ن": 9.0, "ت": 8.8, "ي": 8.5,
    "ر": 8.2, "ف": 8.0, "ع": 7.8, "ق": 7.5, "ك": 7.3, "س": 7.0, "ح": 6.8,
    "د": 6.6, "أ": 6.5, "ه": 6.2, "إ": 5.8, "ج": 5.5, "ش": 5.3, "ص": 5.0,
    "خ": 4.8, "ط": 4.5, "ز": 4.3, "ذ": 4.0, "غ": 3.8, "ض": 3.6, "ث": 3.4,
    "ظ": 3.0, "ئ": 2.6, "ؤ": 2.2, "ء": 2.0,
}

CODA_WEIGHT: Dict[str, float] = {
    "ن": 10.0, "ل": 9.8, "ر": 9.5, "م": 9.3, "د": 8.8, "س": 8.4, "ب": 8.2,
    "ت": 8.0, "ع": 7.8, "ي": 7.6, "و": 7.5, "ح": 7.2, "ف": 7.0, "ق": 6.8,
    "ك": 6.5, "ه": 6.2, "ج": 5.8, "ش": 5.5, "ص": 5.2, "خ": 4.8, "ز": 4.5,
    "ط": 4.3, "أ": 4.2, "ذ": 4.0, "ض": 3.7, "غ": 3.5, "ث": 3.2, "ظ": 2.6,
    "ئ": 2.2, "ؤ": 2.0,
}

VOWEL_WEIGHT: Dict[str, float] = {FATHA: 1.35, KASRA: 1.05, DAMMA: 0.90}

# Guaranteed high-value Arabic poetry / prosody / taf'ila CVC syllables (bare + Ġ-initial)
PRIORITY_CVC: List[str] = [
    # Taf'ila building blocks
    "مُسْ", "تَفْ", "عِلْ", "لُنْ", "فَعْ", "فِعْ", "فُعْ", "مَفْ", "مُتْ", "عَنْ", "عَلْ",
    # Particles & function words
    "مِنْ", "قَدْ", "لَمْ", "بَلْ", "هَلْ", "إِنْ", "أَنْ", "أَوْ", "لَوْ", "كَمْ", "كَيْ",
    "إِذْ", "مُذْ", "لَنْ", "عِنْ", "بَيْ", "فَوْ", "تَحْ", "بَعْ", "قَبْ", "حَوْ", "دُوْ",
    "لَيْ", "غَيْ", "خَيْ", "شَيْ", "أَيْ", "عَيْ", "زَيْ", "ضَيْ", "طَيْ", "قَيْ", "سَيْ",
    "يَوْ", "قَوْ", "مَوْ", "لَوْ", "نَوْ", "صَوْ", "شَوْ", "رَوْ", "دَوْ", "تَوْ", "بَوْ",
    # High-frequency poetry roots & stems
    "قَلْ", "نَفْ", "عَقْ", "صَبْ", "فَجْ", "بَدْ", "نَجْ", "شَمْ", "بَحْ", "نَهْ", "دَهْ",
    "عَزْ", "مَجْ", "فَضْ", "حَمْ", "شَكْ", "ذِكْ", "فِكْ", "حُزْ", "حُسْ", "صِدْ", "عِلْ",
    "جَهْ", "ظُلْ", "أَرْ", "أَهْ", "مَنْ", "كُنْ", "تَكْ", "يَكْ", "أَسْ", "إِسْ", "مُسْ",
    "نَبْ", "سِقْ", "تَأْ", "يَأْ", "نَأْ", "رَأْ", "شَأْ", "كُتْ", "سُفْ", "مُلْ", "خَلْ",
    "وَقْ", "وَصْ", "وَجْ", "وَعْ", "وَفْ", "وَهْ", "حَرْ", "دَرْ", "كَرْ", "فَرْ", "مَرْ",
    "عَصْ", "قَصْ", "نَصْ", "بَصْ", "أَصْ", "تَرْ", "بَرْ", "سَرْ", "غَرْ", "ضَرْ", "شَرْ",
    "نَظْ", "مَظْ", "عَظْ", "أَعْ", "أَقْ", "أَمْ", "أَلْ", "أَبْ", "أَدْ", "أَحْ", "أَخْ",
    "أَرْ", "أَزْ", "أَشْ", "أَصْ", "أَضْ", "أَطْ", "أَظْ", "أَغْ", "أَفْ", "أَكْ", "أَنْ",
    "يَسْ", "تَسْ", "نَسْ", "مَسْ", "يَسْ", "يَعْ", "تَعْ", "نَعْ", "يَقْ", "تَقْ", "نَقْ",
    "يَرْ", "تَرْ", "نَرْ", "يَدْ", "تَدْ", "نَدْ", "يَبْ", "تَبْ", "نَبْ", "يَجْ", "تَجْ",
    "يَحْ", "تَحْ", "نَحْ", "يَخْ", "تَخْ", "يَذْ", "يَزْ", "يَشْ", "يَصْ", "يَضْ", "يَطْ",
    "يَظْ", "يَغْ", "يَفْ", "تَفْ", "نَفْ", "يَلْ", "تَلْ", "يَمْ", "تَمْ", "يَنْ", "تَنْ",
    "يَهْ", "تَهْ", "مُحْ", "مُخْ", "مُدْ", "مُرْ", "مُشْ", "مُصْ", "مُضْ", "مُطْ", "مُعْ",
    "مُغْ", "مُفْ", "مُقْ", "مُكْ", "مُلْ", "مُنْ", "مُهْ", "مَجْ", "مَحْ", "مَخْ", "مَدْ",
    "مَشْ", "مَصْ", "مَضْ", "مَطْ", "مَعْ", "مَغْ", "مَقْ", "مَكْ", "مَلْ", "مَهْ",
    "حُمْ", "كُمْ", "هُمْ", "تُمْ", "نُمْ", "سُمْ", "لُمْ", "رُمْ", "عُمْ", "قُمْ",
    "مِثْ", "مِصْ", "فِتْ", "عِشْ", "عِزْ", "رِزْ", "حِفْ", "حِكْ", "نِعْ", "بِنْ", "كِنْ",
    "رُحْ", "رُشْ", "سُبْ", "صُبْ", "طُفْ", "ظُفْ", "عُذْ", "عُرْ", "عُشْ", "غُصْ", "فُتْ",
    "قُدْ", "قُرْ", "قُطْ", "كُفْ", "لُطْ", "مُزْ", "نُصْ", "نُطْ", "هُدْ", "وُدْ", "وُسْ",
]


class BPESimulator:
    """
    Exact BPE merge simulator over ByteLevel strings so every added token
    is guaranteed to have a minimal, valid, collision-free BPE merge chain.
    """

    def __init__(self, vocab: Dict[str, int], merges: List[List[str]]) -> None:
        self.vocab: Dict[str, int] = dict(vocab)
        self.merges: List[List[str]] = [list(m) for m in merges]
        self.ranks: Dict[Tuple[str, str], int] = {
            (m[0], m[1]): i for i, m in enumerate(self.merges)
        }
        self.next_id: int = max(self.vocab.values()) + 1

    def encode_word_bl(self, bl_word: str) -> List[str]:
        """Run standard greedy-lowest-rank BPE on a single ByteLevel pre-token string."""
        symbols = list(bl_word)
        if len(symbols) <= 1:
            return symbols
        while True:
            best_rank = None
            best_pair = None
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                rank = self.ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            ab = a + b
            new_symbols: List[str] = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                    new_symbols.append(ab)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols
            if len(symbols) <= 1:
                break
        return symbols

    def add_token_with_merges(
        self,
        unicode_piece: str,
        max_vocab_size: int,
    ) -> Tuple[bool, List[str]]:
        """
        Ensure `unicode_piece` becomes a single BPE token by appending only the
        minimal needed merges. Returns (added_or_exists, newly_added_bl_tokens).
        """
        bl = text_to_bytelevel(unicode_piece)
        if bl in self.vocab:
            # Verify it actually merges to [bl]; if not, check how many merges needed
            cur = self.encode_word_bl(bl)
            if cur == [bl]:
                return True, []
            # If already in vocab as unmerged piece, don't duplicate
            return True, []

        cur = self.encode_word_bl(bl)
        if len(cur) == 1 and cur[0] == bl:
            return True, []

        # Count how many new vocab entries are needed (len(cur) - 1 merges)
        needed_tokens: List[Tuple[str, str, str]] = []
        sim = list(cur)
        while len(sim) > 1:
            # Left-to-right merge (preserves atomic prefix merges cleanly)
            a, b = sim[0], sim[1]
            ab = a + b
            needed_tokens.append((a, b, ab))
            sim = [ab] + sim[2:]

        new_vocab_needed = sum(1 for _, _, ab in needed_tokens if ab not in self.vocab)
        if self.next_id + new_vocab_needed > max_vocab_size:
            return False, []

        added_bl: List[str] = []
        for a, b, ab in needed_tokens:
            if (a, b) not in self.ranks:
                self.ranks[(a, b)] = len(self.merges)
                self.merges.append([a, b])
            if ab not in self.vocab:
                self.vocab[ab] = self.next_id
                self.next_id += 1
                added_bl.append(ab)

        # Verify exact single-token reachability
        final_enc = self.encode_word_bl(bl)
        assert final_enc == [bl], (
            f"Merge chain failed for {repr(unicode_piece)}: got {final_enc}, expected {[bl]}"
        )
        return True, added_bl


def mine_corpus_syllables(corpus_path: Path) -> Counter:
    """Extract vocalized syllable frequencies from the local classical corpus (non-OOD)."""
    p1 = pre_tokenizers.Split(Regex(STAGE1_REGEX), behavior="isolated")
    p2 = pre_tokenizers.Split(Regex(STAGE2_REGEX), behavior="isolated")
    seq = pre_tokenizers.Sequence([p1, p2])
    counts: Counter = Counter()
    if not corpus_path.exists():
        return counts
    diac_re = re.compile(r"[\u064B-\u065F\u0670\u06E5\u06E6]")
    for line in corpus_path.read_text(encoding="utf-8").splitlines():
        line = normalize_poetry_canonical(line, explicit_sukun=True)
        # Remove special tokens before counting
        line = re.sub(r"<\|[^|>]+?\|>", " ", line)
        for piece, _ in seq.pre_tokenize_str(line):
            if diac_re.search(piece):
                counts[piece] += 1
    return counts


def build_tier1_atomic_candidates() -> List[str]:
    """
    Generate the complete Grapheme-Atomic base inventory:
      - Definite articles: الْ, ٱلْ, ' الْ', ' ٱلْ'
      - Short vowels & sukun on all consonants: C + {َ, ُ, ِ, ْ}
      - Word-initial short vowels: ' ' + C + {َ, ُ, ِ}
      - Shadda + vowel/bare: C + {َّ, ُّ, ِّ, ّ}
      - Tanwin: C + {ً, ٌ, ٍ, ًا, ًّ, ٌّ, ٍّ}
      - Dagger alif combos (هٰ, ذٰ, لٰ, رٰ, ...)
      - Ishba' sila combos (هُۥ, هِۦ, مُۥ, ...)
    """
    cands: List[str] = []
    seen: Set[str] = set()

    def add(s: str) -> None:
        if s not in seen:
            seen.add(s)
            cands.append(s)

    # Definite article (lunar)
    for p in ("الْ", " الْ", "ٱلْ", " ٱلْ"):
        add(p)

    # 1. C + short vowel & sukun (non-initial)
    for c in CONSONANTS_WITH_TA_MARBUTA:
        for v in (FATHA, DAMMA, KASRA):
            add(c + v)
        if c != "ة":
            add(c + SUKUN)
    add("ة" + SUKUN)  # rare pause form e.g. الْجِدَهْ / مَفْسَدَهْ

    # 2. Word-initial ' ' + C + short vowel (and ' آ', ' أَ', ' إِ', etc.)
    for c in CONSONANTS_FULL:
        for v in (FATHA, DAMMA, KASRA):
            add(" " + c + v)
    add(" آ")

    # 3. Shadda + vowel (01) and bare shadda
    for c in SHADDA_CONSONANTS:
        for v in (FATHA, DAMMA, KASRA):
            add(c + SHADDA + v)
        add(c + SHADDA)

    # 4. Tanwin (10): ً, ٌ, ٍ, ًا, ًى
    for c in CONSONANTS_WITH_TA_MARBUTA:
        for t in (TANWIN_FATH, "\u064C", "\u064D"):
            add(c + t)
        if c not in ("ة", "ء"):
            add(c + TANWIN_FATH + "ا")
    # Common alif-maqsura tanwin (فَتًى, نَدًى, أَذًى, مًى, دًى, هًى, رًى, عًى)
    for c in "تدرعمنهوسضصقكفبجحل":
        add(c + TANWIN_FATH + "ى")

    # 5. Shadda + Tanwin (rare but prosodically 010)
    for c in SHADDA_CONSONANTS:
        for t in (TANWIN_FATH, "\u064C", "\u064D"):
            add(c + SHADDA + t)
        add(c + SHADDA + TANWIN_FATH + "ا")

    # 6. Dagger alif combos (هٰ, ذٰ, لٰ, رٰ, مٰ, نٰ, طٰ, كٰ, ثٰ, سٰ, يٰ, بٰ, إٰ, لّٰ)
    for c in "هذلرمنطكثسيب":
        add(c + DAGGER_ALIF)
        add(" " + c + DAGGER_ALIF)
        add(c + FATHA + DAGGER_ALIF)
    add("ل" + SHADDA + DAGGER_ALIF)
    add("ل" + SHADDA + FATHA + DAGGER_ALIF)

    # 7. Ishba' sila markers (هُۥ, هِۦ, مُۥ, كُۥ, نِۦ, بِۦ, لِۦ, فِۦ)
    for c in "همكنبلف":
        add(c + DAMMA + SILA_WAW)
        add(c + KASRA + SILA_YA)
    add(" " + "ه" + DAMMA + SILA_WAW)
    add(" " + "ه" + KASRA + SILA_YA)

    return cands


def build_tier2_syllabic_candidates(corpus_counts: Counter) -> List[str]:
    """
    Generate Prosody-Respecting Tier 2 Syllables (strictly single prosodic unit 10 or 010):
      2A. All productive CVV (C + َ[ا/ى], ُو, ِي), word-initial ĠCVV, shadda+CVV, alif-fariqa -ُوا
      2B. Ranked CVC & ĠCVC syllables (empirical corpus freq + priority list + Arabic phonotactic score)
    """
    cands: List[str] = []
    seen: Set[str] = set()

    def add(s: str) -> None:
        if s not in seen:
            seen.add(s)
            cands.append(s)

    # 2A-1: Non-initial CVV (C + fatha+alif, fatha+maqsura, damma+waw, kasra+ya)
    for c in CONSONANTS_FULL:
        add(c + FATHA + "ا")
        add(c + DAMMA + "و")
        add(c + KASRA + "ي")
    for c in "لمنرفدعتبسقكحجصضطظغخذهويشث":
        add(c + FATHA + "ى")

    # 2A-2: Word-initial ĠCVV
    for c in CONSONANTS_FULL:
        add(" " + c + FATHA + "ا")
        add(" " + c + DAMMA + "و")
        add(" " + c + KASRA + "ي")
    for c in "لمنرفدعتبسقكحج":
        add(" " + c + FATHA + "ى")

    # 2A-3: Shadda + CVV (010, e.g., نَّا, لَّا, مَّا, رَّا, سَّا, حَّا, بَّا, دَّا, يَّا, نِّي, لِّي, ...)
    for c in SHADDA_CONSONANTS:
        add(c + SHADDA + FATHA + "ا")
        add(c + SHADDA + DAMMA + "و")
        add(c + SHADDA + KASRA + "ي")

    # 2A-4: Alif fariqa (ـُوا = 10, e.g. كَتَبُوا, قَالُوا, سَارُوا, ذَهَبُوا)
    for c in CONSONANTS_FULL:
        add(c + DAMMA + "وا")
    for c in "نلمردتبقسفعكجح":
        add(c + SHADDA + DAMMA + "وا")

    # 2B: Score and rank all CVC and ĠCVC syllables
    # Include observed corpus CVC syllables first with strong boost, then priority CVC, then phonotactic grid
    cvc_scores: Dict[str, float] = {}

    cvc_pattern = re.compile(rf"^ ?{_C}{_V}{_C}\u0652$")
    for piece, cnt in corpus_counts.items():
        if cvc_pattern.match(piece):
            cvc_scores[piece] = cvc_scores.get(piece, 0.0) + 1000.0 + cnt * 50.0
            # Also boost its twin (with/without leading space)
            twin = piece[1:] if piece.startswith(" ") else (" " + piece)
            cvc_scores[twin] = cvc_scores.get(twin, 0.0) + 500.0 + cnt * 20.0

    for idx, syl in enumerate(PRIORITY_CVC):
        boost = 600.0 - idx * 0.5
        cvc_scores[syl] = cvc_scores.get(syl, 0.0) + boost
        cvc_scores[" " + syl] = cvc_scores.get(" " + syl, 0.0) + boost * 0.85

    # Full phonotactically valid Arabic CVC grid
    onsets = list(ONSET_WEIGHT.keys())
    codas = list(CODA_WEIGHT.keys())
    for o in onsets:
        ow = ONSET_WEIGHT[o]
        for v in (FATHA, KASRA, DAMMA):
            vw = VOWEL_WEIGHT[v]
            for cd in codas:
                cw = CODA_WEIGHT[cd]
                # Skip phonotactically unnatural glides: وُ + وْ / يِ + يْ / identical onset==coda with damma/kasra rare
                if v == DAMMA and cd == "و":
                    continue
                if v == KASRA and cd == "ي":
                    continue
                if o == cd and o in ("ء", "ئ", "ؤ", "إ", "أ"):
                    continue
                base_score = ow * cw * vw
                if o == cd:
                    base_score *= 0.35  # geminates use shadda, not C+V+C_sukun usually
                syl = o + v + cd + SUKUN
                cvc_scores[syl] = cvc_scores.get(syl, 0.0) + base_score
                # Word-initial ĠCVC gets slightly lower prior weight (about 0.62x of bare CVC)
                cvc_scores[" " + syl] = cvc_scores.get(" " + syl, 0.0) + base_score * 0.62

    ranked_cvcs = sorted(cvc_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    for syl, _ in ranked_cvcs:
        add(syl)

    return cands


def build_hybrid_tokenizer() -> Dict:
    assert BASE_TOKENIZER_PATH.exists(), f"Base v2 tokenizer not found: {BASE_TOKENIZER_PATH}"
    base_data = json.loads(BASE_TOKENIZER_PATH.read_text(encoding="utf-8"))
    base_vocab: Dict[str, int] = base_data["model"]["vocab"]
    base_merges: List[List[str]] = base_data["model"]["merges"]
    assert len(base_vocab) == BASE_VOCAB_SIZE, f"Expected {BASE_VOCAB_SIZE}, got {len(base_vocab)}"

    # Reserve exact space for the 96 special tokens at the END (IDs 36768..36863)
    # so all BPE tokens occupy contiguous IDs 0..36767!
    max_bpe_vocab = TARGET_VOCAB_SIZE - len(SPECIAL_TOKENS_96)  # 36,768

    sim = BPESimulator(base_vocab, base_merges)

    corpus_counts = mine_corpus_syllables(DATA_DIR / "vocalized_syllable_corpus.txt")

    tier1_cands = build_tier1_atomic_candidates()
    tier2_cands = build_tier2_syllabic_candidates(corpus_counts)

    tier1_added: List[str] = []
    tier2_added: List[str] = []

    for piece in tier1_cands:
        ok, new_bls = sim.add_token_with_merges(piece, max_bpe_vocab)
        if not ok:
            raise RuntimeError(f"Ran out of vocab space during Tier 1 at {repr(piece)}")
        tier1_added.extend(new_bls)

    for piece in tier2_cands:
        if sim.next_id >= max_bpe_vocab:
            break
        ok, new_bls = sim.add_token_with_merges(piece, max_bpe_vocab)
        if ok:
            tier2_added.extend(new_bls)

    assert sim.next_id == max_bpe_vocab, (
        f"Expected BPE vocab to reach {max_bpe_vocab}, got {sim.next_id}"
    )

    # Assemble updated tokenizer JSON
    new_data = copy.deepcopy(base_data)
    new_data["model"]["vocab"] = sim.vocab
    new_data["model"]["merges"] = sim.merges

    # Install Dual-Regime Sequence PreTokenizer
    new_data["pre_tokenizer"] = {
        "type": "Sequence",
        "pretokenizers": [
            {
                "type": "Split",
                "pattern": {"Regex": STAGE1_REGEX},
                "behavior": "Isolated",
                "invert": False,
            },
            {
                "type": "Split",
                "pattern": {"Regex": STAGE2_REGEX},
                "behavior": "Isolated",
                "invert": False,
            },
            {
                "type": "ByteLevel",
                "add_prefix_space": False,
                "trim_offsets": True,
                "use_regex": False,
            },
        ],
    }

    # Add the 96 special tokens at IDs 36768..36863
    added_tokens = list(base_data.get("added_tokens", []))
    special_id_map: Dict[str, int] = {}
    for idx, st in enumerate(SPECIAL_TOKENS_96):
        tid = max_bpe_vocab + idx
        assert st not in sim.vocab, f"Special token collision: {st}"
        sim.vocab[st] = tid
        special_id_map[st] = tid
        added_tokens.append({
            "id": tid,
            "content": st,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        })
    new_data["model"]["vocab"] = sim.vocab
    new_data["added_tokens"] = added_tokens

    assert len(new_data["model"]["vocab"]) == TARGET_VOCAB_SIZE
    assert TARGET_VOCAB_SIZE % 64 == 0

    OUTPUT_TOKENIZER_PATH.write_text(
        json.dumps(new_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Immediate load verification with HuggingFace tokenizers
    tok = Tokenizer.from_file(str(OUTPUT_TOKENIZER_PATH))
    assert tok.get_vocab_size() == TARGET_VOCAB_SIZE, (
        f"Loaded vocab_size={tok.get_vocab_size()} != {TARGET_VOCAB_SIZE}"
    )

    # Save manifest for M2 Vocab Surgery & Embedding Init
    manifest = {
        "name": "tokenizer-shair-hybrid-36k",
        "architecture": "Syllabic-Constrained Grapheme-Atomic Dual-Regime BPE",
        "base_tokenizer": str(BASE_TOKENIZER_PATH),
        "base_vocab_size": BASE_VOCAB_SIZE,
        "expansion_tokens": EXPANSION_BUDGET,
        "total_vocab_size": TARGET_VOCAB_SIZE,
        "vocab_mod_64": TARGET_VOCAB_SIZE % 64,
        "base_merges_count": len(base_merges),
        "total_merges_count": len(sim.merges),
        "new_merges_count": len(sim.merges) - len(base_merges),
        "tier_breakdown": {
            "tier0_special_tokens": len(SPECIAL_TOKENS_96),
            "tier1_grapheme_atomic": len(tier1_added),
            "tier2_prosodic_syllables_cvv_cvc": len(tier2_added),
            "sum_check": len(SPECIAL_TOKENS_96) + len(tier1_added) + len(tier2_added),
        },
        "id_ranges": {
            "v2_preserved": [0, BASE_VOCAB_SIZE - 1],
            "tier1_grapheme_atomic": [BASE_VOCAB_SIZE, BASE_VOCAB_SIZE + len(tier1_added) - 1],
            "tier2_prosodic_syllables": [
                BASE_VOCAB_SIZE + len(tier1_added),
                max_bpe_vocab - 1,
            ],
            "tier0_special_tokens": [max_bpe_vocab, TARGET_VOCAB_SIZE - 1],
        },
        "special_tokens": special_id_map,
        "sample_tier1_decoded": [bytelevel_to_text(b) for b in tier1_added[:30]],
        "sample_tier2_decoded": [bytelevel_to_text(b) for b in tier2_added[:40]],
        "corpus_syllables_mined": len(corpus_counts),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"SUCCESS: Built {OUTPUT_TOKENIZER_PATH.name} | vocab={TARGET_VOCAB_SIZE} "
        f"(base={BASE_VOCAB_SIZE} + tier1={len(tier1_added)} + tier2={len(tier2_added)} "
        f"+ special={len(SPECIAL_TOKENS_96)}) | merges={len(sim.merges)}"
    )
    return manifest


if __name__ == "__main__":
    build_hybrid_tokenizer()
