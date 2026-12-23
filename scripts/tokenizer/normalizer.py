"""
Canonical Poetry Pre-Normalizer for tokenizer-shair-hybrid-36k (M0).

Implements the 4 mandatory canonical rules from 2026-12-20-tokenizer-poetry-discussion.md:
  1. Canonical Shadda + Haraka ordering: always (letter + \u0651 + haraka).
  2. Strict NO hamza normalization (أ / إ / آ / ٱ / ؤ / ئ / ء preserved).
  3. Strip tatweel (\u0640) and excess whitespace ONLY; preserve dagger alif (\u0670)
     and ishba' sila markers (\u06E5, \u06E6).
  4. Explicit Sukun Normalization (\u0652) on bare non-madd consonants inside
     vocalized words, while leaving unvocalized words 100% untouched.
"""

from __future__ import annotations

import re
from typing import List, Tuple

ARABIC_LETTERS = frozenset("ءآأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىيٱ")
DIACRITICS_SET = frozenset("\u064B\u064C\u064D\u064E\u064F\u0650\u0651\u0652\u0670\u06E5\u06E6")
SHORT_VOWELS = frozenset("\u064E\u064F\u0650")

SHADDA = "\u0651"
SUKUN = "\u0652"
FATHA = "\u064E"
DAMMA = "\u064F"
KASRA = "\u0650"
TANWIN_FATH = "\u064B"
DAGGER_ALIF = "\u0670"
SILA_WAW = "\u06E5"
SILA_YA = "\u06E6"

DIAC_RE = re.compile(r"[\u064B-\u065F\u0670\u06E5\u06E6]")
SHADDA_SWAP_RE = re.compile(r"([\u064B-\u0650\u0652\u0670])\u0651")
TATWEEL_RE = re.compile(r"\u0640+")
HORIZ_SPACE_RE = re.compile(r"[ \t\u00A0]+")
SPECIAL_OR_WORD_RE = re.compile(
    r"(<\|[^|>]+?\|>|</?[a-z_]+>|[\u0621-\u063A\u0641-\u064A\u0671\u064B-\u065F\u0670\u06E5\u06E6]+)"
)
SILA_RE = re.compile(r"[\u06E5\u06E6]")


def is_vocalized_word(word: str) -> bool:
    """Return True iff the Arabic token contains at least one diacritic mark."""
    return bool(DIAC_RE.search(word))


def _split_clusters(word: str) -> List[Tuple[str, str]]:
    """Split an Arabic word into [(base_char, diacritics_str), ...]."""
    clusters: List[Tuple[str, str]] = []
    for ch in word:
        if ch in DIACRITICS_SET:
            if clusters:
                base, diacs = clusters[-1]
                clusters[-1] = (base, diacs + ch)
            else:
                clusters.append(("", ch))
        else:
            clusters.append((ch, ""))
    return clusters


def _canonicalize_diacritics(diacs: str) -> str:
    """Order diacritics canonically: shadda -> vowel/tanwin/sukun -> dagger_alif -> sila."""
    if len(diacs) <= 1:
        return diacs
    has_shadda = SHADDA in diacs
    sila = "".join(c for c in diacs if c in (SILA_WAW, SILA_YA))
    dagger = DAGGER_ALIF if DAGGER_ALIF in diacs else ""
    core = "".join(
        c for c in diacs if c not in (SHADDA, DAGGER_ALIF, SILA_WAW, SILA_YA)
    )
    # Deduplicate identical core marks while keeping order
    seen = set()
    core_dedup = []
    for c in core:
        if c not in seen:
            seen.add(c)
            core_dedup.append(c)
    return (SHADDA if has_shadda else "") + "".join(core_dedup) + dagger + sila


def add_explicit_sukun_word(word: str) -> str:
    """
    Add explicit sukun (\u0652) to bare non-madd consonants inside a vocalized Arabic word.
    Unvocalized words are returned completely untouched.
    """
    if not word or not is_vocalized_word(word):
        return word

    clusters = [(b, _canonicalize_diacritics(d)) for b, d in _split_clusters(word)]
    n = len(clusters)
    out: List[str] = []

    for i, (ch, diacs) in enumerate(clusters):
        if diacs or ch not in ARABIC_LETTERS:
            out.append(ch + diacs)
            continue

        # Bare Arabic letter inside a vocalized word: determine whether it takes explicit sukun
        # 1. Letters that NEVER take sukun: ا, ٱ, آ, ى
        if ch in ("ا", "ٱ", "آ", "ى"):
            out.append(ch)
            continue

        prev_ch, prev_diacs = clusters[i - 1] if i > 0 else ("", "")
        next_ch, next_diacs = clusters[i + 1] if i + 1 < n else ("", "")

        # 2. Solar Lam of definite article (ال + C+shadda), e.g. الشَّمْسُ, اللّٰه
        if (
            ch == "ل"
            and i >= 1
            and prev_ch in ("ا", "ٱ")
            and prev_diacs == ""
            and SHADDA in next_diacs
        ):
            out.append(ch)
            continue

        # 3. Madd Waw after Damma (e.g. يَقُولُ, كَتَبُوا, أُولَٰئِكَ, عَمْرُو)
        if ch == "و" and DAMMA in prev_diacs:
            out.append(ch)
            continue

        # 4. Madd Ya after Kasra (e.g. فِي, حَبِيبٍ, الَّذِي)
        if ch == "ي" and KASRA in prev_diacs:
            out.append(ch)
            continue

        # 5. Silent Waw in عَمْرُو (if preceded by ر with sukun/vowel at word end)
        if ch == "و" and i == n - 1 and prev_ch == "ر" and i >= 2 and clusters[i - 2][0] == "م":
            out.append(ch)
            continue

        # 6. Silent Alif/Lam in rare pre-shadda assimilation (لِلَّهِ -> لِ + لَّ + هِ)
        if ch == "ل" and i == 1 and prev_ch == "ل" and prev_diacs == KASRA and SHADDA in next_diacs:
            out.append(ch)
            continue

        # Otherwise: genuine quiescent consonant -> add explicit sukun!
        out.append(ch + SUKUN)

    return "".join(out)


def add_explicit_sukun(text: str) -> str:
    """Apply explicit sukun normalization to every vocalized Arabic word in text."""
    def _repl(m: re.Match) -> str:
        tok = m.group(0)
        if tok.startswith("<"):
            return tok
        return add_explicit_sukun_word(tok)

    return SPECIAL_OR_WORD_RE.sub(_repl, text)


def normalize_poetry_canonical(text: str, explicit_sukun: bool = True) -> str:
    """
    Canonical lossless pre-normalization for Arabic poetry & mixed prose/poetry:
      - Preserves all hamzas (أ إ آ ٱ ؤ ئ ء), dagger alif (\u0670), sila (\u06E5 \u06E6)
      - Strips tatweel (\u0640) and normalizes line endings / horizontal spaces
      - Orders shadda before haraka/tanwin
      - Optionally inserts explicit sukun on bare non-madd consonants in vocalized words
      - Leaves unvocalized prose words 100% untouched
    """
    if not text:
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    s = TATWEEL_RE.sub("", s)
    s = SHADDA_SWAP_RE.sub(SHADDA + r"\1", s)
    s = HORIZ_SPACE_RE.sub(" ", s)
    # Clean trailing spaces on lines while preserving newlines
    s = "\n".join(line.strip() for line in s.split("\n"))
    if explicit_sukun:
        s = add_explicit_sukun(s)
    return s


def strip_sila_for_display(text: str) -> str:
    """Remove internal prosodic sila markers (\u06E5, \u06E6) for clean user-facing Arabic display."""
    return SILA_RE.sub("", text)
