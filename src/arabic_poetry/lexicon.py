"""Optional external Arabic word-list filters and text helpers for generation.

No lexicon is bundled with this repository.  Lexicon filtering is opt-in: pass
an explicit path to ``Lexicon.load`` or set ``ARABIC_LEXICON_PATH`` to a UTF-8
word list you have the right to use.  Words are matched after stripping
diacritics, with light prefix/suffix handling for the definite article, common
conjunctions/prepositions and pronoun suffixes.

The lexicon is only a morphological-plausibility heuristic; it is not a
dictionary of meaning, does not guarantee source-data licensing, and cannot
detect semantic incoherence.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable, Optional

# Diacritics stripped for lexeme lookup (same class used by the v3 pipeline)
DIACRITICS_RE = re.compile(r"[\u064b-\u0652\u0670]")
PUNCTUATION = '،؛؟!.:"«»()'
PREFIXES = ("وال", "فال", "بال", "كال", "ال", "و", "ف", "ب", "ل", "ك", "س")
SUFFIXES = ("ها", "هم", "هن", "نا", "ني", "ه", "ك", "ي")
_NORM_PREFIXES = ("وال", "فال", "بال", "كال", "ال", "و", "ف", "ب", "ل", "ك")

def strip_diacritics(text: str) -> str:
    """Remove short vowels, shadda, sukun, tanwin and dagger alif (keeps letters)."""
    return DIACRITICS_RE.sub("", text)


def default_lexicon_path() -> Optional[Path]:
    """Return the optional external lexicon path from ``ARABIC_LEXICON_PATH``.

    No lexicon is bundled with the package, so this returns ``None`` when the
    environment variable is unset or empty.
    """
    env = os.environ.get("ARABIC_LEXICON_PATH", "").strip()
    return Path(env).expanduser() if env else None


def norm_word(word: str) -> str:
    """Strip diacritics/punctuation and one common prefix (for repetition/rhyme checks)."""
    w = strip_diacritics(word).strip(PUNCTUATION)
    for prefix in _NORM_PREFIXES:
        if w.startswith(prefix) and len(w) - len(prefix) >= 2:
            return w[len(prefix):]
    return w


def split_ok(sadr: str, ajuz: str) -> bool:
    """Reject candidates where the hemistich boundary cuts a word or prefix."""
    sw, aw = sadr.split(), ajuz.split()
    if not sw or not aw:
        return False
    last = strip_diacritics(sw[-1])
    first = strip_diacritics(aw[0])
    if last in ("ال", "وال", "فال", "بال", "كال", "لل", "ولل", "فلل", "و", "ف", "ب", "ل", "ك") or len(last) == 1:
        return False
    return len(first) != 1


def rhyme_signature(ajuz: str, rawi: str) -> tuple[bool, Optional[str]]:
    """Return (ends_with_pronoun_ha, final_haraka) to guard against iqwaa/wasl shifts.

    ``final_haraka`` is the last short-vowel/sukun mark in the final word; used to
    keep the rawi vowel consistent across the bayts of one poem.
    """
    last_raw = ajuz.split()[-1].strip(PUNCTUATION)
    stripped = strip_diacritics(last_raw)
    ends_ha = (rawi != "ه") and stripped.endswith("ه")
    harakas = [ch for ch in last_raw[-4:] if ch in ("\u064e", "\u064f", "\u0650", "\u0652")]
    final_h = harakas[-1] if harakas else None
    return ends_ha, final_h


def rep_penalty_v3(bayt: str) -> float:
    """Repetition penalty used in the v3 branched benchmark (sadr/ajuz word overlap)."""
    sadr, ajuz = bayt.split("  ", 1)
    sw = {strip_diacritics(w) for w in sadr.split() if len(strip_diacritics(w)) > 2}
    aw = [strip_diacritics(w) for w in ajuz.split() if len(strip_diacritics(w)) > 2]
    if not aw:
        return 0.0
    frac = sum(1 for w in aw if w in sw) / len(aw)
    return 2.0 * frac if frac > 0.35 else 0.5 * frac


def rep_penalty_poem(bayt: str, prev_words: Optional[set[str]] = None,
                     target_haraka: Optional[str] = None, rawi: Optional[str] = None) -> float:
    """Repetition penalty used in the multi-bayt poem generator (adds cross-bayt + iqwaa terms)."""
    sadr, ajuz = bayt.split("  ", 1)
    sw = {norm_word(w) for w in sadr.split() if len(norm_word(w)) >= 2}
    aw = [norm_word(w) for w in ajuz.split() if len(norm_word(w)) >= 2]
    if not aw:
        return 0.0
    frac = sum(1 for w in aw if w in sw) / len(aw)
    pen = 2.0 * frac if frac > 0.30 else 0.5 * frac
    if prev_words:
        bw = [norm_word(w) for w in bayt.split() if len(norm_word(w)) >= 2]
        pen += 0.7 * sum(1 for w in bw if w in prev_words) / max(1, len(bw))
    if target_haraka is not None and rawi is not None:
        _, haraka = rhyme_signature(ajuz, rawi)
        if haraka is not None and haraka != target_haraka:
            pen += 1.5
    return pen


class Lexicon:
    """Set of accepted vocalized/unvocalized word forms with O(1) lookup."""

    def __init__(self, words: Iterable[str]):
        self.words: set[str] = set(words)

    def __len__(self) -> int:
        return len(self.words)

    def __contains__(self, word: str) -> bool:
        return word in self.words

    @classmethod
    def load(cls, path: Optional[str | Path] = None) -> "Lexicon":
        """Load an external UTF-8 word list from ``path`` or ``ARABIC_LEXICON_PATH``.

        No lexicon is bundled.  A missing path/argument or an unreadable file
        raises ``FileNotFoundError``; an empty file raises ``ValueError``.
        """
        env = os.environ.get("ARABIC_LEXICON_PATH", "").strip()
        chosen = path if path else (env or None)
        if not chosen:
            raise FileNotFoundError(
                "No lexicon configured. No lexicon is bundled with this package; "
                "pass an explicit path or set ARABIC_LEXICON_PATH to a UTF-8 word list."
            )
        lexicon_path = Path(chosen).expanduser()
        if not lexicon_path.is_file():
            raise FileNotFoundError(
                f"Lexicon file not found: {lexicon_path}. "
                "Provide a readable external word list or set ARABIC_LEXICON_PATH."
            )
        words = lexicon_path.read_text(encoding="utf-8").split()
        if not words:
            raise ValueError(f"Lexicon at {lexicon_path} is empty.")
        return cls(words)

    def lex_ok_word(self, word: str) -> bool:
        """True if the word (or word minus a common prefix/suffix) is in the lexicon."""
        w = strip_diacritics(word).strip(PUNCTUATION)
        if len(w) < 3:
            return True
        if w in self.words:
            return True
        for prefix in PREFIXES:
            if w.startswith(prefix) and w[len(prefix):] in self.words:
                return True
        for suffix in SUFFIXES:
            if w.endswith(suffix) and w[:-len(suffix)] in self.words:
                return True
        return False

    def words_ok(self, text: str) -> bool:
        """True if the text has at least two words and all pass the lexicon filter."""
        words = text.split()
        return len(words) >= 2 and all(self.lex_ok_word(w) for w in words)
