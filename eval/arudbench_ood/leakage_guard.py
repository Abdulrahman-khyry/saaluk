"""
leakage_guard.py — Zero-Leakage Isolation Filter & Anti-Copy Auditor for ArudBench-OOD.

Used in TWO critical places:
  1. M1 Data Ingestion Gate: Blocks ANY training sample that matches a held-out poet,
     a held-out [meter x rawi] compositional pair, a held-out full rhyme (ظ/ض), or
     overlaps via exact/hemistich/5-gram with any sealed benchmark text.
  2. M3 Evaluation Anti-Copy Audit: Computes Exact-Verse-Copy%, Hemistich-Copy%,
     Max 4-gram Overlap, and Normalized Edit Distance against the reference corpus.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

BENCH_DIR = Path(__file__).resolve().parent

_DIAC_RE = re.compile(r"[\u064B-\u065F\u0670\u06E5\u06E6\u0640]")
_NON_AR_RE = re.compile(r"[^\u0621-\u063A\u0641-\u064A\s]")
_SPACE_RE = re.compile(r"\s+")


def normalize_for_dedup(text: str) -> str:
    """Aggressive Arabic normalization strictly for leak/copy detection (NOT for training!)."""
    s = _DIAC_RE.sub("", text or "")
    s = s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ٱ", "ا")
    s = s.replace("ى", "ي").replace("ة", "ه")
    s = _NON_AR_RE.sub(" ", s)
    return _SPACE_RE.sub(" ", s).strip()


def char_or_word_ngrams(norm_text: str, n: int) -> Set[Tuple[str, ...]]:
    words = norm_text.split()
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def normalized_edit_distance(a: str, b: str) -> float:
    """Normalized Levenshtein distance in [0.0, 1.0] (0=identical, 1=completely different)."""
    if a == b:
        return 0.0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 1.0
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ca == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb] / max(la, lb)


class LeakageGuard:
    """
    Deterministic OOD Isolation & Anti-Copy Guard backed by sealed ArudBench-OOD metadata
    and an inverted n-gram + hemistich index over reference training corpora.
    """

    def __init__(self, bench_dir: Path = BENCH_DIR) -> None:
        self.bench_dir = bench_dir
        poets_raw = json.loads((bench_dir / "heldout_poets.json").read_text(encoding="utf-8"))
        pairs_raw = json.loads((bench_dir / "heldout_pairs.json").read_text(encoding="utf-8"))

        self.heldout_poet_names: Set[str] = set()
        for p in poets_raw:
            self.heldout_poet_names.add(normalize_for_dedup(p["name"]))
            if p.get("aliases"):
                for al in p["aliases"].split("/"):
                    self.heldout_poet_names.add(normalize_for_dedup(al))

        self.heldout_pairs: Set[Tuple[str, str, str]] = {
            (p["meter"], p["rawi"], p["haraka"])
            for p in pairs_raw["heldout_compositional_pairs"]
        }
        self.heldout_pairs_no_haraka: Set[Tuple[str, str]] = {
            (p["meter"], p["rawi"]) for p in pairs_raw["heldout_compositional_pairs"]
        }
        self.heldout_full_rhymes: Set[str] = {
            r["rawi"] for r in pairs_raw["heldout_full_rhymes"]
        }

        # Inverted indexes for exact verse, hemistich, 4-gram, and 5-gram lookup
        self._verse_set: Set[str] = set()
        self._hemistich_set: Set[str] = set()
        self._ngram4_to_verses: Dict[Tuple[str, ...], Set[int]] = {}
        self._ngram5_set: Set[Tuple[str, ...]] = set()
        self._indexed_verses: List[str] = []

    def index_reference_verses(self, verses: Iterable[Tuple[str, str]]) -> int:
        """Index training/reference (sadr, ajuz) pairs for anti-copy & leak checks."""
        count = 0
        for sadr, ajuz in verses:
            ns = normalize_for_dedup(sadr)
            na = normalize_for_dedup(ajuz)
            nv = f"{ns} {na}".strip()
            if not nv:
                continue
            vid = len(self._indexed_verses)
            self._indexed_verses.append(nv)
            self._verse_set.add(nv)
            if ns:
                self._hemistich_set.add(ns)
            if na:
                self._hemistich_set.add(na)
            for ng in char_or_word_ngrams(nv, 4):
                self._ngram4_to_verses.setdefault(ng, set()).add(vid)
            for ng5 in char_or_word_ngrams(nv, 5):
                self._ngram5_set.add(ng5)
            count += 1
        return count

    def is_training_sample_blocked(
        self,
        poet: Optional[str] = None,
        meter: Optional[str] = None,
        rawi: Optional[str] = None,
        haraka: Optional[str] = None,
        sadr: str = "",
        ajuz: str = "",
    ) -> Tuple[bool, List[str]]:
        """
        M1 Ingestion Filter: Returns (blocked, reasons) for a candidate training verse.
        Enforces 0.0% leakage of held-out poets, pairs, full rhymes, and 5-gram overlaps.
        """
        reasons: List[str] = []
        if poet:
            np = normalize_for_dedup(poet)
            if np in self.heldout_poet_names:
                reasons.append(f"heldout_poet:{poet}")

        if rawi and rawi in self.heldout_full_rhymes:
            reasons.append(f"heldout_full_rhyme:{rawi}")

        if meter and rawi:
            if haraka and (meter, rawi, haraka) in self.heldout_pairs:
                reasons.append(f"heldout_pair:{meter}+{rawi}+{haraka}")
            elif haraka is None and (meter, rawi) in self.heldout_pairs_no_haraka:
                reasons.append(f"heldout_pair:{meter}+{rawi}")

        if sadr or ajuz:
            ns = normalize_for_dedup(sadr)
            na = normalize_for_dedup(ajuz)
            nv = f"{ns} {na}".strip()
            if nv in self._verse_set:
                reasons.append("exact_verse_overlap")
            elif (ns and ns in self._hemistich_set) or (na and na in self._hemistich_set):
                reasons.append("hemistich_overlap")
            else:
                ng5s = char_or_word_ngrams(nv, 5)
                if ng5s and (ng5s & self._ngram5_set):
                    reasons.append("5gram_overlap")

        return bool(reasons), reasons

    def audit_generated_bayt(self, sadr: str, ajuz: str) -> Dict:
        """
        M3 Anti-Memorization Audit on a generated bayt against the indexed training corpus.
        Checks: exact_verse_copy, hemistich_copy, max_4gram_overlap, min_edit_distance, is_novel.
        """
        ns = normalize_for_dedup(sadr)
        na = normalize_for_dedup(ajuz)
        nv = f"{ns} {na}".strip()

        exact_copy = nv in self._verse_set
        hemistich_copy = (bool(ns) and ns in self._hemistich_set) or (bool(na) and na in self._hemistich_set)

        ng4 = char_or_word_ngrams(nv, 4)
        cand_vids: Set[int] = set()
        for g in ng4:
            if g in self._ngram4_to_verses:
                cand_vids |= self._ngram4_to_verses[g]

        max_4gram_overlap = 0.0
        min_edit_dist = 1.0
        if exact_copy:
            max_4gram_overlap = 1.0
            min_edit_dist = 0.0
        elif cand_vids:
            for vid in cand_vids:
                ref = self._indexed_verses[vid]
                ref_ng4 = char_or_word_ngrams(ref, 4)
                if ng4:
                    ov = len(ng4 & ref_ng4) / len(ng4)
                    if ov > max_4gram_overlap:
                        max_4gram_overlap = ov
                ed = normalized_edit_distance(nv, ref)
                if ed < min_edit_dist:
                    min_edit_dist = ed
        elif hemistich_copy:
            max_4gram_overlap = max(max_4gram_overlap, 0.5)
            min_edit_dist = min(min_edit_dist, 0.45)

        is_novel = (
            not exact_copy
            and not hemistich_copy
            and max_4gram_overlap < 0.35
            and min_edit_dist > 0.35
        )
        return {
            "exact_verse_copy": exact_copy,
            "hemistich_copy": hemistich_copy,
            "max_4gram_overlap": round(max_4gram_overlap, 4),
            "min_edit_distance": round(min_edit_dist, 4),
            "is_novel": is_novel,
        }
