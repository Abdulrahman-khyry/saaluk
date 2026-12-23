#!/usr/bin/env python3
"""
Prepare the 1B-token Arabic mix (2 x 500M) with tokenizer-shair-hybrid-36k.

Exact phase quotas (tokens, EOS included):
  FineWeb2 Arabic                 140M x2
  Abu El-Khair news                60M x2
  Arabic Wikipedia                 50M x2
  Heritage literary/historical    100M x2
  Vocalized literary prose         75M x2
  Commentary/lexicon/grammar       40M x2
  Prosody-verified poetry          35M x2
Total                              500M per phase, 1B overall.

Raw text is reused from Drive datasets_v2 when present. Missing raw sources are
stream-downloaded from Hugging Face into datasets_v2_rebuilt. Verified poetry,
the hybrid tokenizer and its normalizer are read from the inputs directory.
Outputs are uint16 token-id .bin files plus JSON manifests/audit reports.
"""
from __future__ import annotations

import argparse
import array
import gzip
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

EOS_ID = 2
VOCAB_SIZE = 36_864
PHASE_QUOTAS = {
    "fineweb2": 140_000_000,
    "abuelkhair": 60_000_000,
    "wikipedia": 50_000_000,
    "heritage": 100_000_000,
    "vocalized_literary": 75_000_000,
    "commentary": 40_000_000,
    "poetry": 35_000_000,
}
assert sum(PHASE_QUOTAS.values()) == 500_000_000

SOURCE_DIRS = {
    "fineweb2": "fineweb2_ar",
    "abuelkhair": "abuelkhair_news",
    "wikipedia": "wikipedia_ar",
    "shamela": "shamela_clean",
    "tashkeel": "tashkeel_ar",
}
# Conservative words already present in datasets_v2 / expected hybrid fertility.
MODERN_ESTIMATES = {
    "fineweb2": {"words": 700_000_000, "tok_per_word": 1.39},
    "abuelkhair": {"words": 400_000_000, "tok_per_word": 1.414},
    "wikipedia": {"words": 150_000_000, "tok_per_word": 1.55},
}

# Shamela full dataset: one parquet per category (verified 2026-12-22).
SHAMELA_CATEGORY_FILES = {
    24: "السيرة النبوية", 25: "التاريخ", 26: "التراجم والطبقات", 27: "الأنساب",
    28: "البلدان والرحلات", 29: "كتب اللغة", 30: "الغريب والمعاجم",
    31: "النحو والصرف", 32: "الأدب", 33: "العروض والقوافي", 35: "البلاغة",
    39: "كتب عامة",
}
SHAMELA_HERITAGE_CATS = {24, 25, 26, 27, 28, 32, 39}
SHAMELA_COMMENTARY_CATS = {29, 30, 31, 33, 35}

DIAC_RE = re.compile(r"[\u064b-\u065f\u0670\u06e5\u06e6]")
TATWEEL_RE = re.compile(r"\u0640+")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\ufeff]")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MULTI_SPACE_RE = re.compile(r"[ \t\u00a0]+")
MULTI_NL_RE = re.compile(r"\n{3,}")
SHAMELA_PAGE_RE = re.compile(r"⦗[^⦘]{1,20}⦘|\[\s*ص\s*:\s*\d+\s*\]")
WIKI_TAIL_RE = re.compile(
    r"\n(?:أعلام|توأمة|مراجع|انظر أيضاً|انظر ايضا|روابط خارجية|المصادر|قراءات إضافية).*",
    re.S,
)
ISNAD_RE = re.compile(
    r"حدثنا|أخبرنا|اخبرنا|أنبأنا|انبانا|حدثني|أخبرني|اخبرني|رواه|إسناده|اسناده|"
    r"عن النبي|صلى الله عليه وسلم|رضي الله عنه"
)
HADITH_RE = re.compile(
    r"حدثنا|اخبرنا|انبانا|حدثني|رواه|اسناده|عن النبي|صلى الله عليه وسلم|رضي الله عنه|باب في"
)
FIQH_RE = re.compile(
    r"الفقهاء|الشافعيه|الحنفيه|المالكيه|الحنابله|المساله|لا يجوز|يجوز|فرض|واجب|حرام|حلال|المذهب"
)
LITERARY_RE = re.compile(
    r"الشعر|الشاعر|القصيده|الديوان|الادب|البلاغه|البيان|البديع|الفصاحه|المقامه|"
    r"الخطبه|الرسائل|النثر|الحكايه|القصة|الامثال|الاديب|الادباء|النقد"
)
LEXICON_RE = re.compile(
    r"النحو|النحاه|الصرف|التصريف|الاعراب|المعجم|القاموس|لسان العرب|تاج العروس|"
    r"مقاييس اللغه|النقد الادبي|دلائل الاعجاز|اسرار البلاغه|سيبويه"
)

COMMENTARY_CATEGORY_KEYS = (
    "معاجم", "الغريب", "كتب اللغة", "اللغة", "النحو", "الصرف", "البلاغة",
    "النقد", "العروض", "القوافي", "شروح الأدب", "شرح الدواوين",
)
HERITAGE_CATEGORY_KEYS = (
    "الأدب", "التاريخ", "السيرة", "السير", "التراجم", "الأنساب", "الجغرافيا",
    "الرحلات", "كتب عامة", "الموسوعات", "الحضارة", "الأخبار", "السيرة النبوية",
    "البلدان", "التراجم والطبقات",
)
EXCLUDE_CATEGORY_KEYS = (
    "الحديث", "السنة", "الفقه", "أصول الفقه", "العقيدة", "التفسير", "علوم القرآن",
    "القراءات", "التخريج", "الفرق", "الردود", "الفتاوى", "الأذكار", "الرقائق",
    "الدواوين الشعرية", "الشعر ودواوينه",
)


def log(*args):
    print(time.strftime("[%H:%M:%S]"), *args, flush=True)


def strip_diacritics(text: str) -> str:
    return DIAC_RE.sub("", text or "")


def normalize_for_classify(text: str) -> str:
    s = strip_diacritics(text or "")
    s = s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ٱ", "ا")
    s = s.replace("ى", "ي").replace("ة", "ه")
    return s


def normalize_for_hash(text: str) -> str:
    s = normalize_for_classify(text)
    s = re.sub(r"[^\u0621-\u064a0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def hash64(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8", "ignore"), digest_size=8).digest(), "little")


def hash_uniform(key: str) -> float:
    return hash64(key) / float(1 << 64)


def classify_shamela_category(category: str) -> str:
    cat = (category or "").strip()
    # Commentary first: e.g. "الغريب والمعاجم ولغة الفقه" is lexicon, not fiqh.
    if any(k in cat for k in COMMENTARY_CATEGORY_KEYS):
        return "commentary"
    if any(k in cat for k in EXCLUDE_CATEGORY_KEYS):
        return "exclude"
    if any(k in cat for k in HERITAGE_CATEGORY_KEYS):
        return "heritage"
    return "unknown"


def classify_tashkeel_doc(text: str, origin: str = "") -> str:
    origin = (origin or "").strip().lower()
    if origin in {"quran", "hadith"}:
        return "exclude_quran_hadith_source"
    if origin == "ashaar" or (text or "").count("#") >= 3:
        return "exclude_poetry_like"
    plain = normalize_for_classify(text or "")
    had = len(HADITH_RE.findall(plain))
    fiqh = len(FIQH_RE.findall(plain))
    lit = len(LITERARY_RE.findall(plain))
    lex = len(LEXICON_RE.findall(plain))
    if lit > 0 and had == 0 and fiqh <= 1:
        return "A_literary_clean"
    if had == 0 and fiqh <= 1:
        return "B_general_vocalized_clean"
    if lit > 0 and had <= 1 and fiqh <= 2:
        return "C_literary_borderline"
    if lex > 0 and had <= 1:
        return "D_lexicon_borderline"
    return "exclude_hadith_fiqh_like"


def clean_text(bucket: str, text: str, normalizer=None) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text)
    s = CONTROL_RE.sub("", s)
    s = URL_RE.sub(" ", s)
    s = SHAMELA_PAGE_RE.sub(" ", s)
    if bucket == "wikipedia":
        s = s.replace("[عدل]", "")
        s = WIKI_TAIL_RE.sub("", s)
    if bucket in {"heritage", "commentary", "vocalized_literary"}:
        kept = []
        for para in re.split(r"\n\s*\n", s):
            para = para.strip()
            if not para:
                continue
            if bucket == "vocalized_literary":
                lines = [ln.strip() for ln in para.splitlines() if ln.strip() and "#" not in ln]
                para = "\n".join(lines)
                if not para:
                    continue
            plain = normalize_for_classify(para)
            # Drop isnad-heavy paragraphs, keep the literary/historical prose around them.
            if len(ISNAD_RE.findall(plain)) >= 3:
                continue
            kept.append(para)
        s = "\n\n".join(kept)
    s = TATWEEL_RE.sub("", s)
    s = MULTI_SPACE_RE.sub(" ", s)
    s = "\n".join(line.strip() for line in s.splitlines())
    s = MULTI_NL_RE.sub("\n\n", s).strip()
    if normalizer is not None:
        s = normalizer(s, explicit_sukun=True)
    return s


def arabic_ratio(text: str) -> float:
    plain = strip_diacritics(text or "")
    non_ws = [c for c in plain if not c.isspace()]
    if not non_ws:
        return 0.0
    ar = sum(1 for c in non_ws if "\u0621" <= c <= "\u064a")
    return ar / len(non_ws)


def iter_jsonl_gz(paths: Sequence[Path]) -> Iterator[Tuple[Path, dict]]:
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield path, json.loads(line)


def shuffled_paths(paths: Sequence[Path], seed: int) -> List[Path]:
    out = list(paths)
    random.Random(seed).shuffle(out)
    return out


class BucketWriter:
    """Writes one bucket as phase1/phase2 uint16 bins + uint32 doc lengths."""

    def __init__(self, bucket: str, quota_per_phase: int, out_dir: Path, seed: int = 42):
        self.bucket = bucket
        self.quota = int(quota_per_phase)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.rng = random.Random(seed)
        self.counts = [0, 0]
        self.docs = [0, 0]
        self.stats = Counter()
        self.hashes = array.array("Q")
        self._files = []
        self._len_files = []
        for phase in (1, 2):
            self._files.append(open(self.out_dir / f"{bucket}_phase{phase}.bin", "wb"))
            self._len_files.append(open(self.out_dir / f"{bucket}_phase{phase}.lens", "wb"))

    @property
    def done(self) -> bool:
        return self.counts[0] >= self.quota and self.counts[1] >= self.quota

    @property
    def remaining(self) -> int:
        return sum(max(0, self.quota - c) for c in self.counts)

    def _choose_phase(self) -> Optional[int]:
        rem = [max(0, self.quota - c) for c in self.counts]
        if rem[0] == 0 and rem[1] == 0:
            return None
        if rem[0] == 0:
            return 1
        if rem[1] == 0:
            return 0
        return 0 if self.rng.random() < rem[0] / (rem[0] + rem[1]) else 1

    def add_ids(self, ids: Sequence[int], stat_key: str = "") -> int:
        if self.done or not ids:
            return 0
        phase = self._choose_phase()
        if phase is None:
            return 0
        room = self.quota - self.counts[phase]
        doc = list(ids[:room])
        if not doc:
            return 0
        if doc[-1] != EOS_ID:
            if len(doc) < room:
                doc.append(EOS_ID)
            else:
                doc[-1] = EOS_ID
        arr = array.array("H", doc)
        if sys.byteorder == "big":
            arr.byteswap()
        arr.tofile(self._files[phase])
        lens = array.array("I", [len(doc)])
        if sys.byteorder == "big":
            lens.byteswap()
        lens.tofile(self._len_files[phase])
        self.counts[phase] += len(doc)
        self.docs[phase] += 1
        if stat_key:
            self.stats[stat_key] += len(doc)
        return len(doc)

    def close(self) -> dict:
        for f in self._files + self._len_files:
            f.close()
        hash_path = self.out_dir / f"{self.bucket}.hashes"
        with open(hash_path, "wb") as f:
            h = array.array("Q", self.hashes)
            if sys.byteorder == "big":
                h.byteswap()
            h.tofile(f)
        return {
            "bucket": self.bucket,
            "quota_per_phase": self.quota,
            "tokens_phase1": self.counts[0],
            "tokens_phase2": self.counts[1],
            "docs_phase1": self.docs[0],
            "docs_phase2": self.docs[1],
            "stats_tokens": dict(self.stats),
            "complete": self.done,
        }


class Deduper:
    def __init__(self):
        self.doc_hashes = set()
        self.para_hashes = set()

    def load_hash_file(self, path: Path):
        if not path.exists():
            return
        arr = array.array("Q")
        arr.frombytes(path.read_bytes())
        if sys.byteorder == "big":
            arr.byteswap()
        self.doc_hashes.update(arr.tolist())

    def accept(self, text: str, classical: bool = False) -> Optional[List[int]]:
        norm = normalize_for_hash(text[:6000])
        if len(norm) < 80:
            return None
        dh = hash64(norm + f"|{len(text)//1000}")
        if dh in self.doc_hashes:
            return None
        para_hashes = []
        if classical:
            paras = [p for p in re.split(r"\n\s*\n", text) if len(p.split()) >= 40]
            para_hashes = [hash64(normalize_for_hash(p[:3000])) for p in paras]
            if para_hashes:
                seen = sum(1 for h in para_hashes if h in self.para_hashes)
                if seen / len(para_hashes) > 0.5:
                    return None
        self.doc_hashes.add(dh)
        self.para_hashes.update(para_hashes)
        return [dh] + para_hashes


class TokenizerWrap:
    def __init__(self, tokenizer_path: Path, normalizer=None):
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(tokenizer_path))
        self.normalizer = normalizer
        vocab = len(self.tok.get_vocab())
        if vocab != VOCAB_SIZE:
            raise ValueError(f"tokenizer vocab {vocab} != {VOCAB_SIZE}")

    def encode_batch(self, texts: Sequence[str]) -> List[List[int]]:
        return [enc.ids for enc in self.tok.encode_batch(list(texts))]


def load_normalizer(inputs_dir: Path):
    path = inputs_dir / "normalizer.py"
    if not path.exists():
        return None
    sys.path.insert(0, str(inputs_dir))
    from normalizer import normalize_poetry_canonical

    return normalize_poetry_canonical


def source_paths(drive_base: Path, source: str) -> List[Path]:
    folder = SOURCE_DIRS[source]
    candidates = [drive_base / "datasets_v2" / folder, drive_base / "datasets_v2_rebuilt" / folder]
    for cand in candidates:
        paths = sorted(cand.glob("shard_*.jsonl.gz"))
        if paths:
            return paths
    return []


def download_missing_sources(drive_base: Path, needed: Sequence[str]):
    """Stream-download only missing raw sources from Hugging Face."""
    missing = [s for s in needed if not source_paths(drive_base, s)]
    if not missing:
        log("raw sources already on Drive; reusing them, no re-download")
        return
    from datasets import load_dataset

    token = os.environ.get("HF_TOKEN") or None
    out_base = drive_base / "datasets_v2_rebuilt"
    targets_words = {
        "fineweb2": 260_000_000,
        "abuelkhair": 110_000_000,
        "wikipedia": 85_000_000,
        "shamela": 320_000_000,
        "tashkeel": 95_000_000,
    }

    def writer(source: str):
        folder = out_base / SOURCE_DIRS[source]
        folder.mkdir(parents=True, exist_ok=True)
        state = {"idx": 0, "words": 0, "shard_words": 0, "f": None}

        def open_next():
            if state["f"]:
                state["f"].close()
            path = folder / f"shard_{state['idx']:04d}.jsonl.gz"
            state["f"] = gzip.open(path, "wt", encoding="utf-8", compresslevel=5)
            state["idx"] += 1
            state["shard_words"] = 0

        open_next()

        def add(text: str, meta: dict):
            text = clean_text(source, text)
            words = len(text.split())
            if words < 25 or arabic_ratio(text) < 0.65:
                return
            if state["shard_words"] >= 25_000_000:
                open_next()
            state["f"].write(json.dumps({"source": SOURCE_DIRS[source], "text": text, "words": words, "meta": meta}, ensure_ascii=False) + "\n")
            state["words"] += words
            state["shard_words"] += words

        def close():
            if state["f"]:
                state["f"].close()
            return state["words"]

        return add, close, state

    for source in missing:
        log("downloading missing source", source)
        add, close, state = writer(source)
        target = targets_words[source]
        if source == "fineweb2":
            ds = load_dataset("HuggingFaceFW/fineweb-2", name="arb_Arab", split="train", streaming=True, token=token)
            for row in ds:
                if (row.get("language_score") or 0) >= 0.90:
                    add(row.get("text") or "", {"dump": row.get("dump", "")})
                if state["words"] >= target:
                    break
        elif source == "abuelkhair":
            ds = load_dataset("MohamedRashad/arabic-billion-words", split="train", streaming=True, token=token)
            for row in ds:
                add(((row.get("head_line") or "") + "\n" + (row.get("text") or "")).strip(), {"date": row.get("date", "")})
                if state["words"] >= target:
                    break
        elif source == "wikipedia":
            ds = load_dataset("wikimedia/wikipedia", name="20231101.ar", split="train", streaming=True, token=token)
            for row in ds:
                add(((row.get("title") or "") + "\n" + (row.get("text") or "")).strip(), {"title": row.get("title", "")})
                if state["words"] >= target:
                    break
        elif source == "shamela":
            ds = load_dataset("MoMonir/shamela_books_text_full", name="default", split="train", streaming=True, token=token)
            buf, buf_w, cur = [], 0, None

            def flush():
                nonlocal buf, buf_w
                if cur and buf_w >= 25:
                    add("\n\n".join(buf), cur)
                buf, buf_w = [], 0

            for row in ds:
                meta = {"category": row.get("category", ""), "book_title": row.get("book_title", ""), "book_id": str(row.get("book_id", ""))}
                if cur and meta["book_id"] != cur["book_id"]:
                    flush()
                cur = meta
                txt = row.get("text") or ""
                buf.append(txt)
                buf_w += len(txt.split())
                if buf_w >= 800:
                    flush()
                if state["words"] >= target:
                    break
            flush()
        elif source == "tashkeel":
            ds = load_dataset("Abdou/arabic-tashkeel-dataset", split="train", streaming=True, token=token)
            buf, buf_w, origin = [], 0, ""
            for row in ds:
                txt = row.get("vocalized") or ""
                buf.append(txt)
                buf_w += len(txt.split())
                origin = row.get("source", "")
                if buf_w >= 400:
                    add("\n".join(buf), {"orig_source": origin})
                    buf, buf_w = [], 0
                if state["words"] >= target:
                    break
            if buf:
                add("\n".join(buf), {"orig_source": origin})
        log("downloaded", source, close(), "words")


def audit_sources(drive_base: Path, inputs_dir: Path, output_dir: Path) -> dict:
    audit = {"sources": {}, "shamela_categories": {}, "tashkeel_tiers_words": {}, "inputs": {}}
    for source in SOURCE_DIRS:
        paths = source_paths(drive_base, source)
        audit["sources"][source] = {
            "shards": len(paths),
            "bytes": sum(p.stat().st_size for p in paths),
            "paths": [str(p) for p in paths],
        }
        log("audit source", source, audit["sources"][source]["shards"], "shards")
    # Shamela category words/docs/books.
    cat_words, cat_docs, books = Counter(), Counter(), defaultdict(set)
    for _, doc in iter_jsonl_gz(source_paths(drive_base, "shamela")):
        meta = doc.get("meta") or {}
        cat = meta.get("category") or "غير مصنف"
        w = int(doc.get("words") or len((doc.get("text") or "").split()))
        cat_words[cat] += w
        cat_docs[cat] += 1
        books[cat].add(str(meta.get("book_id") or meta.get("book_title") or ""))
    audit["shamela_categories"] = {
        cat: {"words": cat_words[cat], "docs": cat_docs[cat], "books": len(books[cat]),
              "bucket": classify_shamela_category(cat)}
        for cat in cat_words
    }
    # Tashkeel tier words/docs.
    tier_words, tier_docs = Counter(), Counter()
    for _, doc in iter_jsonl_gz(source_paths(drive_base, "tashkeel")):
        meta = doc.get("meta") or {}
        tier = classify_tashkeel_doc(doc.get("text") or "", meta.get("orig_source") or "")
        w = int(doc.get("words") or len((doc.get("text") or "").split()))
        tier_words[tier] += w
        tier_docs[tier] += 1
    audit["tashkeel_tiers_words"] = dict(tier_words)
    audit["tashkeel_tiers_docs"] = dict(tier_docs)
    for name in [
        "tokenizer-shair-hybrid-36k.json", "normalizer.py", "contiguous_segments.jsonl.gz",
        "verified_bayts_flat.jsonl.gz", "verified_bayts_unlabeled_flat.jsonl.gz",
        "ashaar_shuruh_prose.jsonl.gz", "heldout_poets.json", "heldout_pairs.json",
    ]:
        p = inputs_dir / name
        audit["inputs"][name] = {"exists": p.exists(), "bytes": p.stat().st_size if p.exists() else 0}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    log("audit written", output_dir / "audit.json")
    return audit


def bucket_manifest_path(bucket_dir: Path, bucket: str) -> Path:
    return bucket_dir / f"{bucket}.manifest.json"


def bucket_complete(bucket_dir: Path, bucket: str, quota: int) -> bool:
    mp = bucket_manifest_path(bucket_dir, bucket)
    if not mp.exists():
        return False
    try:
        m = json.loads(mp.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not m.get("complete") or m.get("quota_per_phase") != quota:
        return False
    for phase in (1, 2):
        p = bucket_dir / f"{bucket}_phase{phase}.bin"
        if not p.exists() or p.stat().st_size != quota * 2:
            return False
    return True


def save_bucket_manifest(bucket_dir: Path, manifest: dict):
    bucket_manifest_path(bucket_dir, manifest["bucket"]).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def encode_and_add(writer: BucketWriter, tok: TokenizerWrap, batch: List[Tuple[str, str, List[int]]]):
    if not batch:
        return
    texts = [x[0] for x in batch]
    for (_, stat_key, hashes), ids in zip(batch, tok.encode_batch(texts)):
        writer.add_ids(ids, stat_key)
        writer.hashes.extend(hashes)


def build_modern_bucket(bucket: str, drive_base: Path, bucket_dir: Path, quota: int,
                        tok: TokenizerWrap, deduper: Deduper, seed: int) -> dict:
    if bucket_complete(bucket_dir, bucket, quota):
        log("skip complete bucket", bucket)
        deduper.load_hash_file(bucket_dir / f"{bucket}.hashes")
        return json.loads(bucket_manifest_path(bucket_dir, bucket).read_text(encoding="utf-8"))
    writer = BucketWriter(bucket, quota, bucket_dir, seed=seed)
    paths = shuffled_paths(source_paths(drive_base, bucket), seed)
    est = MODERN_ESTIMATES[bucket]
    target_tokens = quota * 2
    rate = min(0.98, (target_tokens / max(1, est["words"] * est["tok_per_word"])) * 1.04)
    log("build", bucket, "quota/phase", quota, "sample rate", round(rate, 4))
    batch = []
    for pass_no in (1, 2):
        for path, doc in iter_jsonl_gz(paths):
            if writer.done:
                break
            text_raw = doc.get("text") or ""
            key = f"{bucket}|{path.name}|{hash64(text_raw[:2000])}"
            u = hash_uniform(key)
            if pass_no == 1 and u >= rate:
                continue
            if pass_no == 2 and u < rate:
                continue
            text = clean_text(bucket, text_raw, tok.normalizer)
            if len(text.split()) < 25 or arabic_ratio(text) < 0.65:
                continue
            hashes = deduper.accept(text, classical=False)
            if hashes is None:
                continue
            batch.append((text, bucket, hashes))
            if len(batch) >= 256:
                encode_and_add(writer, tok, batch)
                batch = []
                if writer.docs[0] % 5000 < 256:
                    log(bucket, writer.counts, "/", quota)
        if writer.done:
            break
        log(bucket, "second pass to fill quota", writer.counts)
    encode_and_add(writer, tok, batch)
    manifest = writer.close()
    save_bucket_manifest(bucket_dir, manifest)
    if not manifest["complete"]:
        raise RuntimeError(f"{bucket} shortfall: {manifest}")
    log("done", bucket, manifest["counts"] if "counts" in manifest else [manifest["tokens_phase1"], manifest["tokens_phase2"]])
    return manifest


def download_shamela_parquet(work_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    folder = work_dir / "shamela_parquet"
    folder.mkdir(parents=True, exist_ok=True)
    for idx, cat in SHAMELA_CATEGORY_FILES.items():
        fname = f"train-category-{idx:03d}.parquet"
        dst = folder / fname
        if dst.exists() and dst.stat().st_size > 100_000:
            continue
        log("download shamela category", idx, cat)
        got = hf_hub_download(
            "MoMonir/shamela_books_text_full", f"data/{fname}",
            repo_type="dataset", local_dir=str(work_dir / "shamela_hf_cache"),
        )
        shutil.copyfile(got, dst)
    return folder


def iter_shamela_parquet_docs(folder: Path, category_ids, seed: int):
    """Yield ~800-word docs grouped from consecutive pages of the same book."""
    import pyarrow.parquet as pq

    files = [folder / f"train-category-{i:03d}.parquet" for i in sorted(category_ids)]
    files = shuffled_paths(files, seed)
    for path in files:
        pf = pq.ParquetFile(path)
        buf, buf_words, cur = [], 0, None
        for batch in pf.iter_batches(batch_size=512, columns=["category", "book_title", "book_id", "text"]):
            cols = batch.to_pylist()
            for row in cols:
                key = (row.get("category"), str(row.get("book_id")), row.get("book_title"))
                if cur is not None and key != cur and buf:
                    yield {"text": "\n\n".join(buf), "meta": {"category": cur[0], "book_id": cur[1], "book_title": cur[2]}}
                    buf, buf_words = [], 0
                cur = key
                txt = row.get("text") or ""
                if txt.strip():
                    buf.append(txt)
                    buf_words += len(txt.split())
                if buf_words >= 800:
                    yield {"text": "\n\n".join(buf), "meta": {"category": cur[0], "book_id": cur[1], "book_title": cur[2]}}
                    buf, buf_words = [], 0
        if buf and cur:
            yield {"text": "\n\n".join(buf), "meta": {"category": cur[0], "book_id": cur[1], "book_title": cur[2]}}


def build_shamela_buckets(drive_base: Path, bucket_dir: Path, quotas: Dict[str, int],
                          tok: TokenizerWrap, deduper: Deduper, audit: dict,
                          inputs_dir: Path, seed: int, work_dir: Optional[Path] = None) -> Dict[str, dict]:
    buckets = ["heritage", "commentary"]
    if all(bucket_complete(bucket_dir, b, quotas[b]) for b in buckets):
        log("skip complete shamela buckets")
        out = {}
        for b in buckets:
            deduper.load_hash_file(bucket_dir / f"{b}.hashes")
            out[b] = json.loads(bucket_manifest_path(bucket_dir, b).read_text(encoding="utf-8"))
        return out
    writers = {b: BucketWriter(b, quotas[b], bucket_dir, seed=seed + i) for i, b in enumerate(buckets)}
    # Shuruh first into commentary, with held-out poets blocked properly.
    heldout = set()
    hp = inputs_dir / "heldout_poets.json"
    if hp.exists():
        for p in json.loads(hp.read_text(encoding="utf-8")):
            heldout.add(normalize_for_hash(p.get("name", "")))
            for alias in (p.get("aliases") or "").split("/"):
                if alias.strip():
                    heldout.add(normalize_for_hash(alias))
    shuruh_path = inputs_dir / "ashaar_shuruh_prose.jsonl.gz"
    if shuruh_path.exists():
        batch = []
        for _, doc in iter_jsonl_gz([shuruh_path]):
            if normalize_for_hash(doc.get("poet", "")) in heldout:
                continue
            text = clean_text("commentary", doc.get("text") or "", tok.normalizer)
            if len(text.split()) < 25:
                continue
            hashes = deduper.accept(text, classical=True)
            if hashes is None:
                continue
            batch.append((text, "ashaar_shuruh", hashes))
            if len(batch) >= 128:
                encode_and_add(writers["commentary"], tok, batch)
                batch = []
        encode_and_add(writers["commentary"], tok, batch)
        log("shuruh into commentary", writers["commentary"].counts)
    # Category allocations: sqrt(words) diversification with caps.
    # datasets_v2 shamela has only religious categories, so heritage/commentary
    # come from the full Shamela parquet categories downloaded to Colab.
    page_estimates = {24: 121105, 25: 298295, 26: 677968, 27: 57574, 28: 58644,
                      29: 21178, 30: 203816, 31: 126726, 32: 285625, 33: 903,
                      35: 21725, 39: 72367}
    cat_info = {}
    for idx, cat in SHAMELA_CATEGORY_FILES.items():
        bucket = "heritage" if idx in SHAMELA_HERITAGE_CATS else "commentary"
        cat_info[cat] = {"words": page_estimates[idx] * 300, "bucket": bucket}
    allocations = {}
    rates = {}
    for bucket in buckets:
        cats = {c: v for c, v in cat_info.items() if v.get("bucket") == bucket}
        total_sqrt = sum(math.sqrt(max(1, v["words"])) for v in cats.values()) or 1
        allocations[bucket] = {}
        rates[bucket] = {}
        cap_frac = 0.35 if bucket == "heritage" else 0.45
        for cat, info in cats.items():
            alloc = min(quotas[bucket] * 2 * cap_frac,
                        quotas[bucket] * 2 * math.sqrt(max(1, info["words"])) / total_sqrt)
            allocations[bucket][cat] = alloc
            est_tokens = max(1, info["words"] * 1.8)
            rates[bucket][cat] = min(0.98, alloc / est_tokens * 1.08)
        log(bucket, "categories", {c: round(rates[bucket][c], 3) for c in cats})
    book_tokens = Counter()
    batches = {b: [] for b in buckets}
    parquet_folder = download_shamela_parquet(work_dir)
    all_cats = SHAMELA_HERITAGE_CATS | SHAMELA_COMMENTARY_CATS
    for pass_no in (1, 2, 3):
        for doc in iter_shamela_parquet_docs(parquet_folder, all_cats, seed + pass_no):
            if all(w.done for w in writers.values()):
                break
            meta = doc.get("meta") or {}
            cat = meta.get("category") or "غير مصنف"
            bucket = classify_shamela_category(cat)
            if bucket not in writers or writers[bucket].done:
                continue
            if pass_no == 1:
                key = f"shamela|{cat}|{meta.get('book_id')}|{hash64((doc.get('text') or '')[:2000])}"
                if hash_uniform(key) >= rates[bucket].get(cat, 0):
                    continue
                if writers[bucket].stats.get(cat, 0) >= allocations[bucket].get(cat, 0):
                    continue
            book_key = f"{bucket}|{meta.get('book_id') or meta.get('book_title')}"
            book_cap = 2_000_000 if bucket == "heritage" else 3_000_000
            if pass_no < 3 and book_tokens[book_key] >= book_cap:
                continue
            text = clean_text(bucket, doc.get("text") or "", tok.normalizer)
            if len(text.split()) < 25 or arabic_ratio(text) < 0.65:
                continue
            hashes = deduper.accept(text, classical=True)
            if hashes is None:
                continue
            batches[bucket].append((text, cat, hashes))
            book_tokens[book_key] += int(len(text.split()) * 1.8)
            if len(batches[bucket]) >= 128:
                encode_and_add(writers[bucket], tok, batches[bucket])
                batches[bucket] = []
                log(bucket, writers[bucket].counts, "/", quotas[bucket])
        for bucket in buckets:
            encode_and_add(writers[bucket], tok, batches[bucket])
            batches[bucket] = []
        if all(w.done for w in writers.values()):
            break
        log("shamela pass", pass_no, {b: writers[b].counts for b in buckets})
    out = {}
    for bucket in buckets:
        manifest = writers[bucket].close()
        save_bucket_manifest(bucket_dir, manifest)
        out[bucket] = manifest
        if not manifest["complete"]:
            raise RuntimeError(f"{bucket} shortfall: {manifest}")
    return out


def build_vocalized_bucket(drive_base: Path, bucket_dir: Path, quota: int,
                           tok: TokenizerWrap, deduper: Deduper, audit: dict, seed: int,
                           hindawi_dir: Optional[Path] = None) -> dict:
    bucket = "vocalized_literary"
    if bucket_complete(bucket_dir, bucket, quota):
        log("skip complete bucket", bucket)
        deduper.load_hash_file(bucket_dir / f"{bucket}.hashes")
        return json.loads(bucket_manifest_path(bucket_dir, bucket).read_text(encoding="utf-8"))
    writer = BucketWriter(bucket, quota, bucket_dir, seed=seed)
    tier_words = audit.get("tashkeel_tiers_words") or {}
    # Hybrid fertility on vocalized prose measured ~3.07 tok/word.
    est = {t: w * 3.07 for t, w in tier_words.items()}
    target = quota * 2
    tiers = ["A_literary_clean", "B_general_vocalized_clean"]
    if sum(est.get(t, 0) for t in tiers) < target * 1.03:
        tiers.append("C_literary_borderline")
    if sum(est.get(t, 0) for t in tiers) < target * 1.01:
        tiers.append("D_lexicon_borderline")
    eligible_est = sum(est.get(t, 0) for t in tiers) or 1
    rate = min(0.98, target / eligible_est * 1.05)
    log("build vocalized tiers", tiers, "rate", round(rate, 4), "est", {t: int(est.get(t, 0)) for t in tiers})
    paths = shuffled_paths(source_paths(drive_base, "tashkeel"), seed)
    # Clean tashkeel tiers only yield ~65M tokens; reserve the rest of the
    # 150M quota for diacritized Hindawi literary prose (see manifest notes).
    hindawi_ready = bool(hindawi_dir and hindawi_dir.exists() and list(hindawi_dir.glob("*.jsonl.gz")))
    tashkeel_cap_total = int(quota * 2 * 0.43) if hindawi_ready else quota * 2
    batch = []
    for pass_no in (1, 2):
        for path, doc in iter_jsonl_gz(paths):
            if writer.done or sum(writer.counts) >= tashkeel_cap_total:
                break
            meta = doc.get("meta") or {}
            tier = classify_tashkeel_doc(doc.get("text") or "", meta.get("orig_source") or "")
            if tier not in tiers:
                continue
            key = f"tashkeel|{tier}|{hash64((doc.get('text') or '')[:2000])}"
            u = hash_uniform(key)
            if pass_no == 1 and u >= rate:
                continue
            if pass_no == 2 and u < rate:
                continue
            text = clean_text(bucket, doc.get("text") or "", tok.normalizer)
            if len(text.split()) < 25 or arabic_ratio(text) < 0.55:
                continue
            hashes = deduper.accept(text, classical=True)
            if hashes is None:
                continue
            batch.append((text, tier, hashes))
            if len(batch) >= 128:
                encode_and_add(writer, tok, batch)
                batch = []
                log(bucket, writer.counts, "/", quota)
        if writer.done or sum(writer.counts) >= tashkeel_cap_total:
            break
        log(bucket, "second pass", writer.counts)
    encode_and_add(writer, tok, batch)
    batch = []
    log(bucket, "tashkeel part done", writer.counts, "cap", tashkeel_cap_total)
    if not writer.done:
        hindawi_paths = sorted(hindawi_dir.glob("*.jsonl.gz")) if hindawi_dir and hindawi_dir.exists() else []
        if not hindawi_paths:
            raise RuntimeError(
                f"vocalized shortfall {writer.counts}/{quota} and no diacritized "
                f"Hindawi shards in {hindawi_dir}")
        for path, doc in iter_jsonl_gz(shuffled_paths(hindawi_paths, seed)):
            if writer.done:
                break
            text = clean_text(bucket, doc.get("text") or "", tok.normalizer)
            if len(text.split()) < 25 or arabic_ratio(text) < 0.55:
                continue
            hashes = deduper.accept(text, classical=True)
            if hashes is None:
                continue
            batch.append((text, "hindawi_diacritized", hashes))
            if len(batch) >= 128:
                encode_and_add(writer, tok, batch)
                batch = []
                log(bucket, writer.counts, "/", quota)
        encode_and_add(writer, tok, batch)
    manifest = writer.close()
    save_bucket_manifest(bucket_dir, manifest)
    if not manifest["complete"]:
        raise RuntimeError(f"{bucket} shortfall: {manifest}")
    return manifest


def poetry_documents(inputs_dir: Path, seed: int) -> List[Tuple[str, str]]:
    rng = random.Random(seed)
    heldout_poets = set()
    hp = inputs_dir / "heldout_poets.json"
    if hp.exists():
        for p in json.loads(hp.read_text(encoding="utf-8")):
            heldout_poets.add(normalize_for_hash(p.get("name", "")))
            for alias in (p.get("aliases") or "").split("/"):
                if alias.strip():
                    heldout_poets.add(normalize_for_hash(alias))
    heldout_pairs = set()
    heldout_rhymes = {"ض", "ظ"}
    pp = inputs_dir / "heldout_pairs.json"
    if pp.exists():
        data = json.loads(pp.read_text(encoding="utf-8"))
        heldout_pairs = {(x["meter"], x["rawi"]) for x in data.get("heldout_compositional_pairs", [])}
        heldout_rhymes.update(x["rawi"] for x in data.get("heldout_full_rhymes", []))
    segments = []
    seg_path = inputs_dir / "contiguous_segments.jsonl.gz"
    for _, doc in iter_jsonl_gz([seg_path]):
        segments.append(doc)
    in_seg = set()
    for s in segments:
        for a, b in s.get("bayts", []):
            in_seg.add(normalize_for_hash(a) + "|" + normalize_for_hash(b))
    extra = []
    for name in ["verified_bayts_flat.jsonl.gz", "verified_bayts_unlabeled_flat.jsonl.gz"]:
        p = inputs_dir / name
        if not p.exists():
            continue
        for _, doc in iter_jsonl_gz([p]):
            key = normalize_for_hash(doc.get("sadr", "")) + "|" + normalize_for_hash(doc.get("ajuz", ""))
            if key not in in_seg:
                extra.append({"kind": "single", "meter": doc["meter"], "rawi": doc["rawi"],
                              "poet": doc.get("poet", ""), "bayts": [[doc["sadr"], doc["ajuz"]]]})
    segments.extend(extra)
    caps = {"mutadarak": 1.5, "madid": 2, "hazaj": 2, "muqtadab": 4,
            "mudari": 5.5, "munsarih": 1.25, "mujtath": 1.25}
    docs = []
    for s in segments:
        if normalize_for_hash(s.get("poet", "")) in heldout_poets:
            continue
        if s.get("rawi") in heldout_rhymes or (s.get("meter"), s.get("rawi")) in heldout_pairs:
            continue
        lines = "\n".join(f"<|sadr|> {a} <|ajuz|> {b}" for a, b in s.get("bayts", []))
        header = f"<|bahr:{s['meter']}|> <|rawi:{s['rawi']}|>\n" if rng.random() < 0.65 else ""
        text = header + lines
        reps = caps.get(s.get("meter"), 1)
        n = int(reps) + (1 if rng.random() < reps - int(reps) else 0)
        for _ in range(n):
            docs.append((text, s.get("meter", "poetry")))
    rng.shuffle(docs)
    return docs


def build_poetry_bucket(inputs_dir: Path, bucket_dir: Path, quota: int,
                        tok: TokenizerWrap, seed: int) -> dict:
    bucket = "poetry"
    if bucket_complete(bucket_dir, bucket, quota):
        log("skip complete bucket", bucket)
        return json.loads(bucket_manifest_path(bucket_dir, bucket).read_text(encoding="utf-8"))
    # Poetry is the one deliberate repeat: one full pass in each phase.
    writer = BucketWriter(bucket, quota, bucket_dir, seed=seed)
    for phase in (0, 1):
        docs = poetry_documents(inputs_dir, seed + phase * 1009)
        log("poetry phase", phase + 1, "docs", len(docs))
        batch = []
        # Force this pass into its own phase by temporarily filling the other count check:
        # add_ids chooses by remaining; instead write directly through a one-phase shim.
        for text, meter in docs:
            if writer.counts[phase] >= quota:
                break
            batch.append((text, meter))
            if len(batch) >= 256:
                for (txt, stat), ids in zip(batch, tok.encode_batch([x[0] for x in batch])):
                    # Direct phase write (same truncation/EOS rule as BucketWriter).
                    room = quota - writer.counts[phase]
                    if room <= 0:
                        break
                    doc = list(ids[:room])
                    if doc[-1] != EOS_ID:
                        if len(doc) < room:
                            doc.append(EOS_ID)
                        else:
                            doc[-1] = EOS_ID
                    arr = array.array("H", doc)
                    if sys.byteorder == "big":
                        arr.byteswap()
                    arr.tofile(writer._files[phase])
                    lens = array.array("I", [len(doc)])
                    if sys.byteorder == "big":
                        lens.byteswap()
                    lens.tofile(writer._len_files[phase])
                    writer.counts[phase] += len(doc)
                    writer.docs[phase] += 1
                    writer.stats[stat] += len(doc)
                batch = []
        if batch and writer.counts[phase] < quota:
            for (txt, stat), ids in zip(batch, tok.encode_batch([x[0] for x in batch])):
                room = quota - writer.counts[phase]
                if room <= 0:
                    break
                doc = list(ids[:room])
                if doc[-1] != EOS_ID:
                    if len(doc) < room:
                        doc.append(EOS_ID)
                    else:
                        doc[-1] = EOS_ID
                arr = array.array("H", doc)
                if sys.byteorder == "big":
                    arr.byteswap()
                arr.tofile(writer._files[phase])
                lens = array.array("I", [len(doc)])
                if sys.byteorder == "big":
                    lens.byteswap()
                lens.tofile(writer._len_files[phase])
                writer.counts[phase] += len(doc)
                writer.docs[phase] += 1
                writer.stats[stat] += len(doc)
        log("poetry phase done", phase + 1, writer.counts[phase], "/", quota)
    manifest = writer.close()
    save_bucket_manifest(bucket_dir, manifest)
    if not manifest["complete"]:
        raise RuntimeError(f"poetry shortfall: {manifest}")
    return manifest


def merge_phase(bucket_dir: Path, work_dir: Path, output_dir: Path, phase: int,
                quotas: Dict[str, int], seed: int) -> dict:
    import numpy as np

    work_dir.mkdir(parents=True, exist_ok=True)
    local = {}
    for bucket in quotas:
        src = bucket_dir / f"{bucket}_phase{phase}.bin"
        dst = work_dir / src.name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            log("copy bucket to local", src.name)
            shutil.copyfile(src, dst)
        lens_src = bucket_dir / f"{bucket}_phase{phase}.lens"
        lens_dst = work_dir / lens_src.name
        if not lens_dst.exists() or lens_dst.stat().st_size != lens_src.stat().st_size:
            shutil.copyfile(lens_src, lens_dst)
        local[bucket] = (dst, lens_dst)
    rng = random.Random(seed + phase)
    states = {}
    for bucket, (bin_path, lens_path) in local.items():
        lens = np.fromfile(lens_path, dtype="<u4")
        offsets = np.zeros(len(lens) + 1, dtype=np.int64)
        np.cumsum(lens, out=offsets[1:])
        order = list(range(len(lens)))
        rng.shuffle(order)
        states[bucket] = {
            "data": np.memmap(bin_path, dtype="<u2", mode="r"),
            "lens": lens, "offsets": offsets, "order": order, "pos": 0,
            "remaining": int(offsets[-1]),
        }
        if states[bucket]["remaining"] != quotas[bucket]:
            raise RuntimeError(f"{bucket} phase{phase} tokens {states[bucket]['remaining']} != {quotas[bucket]}")
    tmp_out = work_dir / f"train_phase{phase}.bin"
    written = 0
    target = sum(quotas.values())
    with open(tmp_out, "wb") as out:
        while written < target:
            active = [b for b, s in states.items() if s["remaining"] > 0]
            total_rem = sum(states[b]["remaining"] for b in active)
            pick = rng.random() * total_rem
            bucket = active[-1]
            acc = 0
            for b in active:
                acc += states[b]["remaining"]
                if pick < acc:
                    bucket = b
                    break
            s = states[bucket]
            doc_idx = s["order"][s["pos"]]
            s["pos"] += 1
            start, end = int(s["offsets"][doc_idx]), int(s["offsets"][doc_idx + 1])
            chunk = np.asarray(s["data"][start:end], dtype="<u2")
            out.write(chunk.tobytes())
            written += len(chunk)
            s["remaining"] -= len(chunk)
            if written % 50_000_000 < len(chunk):
                log("merge phase", phase, written, "/", target)
    final = output_dir / f"train_phase{phase}.bin"
    log("copy merged phase to Drive", final)
    shutil.copyfile(tmp_out, final)
    return {"phase": phase, "tokens": written, "bytes": final.stat().st_size, "path": str(final)}


def build_val(drive_base: Path, output_dir: Path, tok: TokenizerWrap, target: int = 5_000_000) -> Optional[dict]:
    val_dir = drive_base / "datasets_v2" / "val_heldout"
    if not val_dir.exists():
        return None
    per_source = {
        "fineweb2_ar_val.jsonl.gz": ("fineweb2", 1_400_000),
        "abuelkhair_news_val.jsonl.gz": ("abuelkhair", 600_000),
        "wikipedia_ar_val.jsonl.gz": ("wikipedia", 500_000),
        "shamela_clean_val.jsonl.gz": ("heritage", 1_250_000),
        "tashkeel_ar_val.jsonl.gz": ("vocalized_literary", 1_250_000),
    }
    out_path = output_dir / "val_h36k.bin"
    total = 0
    counts = Counter()
    with open(out_path, "wb") as out:
        for fname, (bucket, cap) in per_source.items():
            p = val_dir / fname
            if not p.exists():
                continue
            batch = []
            source_tokens = 0
            for _, doc in iter_jsonl_gz([p]):
                if source_tokens >= cap or total >= target:
                    break
                meta = doc.get("meta") or {}
                if fname.startswith("shamela") and classify_shamela_category(meta.get("category", "")) not in {"heritage", "commentary"}:
                    continue
                if fname.startswith("tashkeel") and classify_tashkeel_doc(doc.get("text") or "", meta.get("orig_source", "")) not in {
                    "A_literary_clean", "B_general_vocalized_clean", "C_literary_borderline"}:
                    continue
                text = clean_text(bucket, doc.get("text") or "", tok.normalizer)
                if len(text.split()) < 25:
                    continue
                batch.append(text)
                if len(batch) >= 128:
                    for ids in tok.encode_batch(batch):
                        doc_ids = list(ids[: max(0, cap - source_tokens)])
                        if not doc_ids:
                            break
                        if doc_ids[-1] != EOS_ID:
                            if len(doc_ids) < cap - source_tokens:
                                doc_ids.append(EOS_ID)
                            else:
                                doc_ids[-1] = EOS_ID
                        arr = array.array("H", doc_ids)
                        if sys.byteorder == "big":
                            arr.byteswap()
                        arr.tofile(out)
                        source_tokens += len(doc_ids)
                        total += len(doc_ids)
                        counts[bucket] += len(doc_ids)
                    batch = []
            if batch and source_tokens < cap and total < target:
                for ids in tok.encode_batch(batch):
                    doc_ids = list(ids[: max(0, cap - source_tokens)])
                    if not doc_ids:
                        break
                    if doc_ids[-1] != EOS_ID:
                        if len(doc_ids) < cap - source_tokens:
                            doc_ids.append(EOS_ID)
                        else:
                            doc_ids[-1] = EOS_ID
                    arr = array.array("H", doc_ids)
                    if sys.byteorder == "big":
                        arr.byteswap()
                    arr.tofile(out)
                    source_tokens += len(doc_ids)
                    total += len(doc_ids)
                    counts[bucket] += len(doc_ids)
    return {"tokens": total, "bytes": out_path.stat().st_size, "by_bucket": dict(counts), "path": str(out_path)}


def verify_outputs(output_dir: Path, quotas: Dict[str, int], tok: TokenizerWrap) -> dict:
    import numpy as np

    result = {"phases": {}, "quotas_per_phase": quotas}
    for phase in (1, 2):
        p = output_dir / f"train_phase{phase}.bin"
        data = np.memmap(p, dtype="<u2", mode="r")
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(chunk)
        result["phases"][str(phase)] = {
            "path": str(p), "bytes": p.stat().st_size, "tokens": int(len(data)),
            "expected_tokens": int(sum(quotas.values())),
            "max_token_id": int(data.max()) if len(data) else None,
            "eos_count": int(np.count_nonzero(data == EOS_ID)),
            "sha256": h.hexdigest(),
            "sample_decode": tok.tok.decode([int(x) for x in data[:160]]),
        }
        if len(data) != sum(quotas.values()):
            raise RuntimeError(f"phase {phase} token count mismatch")
        if int(data.max()) >= VOCAB_SIZE:
            raise RuntimeError(f"phase {phase} token id out of vocab")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive-base", default=os.environ.get("ARABIC_MODEL_WORKDIR", "work_dir/arabic-model-pro"))
    ap.add_argument("--inputs-dir", default="")
    ap.add_argument("--output-dir", default="")
    ap.add_argument("--work-dir", default=os.environ.get("ARABIC_WORK_DIR", "work_dir/one_billion"))
    ap.add_argument("--scale", type=float, default=1.0, help="1.0 = full 1B; 0.001 = smoke")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--skip-audit", action="store_true")
    ap.add_argument("--stop-before-vocalized", action="store_true")
    args = ap.parse_args()

    drive_base = Path(args.drive_base)
    inputs_dir = Path(args.inputs_dir) if args.inputs_dir else drive_base / "one-billion-mix" / "inputs"
    output_dir = Path(args.output_dir) if args.output_dir else drive_base / "one-billion-mix" / "tokenized_h36k_1b"
    work_dir = Path(args.work_dir)
    bucket_dir = output_dir / "buckets"
    output_dir.mkdir(parents=True, exist_ok=True)
    bucket_dir.mkdir(parents=True, exist_ok=True)
    quotas = {k: max(1000, int(round(v * args.scale))) for k, v in PHASE_QUOTAS.items()}
    # Keep smoke phases exactly proportional-ish; full scale is exact by construction.
    log("drive_base", drive_base)
    log("inputs", inputs_dir)
    log("output", output_dir)
    log("quotas/phase", quotas, "phase total", sum(quotas.values()))
    if not args.skip_download:
        download_missing_sources(drive_base, list(SOURCE_DIRS.keys()))
    audit_path = output_dir / "audit.json"
    if args.skip_audit and audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
    else:
        audit = audit_sources(drive_base, inputs_dir, output_dir)
    if args.audit_only:
        print(json.dumps(audit, ensure_ascii=False, indent=2))
        return
    missing_inputs = [k for k, v in audit["inputs"].items() if not v["exists"]]
    if missing_inputs:
        raise FileNotFoundError(f"missing inputs in {inputs_dir}: {missing_inputs}")
    normalizer = load_normalizer(inputs_dir)
    tok = TokenizerWrap(inputs_dir / "tokenizer-shair-hybrid-36k.json", normalizer)
    deduper = Deduper()
    manifests = {}
    manifests["poetry"] = build_poetry_bucket(inputs_dir, bucket_dir, quotas["poetry"], tok, args.seed)
    manifests.update(build_shamela_buckets(
        drive_base, bucket_dir, quotas, tok, deduper, audit, inputs_dir, args.seed, work_dir))
    for bucket in ["wikipedia", "abuelkhair", "fineweb2"]:
        manifests[bucket] = build_modern_bucket(
            bucket, drive_base, bucket_dir, quotas[bucket], tok, deduper, args.seed)
    if args.stop_before_vocalized:
        log("STOP_BEFORE_VOCALIZED complete buckets", list(manifests))
        return
    manifests["vocalized_literary"] = build_vocalized_bucket(
        drive_base, bucket_dir, quotas["vocalized_literary"], tok, deduper, audit, args.seed,
        hindawi_dir=drive_base / "one-billion-mix" / "diacritized_hindawi")
    merged = [merge_phase(bucket_dir, work_dir, output_dir, phase, quotas, args.seed) for phase in (1, 2)]
    val = build_val(drive_base, output_dir, tok, target=max(10_000, int(5_000_000 * args.scale)))
    verification = verify_outputs(output_dir, quotas, tok)
    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scale": args.scale,
        "tokenizer": "tokenizer-shair-hybrid-36k.json",
        "vocab_size": VOCAB_SIZE,
        "dtype": "uint16 little-endian",
        "eos_id": EOS_ID,
        "quotas_per_phase": quotas,
        "tokens_per_phase": sum(quotas.values()),
        "total_train_tokens": sum(quotas.values()) * 2,
        "buckets": manifests,
        "merged": merged,
        "val_extra_not_counted": val,
        "verification": verification,
        "notes": [
            "Poetry is one verified pass in each phase (deliberate 2 epochs total).",
            "All non-poetry buckets are disjoint documents between phases.",
            "Val is extra held-out data and is not counted in the 1B train tokens.",
            "Heritage/commentary from full Shamela categories (adab/history/biography/lexicon/grammar/rhetoric), not datasets_v2 religious-only shamela.",
            "Vocalized literary: clean tashkeel tiers (~43%) + Hindawi literary prose diacritized by tashkeel-nano-1p1m (~57%, synthetic diacritics).",
        ],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    log("ALL_DONE", output_dir)
    print(json.dumps({k: manifest[k] for k in ["tokens_per_phase", "total_train_tokens", "merged", "val_extra_not_counted"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
