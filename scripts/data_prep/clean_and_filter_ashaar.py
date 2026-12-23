#!/usr/bin/env python3
"""
clean_and_filter_ashaar.py — Full streaming cleaning, deduplication, and ArudBench-OOD
decontamination of local raw/ashaar/{0,1}.parquet (254,630 raw poems).

Outputs:
  - poetry-m1/poetry/ashaar_clean_labeled.jsonl.gz   (classical 16-meter labeled, decontaminated)
  - poetry-m1/poetry/ashaar_clean_unlabeled.jsonl.gz (fusha amudi without meter label, decontaminated)
  - poetry-m1/poetry/ashaar_shuruh_prose.jsonl.gz    (extracted poem descriptions/commentary, decontaminated)
  - poetry-m1/audit/ashaar_cleaning_report.json      (exact real counts & filter breakdown)
"""
from __future__ import annotations

import os

import gzip
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(os.environ.get("ARABIC_MODEL_PLANNING_ROOT", "arabic-model-planning"))
M0_DIR = ROOT / "poetry-m0"
M1_DIR = ROOT / "poetry-m1"
sys.path.insert(0, str(M0_DIR / "arudbench_ood"))

# Release-package bootstrap: prefer the copies bundled in this repository
# (normalizer / leakage_guard / verifier_eval) over the archival poetry-m0
# layout, so this script also runs from the repository root.
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _bundled in (_REPO_ROOT / "scripts" / "tokenizer",
                 _REPO_ROOT / "eval" / "arudbench_ood",
                 _REPO_ROOT / "app" / "core"):
    if str(_bundled) not in sys.path:
        sys.path.insert(0, str(_bundled))

from leakage_guard import LeakageGuard, normalize_for_dedup

METER_MAP = {
    "الطويل": "tawil", "بحر الطويل": "tawil",
    "المديد": "madid", "بحر المديد": "madid",
    "البسيط": "basit", "بحر البسيط": "basit", "بحر مجزوء البسيط": "basit",
    "بحر مخلع البسيط": "basit", "مخلع البسيط": "basit", "مجزوء البسيط": "basit",
    "الوافر": "wafir", "بحر الوافر": "wafir", "بحر مجزوء الوافر": "wafir", "مجزوء الوافر": "wafir",
    "الكامل": "kamil", "بحر الكامل": "kamil", "بحر مجزوء الكامل": "kamil",
    "بحر أحذ الكامل": "kamil", "مجزوء الكامل": "kamil", "أحذ الكامل": "kamil",
    "الهزج": "hazaj", "بحر الهزج": "hazaj",
    "الرجز": "rajaz", "بحر الرجز": "rajaz", "بحر مجزوء الرجز": "rajaz",
    "بحر مشطور الرجز": "rajaz", "مجزوء الرجز": "rajaz", "مشطور الرجز": "rajaz",
    "الرمل": "ramal", "بحر الرمل": "ramal", "بحر مجزوء الرمل": "ramal", "مجزوء الرمل": "ramal",
    "السريع": "sari", "بحر السريع": "sari",
    "المنسرح": "munsarih", "بحر المنسرح": "munsarih", "بحر منهوك المنسرح": "munsarih",
    "الخفيف": "khafif", "بحر الخفيف": "khafif", "بحر مجزوء الخفيف": "khafif", "مجزوء الخفيف": "khafif",
    "المضارع": "mudari", "بحر المضارع": "mudari",
    "المقتضب": "muqtadab", "بحر المقتضب": "muqtadab",
    "المجتث": "mujtath", "بحر المجتث": "mujtath",
    "المتقارب": "mutaqarib", "بحر المتقارب": "mutaqarib", "بحر مجزوء المتقارب": "mutaqarib", "مجزوء المتقارب": "mutaqarib",
    "المتدارك": "mutadarak", "بحر المتدارك": "mutadarak", "الخبب": "mutadarak", "بحر الخبب": "mutadarak",
}

NON_CLASSICAL_METERS = {
    "التفعيله", "شعر التفعيلة", "شعر حر", "نثريه", "نثرية", "عامي",
    "الموشح", "بحر موشح", "بحر مجزوء موشح", "موشح",
    "الدوبيت", "بحر الدوبيت", "دوبيت",
    "المواليا", "بحر المواليا", "مواليا",
    "المسحوب", "بحر المسحوب", "النبطي", "نبطي", "الهجيني", "الكان وكان", "القوما", "الزجل",
}

# Explicit extra Ashaar spelling variants of the 64 sealed ArudBench-OOD heldout poets
EXTRA_HELDOUT_POET_ALIASES = {
    "ابن حمديس",
    "الطرماح",
    "ابن دريد الازدي",
    "ابن شهيد",
    "علي بن محمد التهامي",
    "ابو الحسن التهامي",
    "الاخطل الصغير بشاره الخوري",
    "بشاره الخوري الاخطل الصغير",
    "القطامي التغلبي",
    "الكميت بن زيد الاسدي",
    "الاحوص",
    "ابو بكر الصنوبري",
    "المتلمس",
    "المثقب",
    "المرقش الاصغر",
    "ابن هانئ",
    "ابن دراج",
    "ابن خفاجه الاندلسي",
    "ابن سهل الاندلسي",
    "ابن سهل",
    "ابن حجه",
    "ابن سناء الملك المصري",
    "ابو الفتح البستي الكاتب",
    "الرصافي",
    "البردوني",
    "ابراهيم طوقان النابلسي",
    "طوقان",
    "عمر ابو ريشه الحمصي",
    "بدوي الجبل محمد سليمان الاحمد",
    "تبط شرا",
}

HTML_TAG_RE = re.compile(r"<[^>]+>")
CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\u200b-\u200f\u202a-\u202e\ufeff]")
AR_LETTER_RE = re.compile(r"[\u0621-\u063A\u0641-\u064A\u0671]")
DIAC_RE = re.compile(r"[\u064B-\u065F\u0670\u06E5\u06E6\u0640]")
WS_RE = re.compile(r"\s+")


def clean_hemistich(s: str) -> str:
    s = HTML_TAG_RE.sub(" ", s or "")
    s = CTRL_RE.sub("", s)
    s = s.replace("\u0640", "")
    # Strip enclosing quotes/brackets/stars often found in scraped verses
    s = s.strip(" \t\r\n*•-–—«»\"'()[]{}،؛:.!؟/\\")
    s = WS_RE.sub(" ", s).strip()
    return s


def rough_rawi_char(ajuz: str) -> str:
    """Fast pre-diacritization rawi letter estimate for heldout full-rhyme (ظ/ض) check."""
    bare = DIAC_RE.sub("", ajuz)
    letters = AR_LETTER_RE.findall(bare)
    if not letters:
        return ""
    idx = len(letters) - 1
    # Strip trailing ishba' madd or pronoun ha/ha-alif
    if letters[idx] in ("ا", "و", "ي", "ى") and idx >= 1:
        idx -= 1
    if letters[idx] in ("ه", "ة") and idx >= 1:
        idx -= 1
    return letters[idx]


def extract_desc_text(desc_obj) -> str:
    """Recursively collect plain Arabic text from Ashaar's structured poem description list."""
    if not desc_obj:
        return ""
    parts = []

    def walk(node):
        if node is None:
            return
        if isinstance(node, str):
            parts.append(node)
        elif isinstance(node, list):
            for x in node:
                walk(x)
        elif isinstance(node, dict):
            for k in ("text", "partA", "partB"):
                v = node.get(k)
                if isinstance(v, str) and v.strip():
                    parts.append(v)
            ch = node.get("children")
            if ch:
                walk(ch)

    walk(desc_obj)
    txt = WS_RE.sub(" ", CTRL_RE.sub(" ", " ".join(parts))).strip()
    return txt


def main():
    t0 = time.time()
    guard = LeakageGuard()
    blocked_poet_norms = set(guard.heldout_poet_names) | {
        normalize_for_dedup(a) for a in EXTRA_HELDOUT_POET_ALIASES
    }
    heldout_full_rhymes = set(guard.heldout_full_rhymes)  # {'ظ', 'ض'}

    raw_dir = M1_DIR / "raw" / "ashaar"
    out_dir = M1_DIR / "poetry"
    out_dir.mkdir(parents=True, exist_ok=True)

    f_labeled = gzip.open(out_dir / "ashaar_clean_labeled.jsonl.gz", "wt", encoding="utf-8")
    f_unlabeled = gzip.open(out_dir / "ashaar_clean_unlabeled.jsonl.gz", "wt", encoding="utf-8")
    f_shuruh = gzip.open(out_dir / "ashaar_shuruh_prose.jsonl.gz", "wt", encoding="utf-8")

    stats = Counter()
    meter_counts_poems = Counter()
    meter_counts_bayts = Counter()
    era_counts = Counter()
    blocked_poets_counter = Counter()
    blocked_rhyme_counter = Counter()

    seen_poem_hashes = set()
    shuruh_docs = 0
    shuruh_words = 0

    cols = [
        "poem title", "poem meter", "poem verses", "poem theme",
        "poet name", "poet era", "poem language type", "poem description",
    ]

    for pq_path in sorted(raw_dir.glob("*.parquet")):
        pf = pq.ParquetFile(pq_path)
        for batch in pf.iter_batches(batch_size=2048, columns=cols):
            d = batch.to_pydict()
            n = len(d["poem verses"])
            for i in range(n):
                stats["raw_poems"] += 1
                lang = (d["poem language type"][i] or "").strip()
                if lang in ("عامي", "شعبي"):
                    stats["dropped_non_fusha"] += 1
                    continue

                m_raw = (d["poem meter"][i] or "").strip()
                if m_raw in NON_CLASSICAL_METERS:
                    stats["dropped_non_classical_meter"] += 1
                    continue
                m_key = METER_MAP.get(m_raw)
                if m_raw and m_raw not in ("عموديه", "عمودية", "None", "-") and m_key is None:
                    # Unknown meter label: check if contains classical meter substring
                    for k_ar, k_en in METER_MAP.items():
                        if k_ar in m_raw:
                            m_key = k_en
                            break

                poet = (d["poet name"][i] or "").strip()
                poet_norm = normalize_for_dedup(poet)
                if poet_norm and poet_norm in blocked_poet_norms:
                    stats["blocked_heldout_poet_poems"] += 1
                    blocked_poets_counter[poet] += 1
                    vs_raw = d["poem verses"][i] or []
                    stats["blocked_heldout_poet_bayts"] += len(vs_raw) // 2
                    continue

                vs_raw = d["poem verses"][i] or []
                vs = [clean_hemistich(v) for v in vs_raw if v and clean_hemistich(v)]
                if len(vs) < 2 or len(vs) % 2 != 0:
                    stats["dropped_short_or_odd"] += 1
                    continue

                # Validate hemistich lengths & Arabic content
                bayts = []
                bad_bayts = 0
                for j in range(0, len(vs), 2):
                    s, a = vs[j], vs[j + 1]
                    ns_ar = len(AR_LETTER_RE.findall(s))
                    na_ar = len(AR_LETTER_RE.findall(a))
                    if ns_ar < 6 or na_ar < 6 or len(s) > 110 or len(a) > 110:
                        bad_bayts += 1
                        continue
                    bayts.append((s, a))

                if not bayts:
                    stats["dropped_malformed_bayts"] += 1
                    continue
                stats["dropped_individual_bad_bayts"] += bad_bayts

                # Global poem deduplication
                sig_parts = [normalize_for_dedup(bayts[0][0]), normalize_for_dedup(bayts[0][1])]
                if len(bayts) > 1:
                    sig_parts.extend([normalize_for_dedup(bayts[-1][0]), normalize_for_dedup(bayts[-1][1])])
                sig = "|".join(sig_parts) + f"#{len(bayts)}"
                h = hashlib.md5(sig.encode("utf-8")).digest()
                if h in seen_poem_hashes:
                    stats["dropped_duplicate_poems"] += 1
                    continue
                seen_poem_hashes.add(h)

                # Pre-filter poems whose dominant rhyme letter is held-out full rhyme (ظ / ض)
                rawi_votes = Counter(rough_rawi_char(a) for _, a in bayts[:8])
                top_rawi, top_cnt = rawi_votes.most_common(1)[0] if rawi_votes else ("", 0)
                if top_rawi in heldout_full_rhymes and top_cnt >= max(1, len(bayts[:8]) // 2):
                    stats["blocked_heldout_full_rhyme_poems"] += 1
                    stats["blocked_heldout_full_rhyme_bayts"] += len(bayts)
                    blocked_rhyme_counter[top_rawi] += 1
                    continue

                rec = {
                    "poet": poet,
                    "era": (d["poet era"][i] or "").strip(),
                    "title": (d["poem title"][i] or "").strip(),
                    "theme": (d["poem theme"][i] or "").strip(),
                    "meter": m_key,
                    "meter_raw": m_raw,
                    "bayts": bayts,
                }
                if m_key:
                    f_labeled.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats["kept_labeled_poems"] += 1
                    stats["kept_labeled_bayts"] += len(bayts)
                    meter_counts_poems[m_key] += 1
                    meter_counts_bayts[m_key] += len(bayts)
                else:
                    f_unlabeled.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats["kept_unlabeled_poems"] += 1
                    stats["kept_unlabeled_bayts"] += len(bayts)

                era_counts[rec["era"] or "غير محدد"] += 1

                # Extract literary commentary / shuruh if present and clean
                desc_txt = extract_desc_text(d["poem description"][i])
                if len(desc_txt) >= 60 and len(AR_LETTER_RE.findall(desc_txt)) >= 40:
                    w_cnt = len(desc_txt.split())
                    shuruh_obj = {
                        "source": "ashaar_shuruh",
                        "poet": poet,
                        "era": rec["era"],
                        "meter": m_key,
                        "title": rec["title"],
                        "words": w_cnt,
                        "text": desc_txt,
                        "sample_bayt": f"{bayts[0][0]} # {bayts[0][1]}",
                    }
                    f_shuruh.write(json.dumps(shuruh_obj, ensure_ascii=False) + "\n")
                    shuruh_docs += 1
                    shuruh_words += w_cnt

    f_labeled.close()
    f_unlabeled.close()
    f_shuruh.close()

    report = {
        "elapsed_sec": round(time.time() - t0, 2),
        "stats": dict(stats),
        "blocked_heldout_poets_unique": len(blocked_poets_counter),
        "blocked_heldout_poets_top30": dict(blocked_poets_counter.most_common(30)),
        "blocked_heldout_full_rhymes_poems": dict(blocked_rhyme_counter),
        "kept_labeled_by_meter_poems": dict(meter_counts_poems.most_common()),
        "kept_labeled_by_meter_bayts": dict(meter_counts_bayts.most_common()),
        "kept_by_era_poems": dict(era_counts.most_common()),
        "shuruh_extracted": {"docs": shuruh_docs, "words": shuruh_words},
    }
    rep_path = M1_DIR / "audit" / "ashaar_cleaning_report.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["stats"], ensure_ascii=False, indent=2), flush=True)
    print(f"Shuruh extracted: {shuruh_docs:,} docs, {shuruh_words:,} words", flush=True)
    print(f"Blocked heldout poets: {len(blocked_poets_counter)} unique names, {stats['blocked_heldout_poet_poems']:,} poems, {stats['blocked_heldout_poet_bayts']:,} bayts", flush=True)
    print(f"Blocked full rhymes (ظ/ض): {dict(blocked_rhyme_counter)} ({stats['blocked_heldout_full_rhyme_bayts']:,} bayts)", flush=True)
    print(f"Done in {report['elapsed_sec']}s -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
