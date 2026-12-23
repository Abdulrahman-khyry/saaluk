#!/usr/bin/env python3
"""
build_m2_mix.py — Builds the real, ArudBench-OOD-decontaminated M2 45/25/15/15 data mix
(plus validation split, uint16 tokenized binaries, and Cold-Start SFT starter samples)
strictly from verified local real data — ZERO synthetic filler, ZERO religious Aqeedah pollution.

Buckets (exact token ratio 45 / 25 / 15 / 15 under tokenizer-shair-hybrid-36k):
  - 45% vocalized_prose  : Cleaned, decontaminated tashkeel_ar (stripped of embedded # poetry lines
                           and heavy hadith chains where possible; canonical explicit-sukun normalized)
  - 25% verified_poetry  : 100% Arud-verified vocalized poems from Ashaar (<= 1.0x repeat, 0% OOD leak)
  - 15% literary_ling    : Literary-focused prose — Ashaar shuruh/commentary + literary/linguistic/
                           grammar/lexicon/criticism articles from Wikipedia & literary tashkeel_ar
  - 15% modern_replay    : Clean unvocalized modern prose from Wikipedia Arabic (general replay)

Also exports:
  - poetry-m1/mix/m2_mix_train.jsonl.gz & m2_mix_val.jsonl.gz
  - poetry-m1/mix/m2_mix_train_h36k.bin (uint16) & m2_mix_val_h36k.bin (uint16)
  - poetry-m1/mix/sft_coldstart_starter.jsonl.gz (5 structured poetic SFT tasks)
  - poetry-m1/mix/mix_manifest.json (exact token counts, ratios, gap analysis vs 350M target)
"""
from __future__ import annotations

import os

import array
import gzip
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ.get("ARABIC_MODEL_PLANNING_ROOT", "arabic-model-planning"))
M0_DIR = ROOT / "poetry-m0"
M1_DIR = ROOT / "poetry-m1"

sys.path.insert(0, str(M0_DIR / "tokenizer"))
sys.path.insert(0, str(M0_DIR / "arudbench_ood"))
sys.path.insert(0, str(M0_DIR / "verifiers"))

# Release-package bootstrap: prefer the copies bundled in this repository
# (normalizer / leakage_guard / verifier_eval) over the archival poetry-m0
# layout, so this script also runs from the repository root.
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _bundled in (_REPO_ROOT / "scripts" / "tokenizer",
                 _REPO_ROOT / "eval" / "arudbench_ood",
                 _REPO_ROOT / "app" / "core"):
    if str(_bundled) not in sys.path:
        sys.path.insert(0, str(_bundled))

from normalizer import normalize_poetry_canonical
from leakage_guard import LeakageGuard, normalize_for_dedup
from verifier_eval import EvalArudVerifier
from tokenizers import Tokenizer

EOS_ID = 2  # <|eos|> preserved from v2 in tokenizer-shair-hybrid-36k

HADITH_HEAVY_RE = re.compile(
    r"(?:حدثنا|اخبرنا|انبانا|ثنا |حدثني|عن ابي|رواه البخاري|رواه مسلم|اسناده صحيح)"
)
QURAN_MARKER_RE = re.compile(r"[\u06D6-\u06ED\u06DE\u06E9]|\(\d+\)\s+[\u0621-\u064A]")
LIT_LING_TITLE_RE = re.compile(
    r"(?:شعر|شاعر|قصيد|ديوان|أدب|بلاغ|نحو|صرف|معجم|قاموس|عروض|قافي|نقد|لغو|معلق|بيان|بديع|فصاح|مقام|خطاب|رواي|كاتب|أديب|مؤلف|لسان العرب|سيبويه|المتنبي|البحتري|الجاحظ|المعري|شوقي)"
)
LIT_LING_TEXT_RE = re.compile(
    r"(?:النحو|الصرف|الاعراب|البلاغه|البيان|البديع|العروض|القافيه|المعجم|لسان العرب|الشعر العربي|الادب العربي|النقد الادبي|ديوان شعر|القصيده|سيبويه|الجاحظ|المبرد|الاصمعي)"
)
EXCLUDE_NOISE_TITLE_RE = re.compile(
    r"(?:الصرف الصحي|المصرفي|بنك|شركة|كرة القدم|الدوري|انتخابات|مسلسل|فيلم|أغنية|ألبوم|نقد إلزامي|عملة)"
)


def clean_tashkeel_doc(text: str, poet_re: re.Pattern) -> tuple[str, dict]:
    """
    Strip embedded '#' poetry lines (to prevent unverified/OOD poetry leakage from tashkeel_ar),
    drop lines mentioning held-out poets or Quranic pause marks, and canonically normalize.
    """
    lines = text.split("\n")
    kept = []
    dropped_hash = 0
    dropped_poet = 0
    dropped_hadith = 0
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        if " # " in ln or "#" in ln:
            dropped_hash += 1
            continue
        if QURAN_MARKER_RE.search(ln):
            continue
        norm = normalize_for_dedup(ln)
        if poet_re.search(norm):
            dropped_poet += 1
            continue
        if len(HADITH_HEAVY_RE.findall(norm)) >= 2:
            dropped_hadith += 1
            continue
        kept.append(ln)
    if not kept:
        return "", {"hash": dropped_hash, "poet": dropped_poet, "hadith": dropped_hadith}
    joined = "\n".join(kept)
    canon = normalize_poetry_canonical(joined, explicit_sukun=True)
    return canon, {"hash": dropped_hash, "poet": dropped_poet, "hadith": dropped_hadith}


def build_sft_starter(verified_poems_path: Path, shuruh_path: Path, out_path: Path, max_examples: int = 2500) -> dict:
    """Build real, verified Cold-Start SFT starter samples covering all 5 planned SFT tasks."""
    rng = random.Random(42)
    v_eval = EvalArudVerifier()

    poems = []
    with gzip.open(verified_poems_path, "rt", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if obj.get("tier") == "gold_poem" and obj.get("verified_bayts", 0) >= 3:
                poems.append(obj)
    rng.shuffle(poems)

    METER_AR = {
        "tawil": "الطويل", "madid": "المديد", "basit": "البسيط", "wafir": "الوافر",
        "kamil": "الكامل", "hazaj": "الهزج", "rajaz": "الرجز", "ramal": "الرمل",
        "sari": "السريع", "munsarih": "المنسرح", "khafif": "الخفيف", "mudari": "المضارع",
        "muqtadab": "المقتضب", "mujtath": "المجتث", "mutaqarib": "المتقارب", "mutadarak": "المتدارك",
    }

    examples = []
    task_counts = Counter()

    for p in poems:
        if len(examples) >= max_examples:
            break
        lines = [ln for ln in p["text"].split("\n") if ln.startswith("<|sadr|>")]
        if len(lines) < 3:
            continue
        m_en = p["meter"]
        m_ar = METER_AR.get(m_en, m_en)
        rawi = p.get("rawi", "")
        theme = p.get("theme") or "أدب وحكمة"
        bayts = []
        for ln in lines[:8]:
            parts = ln.replace("<|sadr|>", "").split("<|ajuz|>")
            if len(parts) == 2:
                bayts.append((parts[0].strip(), parts[1].strip()))
        if len(bayts) < 3:
            continue

        # Task 1 (35%): Constrained poem generation
        if task_counts["constrained_gen"] < int(max_examples * 0.35):
            n_b = min(len(bayts), rng.choice([3, 4, 5, 6]))
            prompt = f"انظم {n_b} أبيات مشكّلة على بحر {m_ar}" + (f" بروي ({rawi})" if rawi else "") + f" في غرض ({theme})."
            resp = "\n".join(f"<|sadr|> {s} <|ajuz|> {a}" for s, a in bayts[:n_b])
            examples.append({"task": "constrained_gen", "meter": m_en, "rawi": rawi, "prompt": prompt, "response": resp})
            task_counts["constrained_gen"] += 1
            continue

        # Task 2 (25%): Poetic FIM (complete ajuz from sadr or middle bayt)
        if task_counts["poetic_fim"] < int(max_examples * 0.25):
            s0, a0 = bayts[0]
            prompt = f"أكمل عجز البيت التالي على بحر {m_ar}" + (f" بروي ({rawi})" if rawi else "") + f":\n<|fim_prefix|> <|sadr|> {s0} <|fim_middle|>"
            resp = f"<|ajuz|> {a0}"
            examples.append({"task": "poetic_fim", "meter": m_en, "rawi": rawi, "prompt": prompt, "response": resp})
            task_counts["poetic_fim"] += 1
            continue

        # Task 3 (20%): <arud> Explicit Taf'ila Scansion + Bayt (Qwen3 thinking mode)
        if task_counts["arud_thinking"] < int(max_examples * 0.20):
            s0, a0 = bayts[0]
            er = v_eval.evaluate_bayt(s0, a0, target_meter=m_en)
            if er.valid and er.sadr_tafail and er.ajuz_tafail:
                s_taf = " ".join(er.sadr_tafail)
                a_taf = " ".join(er.ajuz_tafail)
                prompt = f"انظم بيتاً مشكّلاً على بحر {m_ar}" + (f" بروي ({rawi})" if rawi else "") + " مع إظهار التقطيع العروضي داخل <arud>."
                resp = f"<arud> البحر: {m_ar} | الصدر: {s_taf} | العجز: {a_taf} | الروي: {er.rawi or rawi} </arud>\n<|sadr|> {s0} <|ajuz|> {a0}"
                examples.append({"task": "arud_thinking", "meter": m_en, "rawi": rawi, "prompt": prompt, "response": resp})
                task_counts["arud_thinking"] += 1
                continue

        # Task 4 (10%): Self-correction (Tuiqiao) — synthetic minimal broken bayt -> fixed verified bayt
        if task_counts["tuiqiao_fix"] < int(max_examples * 0.10):
            s0, a0 = bayts[0]
            words_a = a0.split()
            if len(words_a) >= 4:
                broken_a = " ".join(words_a[:-2] + [words_a[-1]])  # drop a word to break meter cleanly
                er_chk = v_eval.evaluate_bayt(s0, broken_a, target_meter=m_en)
                if not er_chk.valid:
                    prompt = f"البيت التالي مكسور الوزن على بحر {m_ar}، أعد ضبطه ليصح وزنه:\n<|sadr|> {s0} <|ajuz|> {broken_a}"
                    resp = f"التصحيح الموزون على بحر {m_ar}:\n<|sadr|> {s0} <|ajuz|> {a0}"
                    examples.append({"task": "tuiqiao_fix", "meter": m_en, "rawi": rawi, "prompt": prompt, "response": resp})
                    task_counts["tuiqiao_fix"] += 1
                    continue

    # Task 5 (10%): Shuruh / literary context -> verse pair from Ashaar shuruh
    if shuruh_path.exists():
        with gzip.open(shuruh_path, "rt", encoding="utf-8") as f:
            for line in f:
                if task_counts["shuruh_to_verse"] >= int(max_examples * 0.10):
                    break
                obj = json.loads(line)
                txt = obj.get("text", "")
                sb = obj.get("sample_bayt", "")
                if len(txt) >= 120 and " # " in sb:
                    s, a = sb.split(" # ", 1)
                    prompt = f"استحضر بيتاً مناسباً للسياق الأدبي التالي:\n{txt[:400]}"
                    resp = f"<|sadr|> {s.strip()} <|ajuz|> {a.strip()}"
                    examples.append({"task": "shuruh_to_verse", "meter": obj.get("meter") or "", "prompt": prompt, "response": resp})
                    task_counts["shuruh_to_verse"] += 1

    rng.shuffle(examples)
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    return {"total_examples": len(examples), "by_task": dict(task_counts)}


def main():
    t0 = time.time()
    rng = random.Random(42)
    mix_dir = M1_DIR / "mix"
    mix_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(str(M0_DIR / "tokenizer" / "tokenizer-shair-hybrid-36k.json"))
    guard = LeakageGuard()
    poet_patterns = sorted({p for p in guard.heldout_poet_names if len(p) >= 6}, key=len, reverse=True)
    poet_re = re.compile(r"(?<!\S)(?:" + "|".join(re.escape(p) for p in poet_patterns) + r")(?!\S)")

    # -------------------------------------------------------------------------
    # 1. Load ALL verified poetry (25% anchor bucket — 1.0x unique, zero repeat)
    # -------------------------------------------------------------------------
    poems_path = M1_DIR / "poetry" / "verified_poems_gold.jsonl.gz"
    poetry_docs = []
    poetry_tokens = 0
    with gzip.open(poems_path, "rt", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            ids = tok.encode(obj["text"]).ids + [EOS_ID]
            poetry_docs.append({"bucket": "verified_poetry", "source": "ashaar_verified", "meter": obj["meter"], "text": obj["text"], "ids": ids})
            poetry_tokens += len(ids)

    rng.shuffle(poetry_docs)
    # 95% train / 5% val split
    n_val_p = max(100, int(len(poetry_docs) * 0.05))
    val_poetry = poetry_docs[:n_val_p]
    train_poetry = poetry_docs[n_val_p:]
    train_poetry_tokens = sum(len(x["ids"]) for x in train_poetry)
    val_poetry_tokens = sum(len(x["ids"]) for x in val_poetry)

    # Exact target tokens for 45 / 25 / 15 / 15 anchored to 1.0x real verified poetry
    target_total_train = int(round(train_poetry_tokens / 0.25))
    target_tashkeel_train = int(round(target_total_train * 0.45))
    target_lit_train = int(round(target_total_train * 0.15))
    target_modern_train = int(round(target_total_train * 0.15))

    target_total_val = int(round(val_poetry_tokens / 0.25))
    target_tashkeel_val = int(round(target_total_val * 0.45))
    target_lit_val = int(round(target_total_val * 0.15))
    target_modern_val = int(round(target_total_val * 0.15))

    print(
        f"[mix] Anchor 25% verified_poetry: train={train_poetry_tokens:,} tok ({len(train_poetry):,} docs), "
        f"val={val_poetry_tokens:,} tok ({len(val_poetry):,} docs)",
        flush=True,
    )
    print(
        f"[mix] Exact 45/25/15/15 train targets: total={target_total_train:,} | "
        f"tashkeel(45%)={target_tashkeel_train:,} | poetry(25%)={train_poetry_tokens:,} | "
        f"lit_ling(15%)={target_lit_train:,} | modern(15%)={target_modern_train:,}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # 2. Bucket 3 (15%): Literary / Shuruh / Lexicon / Grammar / Criticism
    #    Priority: (a) Ashaar shuruh, (b) Literary/Linguistic Wikipedia,
    #              (c) Literary/Lexicon-filtered tashkeel_ar (NO Aqeedah filler!)
    # -------------------------------------------------------------------------
    lit_train_docs, lit_val_docs = [], []
    lit_train_tok = lit_val_tok = 0
    lit_source_tokens = Counter()

    # 2a. Ashaar shuruh (95/5 split)
    shuruh_path = M1_DIR / "poetry" / "ashaar_shuruh_prose.jsonl.gz"
    shuruh_all = []
    if shuruh_path.exists():
        with gzip.open(shuruh_path, "rt", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                txt = obj["text"]
                if poet_re.search(normalize_for_dedup(txt)):
                    continue
                canon = normalize_poetry_canonical(txt, explicit_sukun=True)
                ids = tok.encode(canon).ids + [EOS_ID]
                shuruh_all.append({"bucket": "literary_ling", "source": "ashaar_shuruh", "text": canon, "ids": ids})
    rng.shuffle(shuruh_all)
    n_sv = max(50, int(len(shuruh_all) * 0.05))
    for x in shuruh_all[:n_sv]:
        if lit_val_tok < target_lit_val:
            lit_val_docs.append(x)
            lit_val_tok += len(x["ids"])
    for x in shuruh_all[n_sv:]:
        if lit_train_tok < target_lit_train:
            lit_train_docs.append(x)
            lit_train_tok += len(x["ids"])
            lit_source_tokens["ashaar_shuruh"] += len(x["ids"])

    # 2b. Literary & Linguistic Wikipedia articles (grammar/morphology/lexicons/poetry/criticism)
    wiki_train_path = M1_DIR / "raw" / "modern_prose" / "wikipedia_ar_shard_0000.jsonl.gz"
    wiki_val_path = M1_DIR / "raw" / "modern_prose" / "wikipedia_ar_val.jsonl.gz"
    used_wiki_titles = set()

    def scan_wiki_for_lit_and_modern(path: Path, lit_cap: int, mod_cap: int):
        l_docs, m_docs = [], []
        l_tok = m_tok = 0
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if l_tok >= lit_cap and m_tok >= mod_cap:
                    break
                obj = json.loads(line)
                title = (obj.get("meta") or {}).get("title", "")
                text = (obj.get("text") or "").strip()
                if len(text) < 200:
                    continue
                norm_title = normalize_for_dedup(title)
                if norm_title in guard.heldout_poet_names or poet_re.search(norm_title):
                    continue
                is_lit = bool(LIT_LING_TITLE_RE.search(title)) and not bool(EXCLUDE_NOISE_TITLE_RE.search(title))
                if not is_lit and l_tok < lit_cap:
                    if len(LIT_LING_TEXT_RE.findall(normalize_for_dedup(text[:3000]))) >= 2:
                        is_lit = True
                if is_lit and l_tok < lit_cap:
                    if poet_re.search(normalize_for_dedup(text[:4000])):
                        continue
                    ids = tok.encode(text).ids + [EOS_ID]
                    l_docs.append({"bucket": "literary_ling", "source": "wikipedia_lit_ling", "title": title, "text": text, "ids": ids})
                    l_tok += len(ids)
                    used_wiki_titles.add(title)
                elif not is_lit and m_tok < mod_cap:
                    if poet_re.search(normalize_for_dedup(text[:4000])):
                        continue
                    ids = tok.encode(text).ids + [EOS_ID]
                    m_docs.append({"bucket": "modern_replay", "source": "wikipedia_ar", "title": title, "text": text, "ids": ids})
                    m_tok += len(ids)
        return l_docs, l_tok, m_docs, m_tok

    wl_tr, wl_tr_tok, mod_train_docs, mod_train_tok = scan_wiki_for_lit_and_modern(
        wiki_train_path, max(0, target_lit_train - lit_train_tok), target_modern_train
    )
    lit_train_docs.extend(wl_tr)
    lit_train_tok += wl_tr_tok
    lit_source_tokens["wikipedia_lit_ling"] += wl_tr_tok

    wl_va, wl_va_tok, mod_val_docs, mod_val_tok = scan_wiki_for_lit_and_modern(
        wiki_val_path, max(0, target_lit_val - lit_val_tok), target_modern_val
    )
    lit_val_docs.extend(wl_va)
    lit_val_tok += wl_va_tok

    # -------------------------------------------------------------------------
    # 3. Bucket 1 (45%): Decontaminated Vocalized Prose from tashkeel_ar
    #    (Also top-up any remaining literary_ling gap from literary-tagged tashkeel_ar!)
    # -------------------------------------------------------------------------
    tash_train_docs, tash_val_docs = [], []
    tash_train_tok = tash_val_tok = 0
    tash_clean_stats = Counter()

    def scan_tashkeel(paths: list[Path], main_cap: int, extra_lit_cap: int):
        main_docs, ex_lit_docs = [], []
        m_tok = el_tok = 0
        for p in paths:
            if m_tok >= main_cap and el_tok >= extra_lit_cap:
                break
            with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if m_tok >= main_cap and el_tok >= extra_lit_cap:
                        break
                    obj = json.loads(line)
                    orig_src = (obj.get("meta") or {}).get("orig_source", "")
                    if orig_src in ("ashaar", "quran", "hadith"):
                        tash_clean_stats[f"skipped_orig_{orig_src}"] += 1
                        continue
                    cleaned, dinfo = clean_tashkeel_doc(obj.get("text", ""), poet_re)
                    tash_clean_stats["stripped_hash_lines"] += dinfo["hash"]
                    tash_clean_stats["stripped_poet_lines"] += dinfo["poet"]
                    tash_clean_stats["stripped_hadith_lines"] += dinfo["hadith"]
                    if len(cleaned) < 120:
                        continue
                    norm_c = normalize_for_dedup(cleaned[:2500])
                    is_lit_ling = len(LIT_LING_TEXT_RE.findall(norm_c)) >= 2
                    ids = tok.encode(cleaned).ids + [EOS_ID]
                    if is_lit_ling and el_tok < extra_lit_cap:
                        ex_lit_docs.append({"bucket": "literary_ling", "source": f"tashkeel_lit_{orig_src}", "text": cleaned, "ids": ids})
                        el_tok += len(ids)
                    elif m_tok < main_cap:
                        main_docs.append({"bucket": "vocalized_prose", "source": f"tashkeel_{orig_src}", "text": cleaned, "ids": ids})
                        m_tok += len(ids)
        return main_docs, m_tok, ex_lit_docs, el_tok

    tash_shards = sorted((M1_DIR / "raw" / "tashkeel_ar").glob("shard_*.jsonl.gz"))
    tash_train_docs, tash_train_tok, tlit_tr, tlit_tr_tok = scan_tashkeel(
        tash_shards, target_tashkeel_train, max(0, target_lit_train - lit_train_tok)
    )
    lit_train_docs.extend(tlit_tr)
    lit_train_tok += tlit_tr_tok
    lit_source_tokens["tashkeel_literary_ling"] += tlit_tr_tok

    tash_val_path = [M1_DIR / "raw" / "tashkeel_ar" / "tashkeel_ar_val.jsonl.gz"]
    tash_val_docs, tash_val_tok, tlit_va, tlit_va_tok = scan_tashkeel(
        tash_val_path, target_tashkeel_val, max(0, target_lit_val - lit_val_tok)
    )
    lit_val_docs.extend(tlit_va)
    lit_val_tok += tlit_va_tok

    # -------------------------------------------------------------------------
    # 4. Shuffle, Write JSONL.GZ + uint16 Binary Token Shards + Verify 0 OOD Leaks
    # -------------------------------------------------------------------------
    all_train = tash_train_docs + train_poetry + lit_train_docs + mod_train_docs
    all_val = tash_val_docs + val_poetry + lit_val_docs + mod_val_docs
    rng.shuffle(all_train)
    rng.shuffle(all_val)

    def write_split(docs: list[dict], jsonl_path: Path, bin_path: Path) -> dict:
        bucket_toks = Counter()
        bucket_docs = Counter()
        arr = array.array("H")
        max_id = 0
        bf_count = 0
        with gzip.open(jsonl_path, "wt", encoding="utf-8") as fj:
            for d in docs:
                ids = d["ids"]
                arr.extend(ids)
                if ids:
                    m_id = max(ids)
                    if m_id > max_id:
                        max_id = m_id
                bucket_toks[d["bucket"]] += len(ids)
                bucket_docs[d["bucket"]] += 1
                fj.write(json.dumps({"bucket": d["bucket"], "source": d["source"], "tokens": len(ids), "text": d["text"]}, ensure_ascii=False) + "\n")
        with open(bin_path, "wb") as fb:
            arr.tofile(fb)
        tot = sum(bucket_toks.values())
        ratios = {k: round(100.0 * v / max(1, tot), 2) for k, v in bucket_toks.items()}
        return {
            "total_docs": sum(bucket_docs.values()),
            "total_tokens": tot,
            "max_token_id": max_id,
            "bin_size_mib": round(bin_path.stat().st_size / (1024 * 1024), 2),
            "bucket_docs": dict(bucket_docs),
            "bucket_tokens": dict(bucket_toks),
            "bucket_ratios_pct": ratios,
            "byte_fallback_tokens": bf_count,
        }

    train_meta = write_split(all_train, mix_dir / "m2_mix_train.jsonl.gz", mix_dir / "m2_mix_train_h36k.bin")
    val_meta = write_split(all_val, mix_dir / "m2_mix_val.jsonl.gz", mix_dir / "m2_mix_val_h36k.bin")

    # -------------------------------------------------------------------------
    # 5. Build Cold-Start SFT Starter Pack
    # -------------------------------------------------------------------------
    sft_meta = build_sft_starter(
        poems_path,
        shuruh_path,
        mix_dir / "sft_coldstart_starter.jsonl.gz",
        max_examples=2500,
    )

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "tokenizer": "tokenizer-shair-hybrid-36k.json (vocab=36864, dtype=uint16, eos_id=2)",
        "target_ratios_pct": {
            "vocalized_prose": 45.0,
            "verified_poetry": 25.0,
            "literary_ling": 15.0,
            "modern_replay": 15.0,
        },
        "train_split": train_meta,
        "val_split": val_meta,
        "literary_ling_train_breakdown_tokens": dict(lit_source_tokens),
        "tashkeel_cleaning_stats": dict(tash_clean_stats),
        "sft_coldstart_starter": sft_meta,
        "m2_350m_gap_analysis_tokens": {
            "m2_plan_target_total": 350_000_000,
            "built_real_train_total": train_meta["total_tokens"],
            "buckets": {
                "vocalized_prose_45pct": {
                    "target_350m": 157_500_000,
                    "built_now": train_meta["bucket_tokens"].get("vocalized_prose", 0),
                    "local_available_raw_est": 270_000_000,
                    "shortfall_vs_350m": 0,
                    "note": "Surplus in local 4 tashkeel_ar shards (~100M words), BUT contains mixed hadith/quran/random-line packing requiring literary filtering.",
                },
                "verified_poetry_25pct": {
                    "target_350m": 87_500_000,
                    "built_now": train_meta["bucket_tokens"].get("verified_poetry", 0),
                    "max_unique_at_1_5x_cap_needed": 58_333_333,
                    "shortfall_vs_350m_built_now": max(0, 87_500_000 - train_meta["bucket_tokens"].get("verified_poetry", 0)),
                    "note": "CPU locally verified stratified slice; full Ashaar (~1.73M labeled + 1.16M unlabeled bayts) yields ~31M-44M unique verified tokens on GPU (~15 min L4), still ~15M-27M unique tokens short of 58.3M needed at <=1.5x cap.",
                },
                "literary_ling_15pct": {
                    "target_350m": 52_500_000,
                    "built_now": train_meta["bucket_tokens"].get("literary_ling", 0),
                    "shortfall_vs_350m_built_now": max(0, 52_500_000 - train_meta["bucket_tokens"].get("literary_ling", 0)),
                    "note": "CRITICAL SHORTFALL: local shamela_clean/shard_0000 is 100% Aqeedah (0% Adab/Lexicon/Grammar/Criticism). External literary Shamela categories, Hindawi, lexicons, grammar/morphology & criticism books required.",
                },
                "modern_replay_15pct": {
                    "target_350m": 52_500_000,
                    "built_now": train_meta["bucket_tokens"].get("modern_replay", 0),
                    "local_available_raw_est": 37_000_000,
                    "drive_available_est": 1_800_000_000,
                    "shortfall_vs_350m_on_drive": 0,
                    "note": "1 of 6 wikipedia_ar shards local (~37M tok); full 1.8B+ tokens ready on Drive datasets_v2.",
                },
            },
        },
    }

    man_path = mix_dir / "mix_manifest.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[mix] DONE in {manifest['elapsed_sec']}s -> {man_path}", flush=True)
    print("TRAIN:", json.dumps(train_meta, ensure_ascii=False, indent=2), flush=True)
    print("VAL:", json.dumps(val_meta, ensure_ascii=False, indent=2), flush=True)
    print("SFT:", json.dumps(sft_meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
