#!/usr/bin/env python3
"""
HISTORICAL REFERENCE — NOT RUNNABLE AS SHIPPED: this script imports
``verifier_train`` (TrainArudVerifier) and ``labels``, which are not included
in this release package and are not recreated here.  It is kept for
transparency about how the verified-poetry data was produced.  The other
imports (``verifier_eval``, ``normalizer``, ``leakage_guard``) do resolve to
the bundled copies via the bootstrap below.  ``build_contiguous_segments.py``
imports this module, so it inherits the same limitation.

diacritize_and_verify_poetry.py — Multi-core CPU (or GPU-ready) diacritization,
logit-guided prosodic disambiguation, poetry-m0 verification, and ArudBench-OOD
post-diacritization decontamination for cleaned Ashaar poems.

Uses:
  - poetry-m1/models/tashkeel-nano-1p1m/model.onnx (FP32, 3 workers x 1 thread)
  - poetry-m0/tokenizer/normalizer.py (normalize_poetry_canonical, explicit_sukun=True)
  - poetry-m0/verifiers/verifier_train.py (TrainArudVerifier)
  - poetry-m0/verifiers/verifier_eval.py (EvalArudVerifier — independent cross-audit)
  - poetry-m0/arudbench_ood/leakage_guard.py (0.0% OOD leakage)

Outputs:
  - poetry-m1/poetry/verified_poems_gold.jsonl.gz    (verified poems & bayts with arud metadata)
  - poetry-m1/poetry/verified_bayts_flat.jsonl.gz    (flat verified bayts for SFT/FIM)
  - poetry-m1/audit/poetry_verification_report.json  (complete real metrics)
"""
from __future__ import annotations

import os

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import random
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

ROOT = Path(os.environ.get("ARABIC_MODEL_PLANNING_ROOT", "arabic-model-planning"))
M0_DIR = ROOT / "poetry-m0"
M1_DIR = ROOT / "poetry-m1"
MODEL_DIR = M1_DIR / "models" / "tashkeel-nano-1p1m"

sys.path.insert(0, str(M0_DIR / "verifiers"))
sys.path.insert(0, str(M0_DIR / "tokenizer"))
sys.path.insert(0, str(M0_DIR / "arudbench_ood"))
sys.path.insert(0, str(MODEL_DIR))

# Release-package bootstrap: prefer the copies bundled in this repository
# (normalizer / leakage_guard / verifier_eval) over the archival poetry-m0
# layout, so this script also runs from the repository root.
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _bundled in (_REPO_ROOT / "scripts" / "tokenizer",
                 _REPO_ROOT / "eval" / "arudbench_ood",
                 _REPO_ROOT / "app" / "core"):
    if str(_bundled) not in sys.path:
        sys.path.insert(0, str(_bundled))

from verifier_train import TrainArudVerifier
from verifier_eval import EvalArudVerifier
from normalizer import normalize_poetry_canonical
from leakage_guard import LeakageGuard, normalize_for_dedup
from labels import (
    marks_for_label,
    C_BARE,
    C_FATHA,
    C_DAMMA,
    C_KASRA,
    C_FATHATAN,
    C_DAMMATAN,
    C_KASRATAN,
)
from tokenizers import Tokenizer

MARK_RANGES = ((0x064B, 0x0652), (0x0670, 0x0670), (0x0653, 0x065F), (0x06D6, 0x06ED))
AR_BASES = frozenset("ءآأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىيٱ")
TANWIN_TO_VOWEL = {C_FATHATAN: C_FATHA, C_DAMMATAN: C_DAMMA, C_KASRATAN: C_KASRA}

# Worker globals
_W_SESS = None
_W_CHAR2ID = None
_W_PAD = 0
_W_UNK = 3
_W_VTRAIN = None


def strip_marks(text: str) -> str:
    out = []
    for ch in text:
        o = ord(ch)
        if (0x064B <= o <= 0x0652) or o == 0x0670 or (0x0653 <= o <= 0x065F) or (0x06D6 <= o <= 0x06ED) or o == 0x0640:
            continue
        out.append(ch)
    return unicodedata.normalize("NFC", "".join(out))


def _init_worker(model_path: str):
    global _W_SESS, _W_CHAR2ID, _W_PAD, _W_UNK, _W_VTRAIN
    tok_cfg = json.loads((MODEL_DIR / "tokenizer.json").read_text(encoding="utf-8"))
    _W_CHAR2ID = {ch: i for i, ch in enumerate(tok_cfg["vocab"])}
    _W_PAD = tok_cfg["pad"]
    _W_UNK = tok_cfg["unk"]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    _W_SESS = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
    _W_VTRAIN = TrainArudVerifier()


def _render_hemistich(text: str, labels: List[int]) -> str:
    out = []
    n = len(text)
    for i, ch in enumerate(text):
        out.append(ch)
        if ch in AR_BASES:
            lbl = labels[i]
            if lbl == C_BARE and ch not in ("ا", "آ", "ٱ", "ى", "و", "ي") and i + 1 < n and text[i + 1] in ("ا", "ى"):
                lbl = C_FATHA
            out.append(marks_for_label(lbl))
    return normalize_poetry_canonical("".join(out), explicit_sukun=True)


def _disambiguate_hemistich(text: str, logits_slice: np.ndarray, target_meter: str) -> Tuple[bool, str, int]:
    n = len(text)
    l = logits_slice[:n]
    l = l - l.max(axis=-1, keepdims=True)
    logp = l - np.log(np.exp(l).sum(axis=-1, keepdims=True))
    top3 = np.argsort(-logp, axis=-1)[:, :3]
    base = [int(top3[i, 0]) for i in range(n)]

    # Classical poetry orthographic fixes: no hemistich-final tanwin, no bare consonant before alif
    for i in range(n - 1, -1, -1):
        if text[i] in AR_BASES:
            if base[i] in TANWIN_TO_VOWEL:
                base[i] = TANWIN_TO_VOWEL[base[i]]
            break
    for i in range(n - 1):
        if text[i] in AR_BASES and text[i] not in ("ا", "آ", "ٱ", "ى", "و", "ي") and base[i] == C_BARE and text[i + 1] in ("ا", "ى"):
            base[i] = C_FATHA

    def check(lbls):
        s = _render_hemistich(text, lbls)
        pats = _W_VTRAIN.transcribe_hemistich_fst(s, apply_final_ishba=True)
        ms = _W_VTRAIN.match_hemistich_meters(pats)
        return (target_meter in ms), s

    ok, s0 = check(base)
    if ok:
        return True, s0, 0

    cands = []
    for i, ch in enumerate(text):
        if ch not in AR_BASES or ch in ("ا", "آ", "ٱ", "ى"):
            continue
        c1, c2, c3 = int(top3[i, 0]), int(top3[i, 1]), int(top3[i, 2])
        m12 = float(logp[i, c1] - logp[i, c2])
        cands.append((m12, i, c2))
        if m12 < 3.0:
            m13 = float(logp[i, c1] - logp[i, c3])
            if m13 < 4.5:
                cands.append((m13, i, c3))
    cands.sort(key=lambda x: x[0])

    # 1-char flips
    for margin, pos, alt in cands[:8]:
        if margin > 4.5:
            break
        lbls = base.copy()
        lbls[pos] = alt
        ok, s = check(lbls)
        if ok:
            return True, s, 1

    # 2-char flips (top 5 uncertain positions)
    top_s = [(m, p, a) for m, p, a in cands[:5] if m <= 3.2]
    tried = 0
    for a in range(len(top_s)):
        for b in range(a + 1, len(top_s)):
            if top_s[a][1] == top_s[b][1]:
                continue
            tried += 1
            if tried > 10:
                break
            lbls = base.copy()
            lbls[top_s[a][1]] = top_s[a][2]
            lbls[top_s[b][1]] = top_s[b][2]
            ok, s = check(lbls)
            if ok:
                return True, s, 2

    return False, s0, -1


def _process_chunk(poems_chunk: List[dict]) -> List[dict]:
    """Diacritize & verify a chunk of poems inside one worker process."""
    # Flatten all bayts in chunk, sort by bare length for tight ONNX batching
    flat_items = []  # (poem_idx, bayt_idx, meter, s_bare, a_bare, full_str)
    for pi, p in enumerate(poems_chunk):
        meter = p["meter"]
        for bi, (s, a) in enumerate(p["bayts"]):
            sb = strip_marks(s)
            ab = strip_marks(a)
            full = sb + "\n" + ab
            if 10 <= len(full) <= 250 and len(sb) >= 5 and len(ab) >= 5:
                flat_items.append((pi, bi, meter, sb, ab, full))

    if not flat_items:
        return []

    # Sort by length to minimize padding in ONNX
    order = sorted(range(len(flat_items)), key=lambda idx: len(flat_items[idx][5]))
    bs = 64
    results_per_poem: Dict[int, List[Tuple[int, dict]]] = defaultdict(list)

    for start in range(0, len(order), bs):
        sub_idxs = order[start : start + bs]
        max_len = max(len(flat_items[idx][5]) for idx in sub_idxs)
        arr = np.full((len(sub_idxs), max_len), _W_PAD, dtype=np.int64)
        for bi_row, idx in enumerate(sub_idxs):
            txt = flat_items[idx][5]
            for ci, ch in enumerate(txt):
                arr[bi_row, ci] = _W_CHAR2ID.get(ch, _W_UNK)

        logits = _W_SESS.run(None, {"input_ids": arr})[0]

        for bi_row, idx in enumerate(sub_idxs):
            pi, bi, meter, sb, ab, _ = flat_items[idx]
            lg = logits[bi_row]
            ls = lg[: len(sb)]
            la = lg[len(sb) + 1 : len(sb) + 1 + len(ab)]

            ok_s, ps, fs = _disambiguate_hemistich(sb, ls, meter)
            if not ok_s:
                results_per_poem[pi].append((bi, {"valid": False, "flips": -1}))
                continue
            ok_a, pa, fa = _disambiguate_hemistich(ab, la, meter)
            if not ok_a:
                results_per_poem[pi].append((bi, {"valid": False, "flips": -1}))
                continue

            vres = _W_VTRAIN.verify_bayt(ps, pa, target_meter=meter)
            results_per_poem[pi].append(
                (
                    bi,
                    {
                        "valid": vres.valid,
                        "sadr": ps,
                        "ajuz": pa,
                        "meter": vres.detected_meter or meter,
                        "rawi": vres.rawi,
                        "haraka": vres.rawi_haraka,
                        "flips": max(fs, fa),
                    },
                )
            )

    out_poems = []
    for pi, p in enumerate(poems_chunk):
        b_list = sorted(results_per_poem.get(pi, []), key=lambda x: x[0])
        out_poems.append(
            {
                "poet": p["poet"],
                "era": p["era"],
                "title": p["title"],
                "theme": p["theme"],
                "meter": p["meter"],
                "total_bayts": len(p["bayts"]),
                "results": [x[1] for x in b_list],
            }
        )
    return out_poems


def select_stratified_poems(in_path: Path, max_bayts: int, seed: int = 42) -> List[dict]:
    """
    Select complete poems stratified across all 16 Khalil meters and classical eras
    so rare meters get 100% inclusion and major meters are proportionally balanced.
    """
    rng = random.Random(seed)
    by_meter: Dict[str, List[dict]] = defaultdict(list)

    # First pass: bucket poems by meter (keeping concise poems <= 80 bayts for clean diversity)
    with gzip.open(in_path, "rt", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            nb = len(obj["bayts"])
            if nb < 2 or nb > 80:
                continue
            by_meter[obj["meter"]].append(obj)

    # Priority eras (classical literary core first, then modern fusha)
    ERA_WEIGHT = {
        "العصر الجاهلي": 0, "قبل الإسلام": 0, "المخضرمين": 1, "العصر الإسلامي": 1,
        "العصر الأموي": 2, "العصر العباسي": 3, "العصر الأندلسي": 4, "المغرب والأندلس": 4,
        "العصر الفاطمي": 5, "العصر الأيوبي": 5, "العصر المملوكي": 6, "عصر بين الدولتين": 6,
        "العصر العثماني": 7, "العصر الحديث": 8, "": 9,
    }

    for m, plist in by_meter.items():
        # Shuffle within each era bucket so we sample diverse poets across all classical eras
        rng.shuffle(plist)
        plist.sort(key=lambda x: ERA_WEIGHT.get(x.get("era", ""), 9))

    # Allocate bayt budget: include ALL rare meters first (<= 4000 bayts), then round-robin
    selected = []
    sel_bayts = 0
    # Quota per meter: ensure every meter gets at least up to its full stock or proportional share
    meters_sorted = sorted(by_meter.keys(), key=lambda m: sum(len(x["bayts"]) for x in by_meter[m]))

    # Step 1: Take all poems from rare meters (total bayts <= 6000)
    remaining_meters = []
    for m in meters_sorted:
        m_bayts = sum(len(x["bayts"]) for x in by_meter[m])
        if m_bayts <= 6000 and sel_bayts + m_bayts <= max_bayts:
            selected.extend(by_meter[m])
            sel_bayts += m_bayts
        else:
            remaining_meters.append(m)

    # Step 2: Interleaved balanced draw from remaining meters (weighting slightly toward major meters)
    ptrs = {m: 0 for m in remaining_meters}
    while sel_bayts < max_bayts and remaining_meters:
        progressed = False
        for m in list(remaining_meters):
            plist = by_meter[m]
            if ptrs[m] >= len(plist):
                remaining_meters.remove(m)
                continue
            p = plist[ptrs[m]]
            ptrs[m] += 1
            if sel_bayts + len(p["bayts"]) <= max_bayts:
                selected.append(p)
                sel_bayts += len(p["bayts"])
                progressed = True
            if sel_bayts >= max_bayts:
                break
        if not progressed:
            break

    rng.shuffle(selected)
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-bayts", type=int, default=110000)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--eval-audit-sample", type=int, default=5000)
    args = parser.parse_args()

    t0 = time.time()
    in_path = M1_DIR / "poetry" / "ashaar_clean_labeled.jsonl.gz"
    model_path = str(MODEL_DIR / "model.onnx")

    print(f"[diacritize] Selecting up to {args.max_bayts:,} stratified bayts from {in_path.name}...", flush=True)
    selected_poems = select_stratified_poems(in_path, args.max_bayts)
    tot_sel_bayts = sum(len(p["bayts"]) for p in selected_poems)
    print(f"[diacritize] Selected {len(selected_poems):,} poems ({tot_sel_bayts:,} bayts) across 16 meters.", flush=True)

    # Chunk poems into batches of ~400 bayts each for smooth streaming progress
    chunks = []
    cur_chunk, cur_b = [], 0
    for p in selected_poems:
        cur_chunk.append(p)
        cur_b += len(p["bayts"])
        if cur_b >= 400:
            chunks.append(cur_chunk)
            cur_chunk, cur_b = [], 0
    if cur_chunk:
        chunks.append(cur_chunk)

    guard = LeakageGuard()
    tok_hybrid = Tokenizer.from_file(str(M0_DIR / "tokenizer" / "tokenizer-shair-hybrid-36k.json"))
    tok_v2 = Tokenizer.from_file(str(ROOT / "chat-app" / "model" / "tokenizer.json"))

    out_poems_path = M1_DIR / "poetry" / "verified_poems_gold.jsonl.gz"
    out_bayts_path = M1_DIR / "poetry" / "verified_bayts_flat.jsonl.gz"
    f_poems = gzip.open(out_poems_path, "wt", encoding="utf-8")
    f_bayts = gzip.open(out_bayts_path, "wt", encoding="utf-8")

    stats = Counter()
    meter_tested = Counter()
    meter_passed = Counter()
    meter_blocked_ood = Counter()
    flips_counter = Counter()
    rawi_counter = Counter()
    blocked_reasons = Counter()

    seen_bayt_hashes = set()
    eval_audit_pool = []

    tot_words = 0
    tot_h36k_tokens = 0
    tot_v2_tokens = 0
    bf_hybrid = 0
    processed_bayts = 0

    print(f"[diacritize] Running {len(chunks)} chunks on {args.workers} CPU workers (FP32 model.onnx)...", flush=True)
    t_proc = time.time()
    with mp.Pool(args.workers, initializer=_init_worker, initargs=(model_path,)) as pool:
        for ci, res_poems in enumerate(pool.imap_unordered(_process_chunk, chunks), 1):
            for p in res_poems:
                meter = p["meter"]
                valid_bayts_in_poem = []
                for b in p["results"]:
                    processed_bayts += 1
                    stats["bayts_processed"] += 1
                    meter_tested[meter] += 1
                    if not b["valid"]:
                        stats["bayts_failed_arud"] += 1
                        continue

                    # Post-diacritization ArudBench-OOD LeakageGuard (strict [meter x rawi] + full rhymes + poet)
                    blocked, reasons = guard.is_training_sample_blocked(
                        poet=p["poet"],
                        meter=b["meter"],
                        rawi=b["rawi"],
                        haraka=None,  # Strictest isolation: block entire [meter x rawi] pair across all harakas
                        sadr=b["sadr"],
                        ajuz=b["ajuz"],
                    )
                    if not blocked and b["rawi"] in ("ظ", "ض"):
                        blocked, reasons = True, [f"heldout_full_rhyme:{b['rawi']}"]
                    if blocked:
                        stats["bayts_blocked_ood_post"] += 1
                        meter_blocked_ood[meter] += 1
                        for r in reasons:
                            blocked_reasons[r.split(":")[0]] += 1
                        continue

                    # Exact verse deduplication (normalized stripped)
                    b_sig = normalize_for_dedup(b["sadr"]) + "|" + normalize_for_dedup(b["ajuz"])
                    bh = hashlib.md5(b_sig.encode("utf-8")).digest()
                    if bh in seen_bayt_hashes:
                        stats["bayts_dup_dropped"] += 1
                        continue
                    seen_bayt_hashes.add(bh)

                    stats["bayts_verified_kept"] += 1
                    meter_passed[meter] += 1
                    flips_counter[b["flips"]] += 1
                    if b["rawi"]:
                        rawi_counter[b["rawi"]] += 1
                    valid_bayts_in_poem.append(b)

                    # Write flat bayt record
                    flat_rec = {
                        "sadr": b["sadr"],
                        "ajuz": b["ajuz"],
                        "meter": b["meter"],
                        "rawi": b["rawi"],
                        "haraka": b["haraka"],
                        "poet": p["poet"],
                        "era": p["era"],
                        "theme": p["theme"],
                        "flips": b["flips"],
                    }
                    f_bayts.write(json.dumps(flat_rec, ensure_ascii=False) + "\n")

                    # Reservoir sample for independent verifier_eval cross-audit
                    if len(eval_audit_pool) < args.eval_audit_sample:
                        eval_audit_pool.append((b["sadr"], b["ajuz"], b["meter"], b["rawi"], b["haraka"]))
                    else:
                        j = random.randint(0, stats["bayts_verified_kept"] - 1)
                        if j < args.eval_audit_sample:
                            eval_audit_pool[j] = (b["sadr"], b["ajuz"], b["meter"], b["rawi"], b["haraka"])

                if len(valid_bayts_in_poem) >= 2:
                    pass_ratio = len(valid_bayts_in_poem) / max(1, p["total_bayts"])
                    # Determine dominant rawi
                    dom_rawi = Counter(x["rawi"] for x in valid_bayts_in_poem if x["rawi"]).most_common(1)
                    rawi_str = dom_rawi[0][0] if dom_rawi else ""
                    lines = [f"<|sadr|> {x['sadr']} <|ajuz|> {x['ajuz']}" for x in valid_bayts_in_poem]
                    header = f"<|bahr:{meter}|>" + (f" <|rawi:{rawi_str}|>" if rawi_str else "")
                    formatted_text = header + "\n" + "\n".join(lines)

                    tier = "gold_poem" if pass_ratio >= 0.70 else "verified_excerpt"
                    poem_rec = {
                        "source": "ashaar_verified",
                        "tier": tier,
                        "poet": p["poet"],
                        "era": p["era"],
                        "title": p["title"],
                        "theme": p["theme"],
                        "meter": meter,
                        "rawi": rawi_str,
                        "total_bayts_orig": p["total_bayts"],
                        "verified_bayts": len(valid_bayts_in_poem),
                        "pass_ratio": round(pass_ratio, 4),
                        "text": formatted_text,
                    }
                    f_poems.write(json.dumps(poem_rec, ensure_ascii=False) + "\n")
                    stats["poems_saved"] += 1
                    if tier == "gold_poem":
                        stats["gold_poems_ge70pct"] += 1
                        stats["gold_poem_bayts"] += len(valid_bayts_in_poem)

                    # Exact tokenization stats
                    w_n = sum(len(x["sadr"].split()) + len(x["ajuz"].split()) for x in valid_bayts_in_poem)
                    tot_words += w_n
                    eh = tok_hybrid.encode(formatted_text)
                    ev2 = tok_v2.encode(formatted_text)
                    tot_h36k_tokens += len(eh.ids)
                    tot_v2_tokens += len(ev2.ids)
                    for tstr in eh.tokens:
                        if tstr.startswith("<0x"):
                            bf_hybrid += 1

            if ci % 25 == 0 or ci == len(chunks):
                dt = time.time() - t_proc
                rate = processed_bayts / max(0.1, dt)
                pr = 100.0 * stats["bayts_verified_kept"] / max(1, stats["bayts_processed"])
                print(
                    f"  [chunk {ci}/{len(chunks)}] bayts={processed_bayts:,} "
                    f"kept={stats['bayts_verified_kept']:,} ({pr:.1f}%) "
                    f"ood_blk={stats['bayts_blocked_ood_post']:,} "
                    f"rate={rate:.1f} bayts/s elapsed={dt:.1f}s",
                    flush=True,
                )

    f_poems.close()
    f_bayts.close()

    # Independent cross-verification with EvalArudVerifier (anti-reward-hacking gate!)
    print(f"[diacritize] Running independent EvalArudVerifier on {len(eval_audit_pool):,} sampled verified bayts...", flush=True)
    t_ev = time.time()
    v_eval = EvalArudVerifier()
    eval_pass = 0
    eval_rawi_match = 0
    eval_ood_leak = 0
    for s, a, m, rw, hk in eval_audit_pool:
        er = v_eval.evaluate_bayt(s, a, target_meter=m)
        if er.valid:
            eval_pass += 1
        if rw and er.rawi == rw:
            eval_rawi_match += 1
        blk_e, _ = guard.is_training_sample_blocked(meter=er.detected_meter or m, rawi=er.rawi, haraka=er.rawi_haraka)
        if blk_e:
            eval_ood_leak += 1

    per_meter_report = {}
    for m in sorted(meter_tested.keys(), key=lambda x: -meter_passed[x]):
        per_meter_report[m] = {
            "tested": meter_tested[m],
            "verified_kept": meter_passed[m],
            "pass_rate_pct": round(100.0 * meter_passed[m] / max(1, meter_tested[m]), 2),
            "blocked_ood_post": meter_blocked_ood[m],
        }

    report = {
        "elapsed_sec": round(time.time() - t0, 2),
        "processing_sec": round(time.time() - t_proc, 2),
        "throughput_bayts_per_sec": round(processed_bayts / max(0.1, time.time() - t_proc), 2),
        "stats": dict(stats),
        "overall_arud_pass_rate_pct": round(
            100.0 * (stats["bayts_verified_kept"] + stats["bayts_blocked_ood_post"] + stats["bayts_dup_dropped"])
            / max(1, stats["bayts_processed"]),
            2,
        ),
        "kept_rate_after_ood_dedup_pct": round(
            100.0 * stats["bayts_verified_kept"] / max(1, stats["bayts_processed"]), 2
        ),
        "disambiguation_flips_breakdown": {str(k): v for k, v in sorted(flips_counter.items())},
        "ood_post_block_reasons": dict(blocked_reasons),
        "per_meter": per_meter_report,
        "top_rawis": dict(rawi_counter.most_common(25)),
        "tokenization_verified_poems": {
            "words": tot_words,
            "hybrid_36k_tokens": tot_h36k_tokens,
            "v2_32k_tokens": tot_v2_tokens,
            "hybrid_36k_fertility_incl_tags": round(tot_h36k_tokens / max(1, tot_words), 4),
            "v2_32k_fertility_incl_tags": round(tot_v2_tokens / max(1, tot_words), 4),
            "compression_vs_v2": round(tot_v2_tokens / max(1, tot_h36k_tokens), 3),
            "byte_fallback_hybrid": bf_hybrid,
        },
        "independent_verifier_eval_audit": {
            "sampled_bayts": len(eval_audit_pool),
            "eval_pass": eval_pass,
            "eval_agreement_pct": round(100.0 * eval_pass / max(1, len(eval_audit_pool)), 2),
            "eval_rawi_agreement_pct": round(100.0 * eval_rawi_match / max(1, len(eval_audit_pool)), 2),
            "eval_detected_ood_leaks": eval_ood_leak,
            "audit_sec": round(time.time() - t_ev, 2),
        },
    }

    rep_path = M1_DIR / "audit" / "poetry_verification_report.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[diacritize] DONE in {report['elapsed_sec']}s -> {rep_path}", flush=True)
    print(json.dumps({
        "bayts_processed": stats["bayts_processed"],
        "bayts_verified_kept": stats["bayts_verified_kept"],
        "overall_arud_pass_rate_pct": report["overall_arud_pass_rate_pct"],
        "poems_saved": stats["poems_saved"],
        "gold_poems_ge70pct": stats["gold_poems_ge70pct"],
        "hybrid_36k_tokens": tot_h36k_tokens,
        "eval_agreement_pct": report["independent_verifier_eval_audit"]["eval_agreement_pct"],
        "eval_detected_ood_leaks": eval_ood_leak,
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
