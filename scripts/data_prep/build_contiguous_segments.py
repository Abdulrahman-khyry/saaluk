#!/usr/bin/env python3
"""NOTE: imports diacritize_and_verify_poetry, which needs the unshipped
verifier_train/labels modules — historical reference, not runnable as shipped
(see that file's header and scripts/README.md).

Rebuild contiguous verified-poetry segments (gap-aware) for M2 mix.

The original diacritize run glued surviving bayts together in
verified_poems_gold.jsonl.gz even when failed/OOD/dup bayts sat between
them. This reruns the same selection (seed 42, max 1.6M bayts) and the
same diacritize+verify+leakage+dedup pipeline, but preserves each bayt's
original index so only truly contiguous runs become poem segments.
Single surviving bayts go to a separate tagged file.

Outputs:
  poetry/verified_segments.jsonl.gz        segments of >=2 contiguous bayts
  poetry/verified_single_bayts.jsonl.gz    isolated bayts (tagged)
  audit/contiguous_segments_report.json
"""
from __future__ import annotations

import gzip
import hashlib
import json
import multiprocessing as mp
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import diacritize_and_verify_poetry as dv

M1_DIR = dv.M1_DIR


def process_chunk(poems_chunk):
    """Same as dv._process_chunk but keeps original bayt index."""
    flat_items = []
    for pi, p in enumerate(poems_chunk):
        meter = p["meter"]
        for bi, (s, a) in enumerate(p["bayts"]):
            sb = dv.strip_marks(s)
            ab = dv.strip_marks(a)
            full = sb + "\n" + ab
            if 10 <= len(full) <= 250 and len(sb) >= 5 and len(ab) >= 5:
                flat_items.append((pi, bi, meter, sb, ab, full))
    if not flat_items:
        return []
    order = sorted(range(len(flat_items)), key=lambda i: len(flat_items[i][5]))
    bs = 64
    results_per_poem = defaultdict(list)
    for start in range(0, len(order), bs):
        sub = order[start:start + bs]
        max_len = max(len(flat_items[i][5]) for i in sub)
        arr = np.full((len(sub), max_len), dv._W_PAD, dtype=np.int64)
        for row, idx in enumerate(sub):
            txt = flat_items[idx][5]
            for ci, ch in enumerate(txt):
                arr[row, ci] = dv._W_CHAR2ID.get(ch, dv._W_UNK)
        logits = dv._W_SESS.run(None, {"input_ids": arr})[0]
        for row, idx in enumerate(sub):
            pi, bi, meter, sb, ab, _ = flat_items[idx]
            lg = logits[row]
            ok_s, ps, fs = dv._disambiguate_hemistich(sb, lg[:len(sb)], meter)
            if not ok_s:
                results_per_poem[pi].append((bi, {"valid": False, "idx": bi}))
                continue
            ok_a, pa, fa = dv._disambiguate_hemistich(
                ab, lg[len(sb) + 1:len(sb) + 1 + len(ab)], meter)
            if not ok_a:
                results_per_poem[pi].append((bi, {"valid": False, "idx": bi}))
                continue
            vres = dv._W_VTRAIN.verify_bayt(ps, pa, target_meter=meter)
            results_per_poem[pi].append((bi, {
                "valid": vres.valid, "idx": bi, "sadr": ps, "ajuz": pa,
                "meter": vres.detected_meter or meter, "rawi": vres.rawi,
                "haraka": vres.rawi_haraka, "flips": max(fs, fa),
            }))
    out = []
    for pi, p in enumerate(poems_chunk):
        b_list = sorted(results_per_poem.get(pi, []), key=lambda x: x[0])
        out.append({
            "poet": p["poet"], "era": p["era"], "title": p["title"],
            "theme": p["theme"], "meter": p["meter"],
            "total_bayts": len(p["bayts"]),
            "results": [x[1] for x in b_list],
        })
    return out


def main():
    t0 = time.time()
    in_path = M1_DIR / "poetry" / "ashaar_clean_labeled.jsonl.gz"
    selected = dv.select_stratified_poems(in_path, 1_600_000)
    tot = sum(len(p["bayts"]) for p in selected)
    print(f"selected {len(selected):,} poems, {tot:,} bayts", flush=True)

    chunks, cur, cur_b = [], [], 0
    for p in selected:
        cur.append(p)
        cur_b += len(p["bayts"])
        if cur_b >= 400:
            chunks.append(cur)
            cur, cur_b = [], 0
    if cur:
        chunks.append(cur)

    guard = dv.LeakageGuard()
    stats = Counter()
    seg_len_hist = Counter()
    meter_seg_bayts = Counter()
    seen = set()

    seg_path = M1_DIR / "poetry" / "verified_segments.jsonl.gz"
    single_path = M1_DIR / "poetry" / "verified_single_bayts.jsonl.gz"
    f_seg = gzip.open(seg_path, "wt", encoding="utf-8")
    f_single = gzip.open(single_path, "wt", encoding="utf-8")

    model_path = str(dv.MODEL_DIR / "model.onnx")
    with mp.Pool(3, initializer=dv._init_worker, initargs=(model_path,)) as pool:
        for ci, res_poems in enumerate(pool.imap_unordered(process_chunk, chunks), 1):
            for p in res_poems:
                kept = []  # (idx, bayt) surviving, in original order
                for b in p["results"]:
                    stats["bayts_processed"] += 1
                    if not b["valid"]:
                        stats["bayts_failed_arud"] += 1
                        continue
                    blocked, _ = guard.is_training_sample_blocked(
                        poet=p["poet"], meter=b["meter"], rawi=b["rawi"],
                        haraka=None, sadr=b["sadr"], ajuz=b["ajuz"])
                    if not blocked and b["rawi"] in ("ظ", "ض"):
                        blocked = True
                    if blocked:
                        stats["bayts_blocked_ood"] += 1
                        continue
                    sig = dv.normalize_for_dedup(b["sadr"]) + "|" + dv.normalize_for_dedup(b["ajuz"])
                    bh = hashlib.md5(sig.encode("utf-8")).digest()
                    if bh in seen:
                        stats["bayts_dup_dropped"] += 1
                        continue
                    seen.add(bh)
                    stats["bayts_kept"] += 1
                    kept.append(b)

                # split kept bayts into contiguous runs by original index
                runs = []
                for b in kept:
                    if runs and b["idx"] == runs[-1][-1]["idx"] + 1:
                        runs[-1].append(b)
                    else:
                        runs.append([b])
                for run in runs:
                    if len(run) == 1:
                        b = run[0]
                        stats["single_bayts"] += 1
                        f_single.write(json.dumps({
                            "source": "ashaar_verified_single", "tier": "single_bayt",
                            "poet": p["poet"], "era": p["era"], "title": p["title"],
                            "theme": p["theme"], "meter": p["meter"],
                            "rawi": b["rawi"], "haraka": b["haraka"],
                            "orig_idx": b["idx"], "total_bayts_orig": p["total_bayts"],
                            "sadr": b["sadr"], "ajuz": b["ajuz"],
                        }, ensure_ascii=False) + "\n")
                        continue
                    seg_len_hist[min(len(run), 20)] += 1
                    stats["segments"] += 1
                    stats["segment_bayts"] += len(run)
                    meter_seg_bayts[p["meter"]] += len(run)
                    if len(run) >= 3:
                        stats["segments_ge3"] += 1
                        stats["segment_bayts_ge3"] += len(run)
                    dom = Counter(x["rawi"] for x in run if x["rawi"]).most_common(1)
                    rawi_str = dom[0][0] if dom else ""
                    header = f"<|bahr:{p['meter']}|>" + (f" <|rawi:{rawi_str}|>" if rawi_str else "")
                    text = header + "\n" + "\n".join(
                        f"<|sadr|> {x['sadr']} <|ajuz|> {x['ajuz']}" for x in run)
                    pass_ratio = len(kept) / max(1, p["total_bayts"])
                    f_seg.write(json.dumps({
                        "source": "ashaar_verified_segment",
                        "tier": "gold_poem" if pass_ratio >= 0.70 else "verified_excerpt",
                        "poet": p["poet"], "era": p["era"], "title": p["title"],
                        "theme": p["theme"], "meter": p["meter"], "rawi": rawi_str,
                        "total_bayts_orig": p["total_bayts"],
                        "verified_bayts": len(run),
                        "segment_start_idx": run[0]["idx"],
                        "segment_end_idx": run[-1]["idx"],
                        "poem_pass_ratio": round(pass_ratio, 4),
                        "text": text,
                    }, ensure_ascii=False) + "\n")
            if ci % 200 == 0 or ci == len(chunks):
                print(f"[{ci}/{len(chunks)}] kept={stats['bayts_kept']:,} "
                      f"segments={stats['segments']:,} singles={stats['single_bayts']:,} "
                      f"elapsed={time.time()-t0:.0f}s", flush=True)
    f_seg.close()
    f_single.close()

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "stats": dict(stats),
        "segment_length_hist_capped20": {str(k): seg_len_hist[k] for k in sorted(seg_len_hist)},
        "segment_bayts_by_meter": dict(meter_seg_bayts.most_common()),
        "note": "Contiguous runs only; failed/OOD/dup bayts break segments. "
                "Singles separated. Same selection seed/pipeline as verified_poems_gold.",
    }
    (M1_DIR / "audit" / "contiguous_segments_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
