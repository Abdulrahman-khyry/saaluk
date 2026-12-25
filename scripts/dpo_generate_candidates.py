#!/usr/bin/env python3
"""A100-optimized on-policy candidate generator for Sa'luk DPO (Al-Khalil v3 verified).

Optimizations vs. standard interactive inference:
  1. Pure-GPU KV-cached generation loop with ZERO per-step CPU tokenizer.decode() calls.
  2. Single Rust-parallel tokenizer.decode_batch() after generation finishes.
  3. High batch size (default 256 on A100 / 128 on L4 / 64 on T4) in native bf16/fp16 + TF32.
  4. Batched teacher-forced log-probability scoring for all verified candidates at once.
  5. Strict Al-Khalil v3 verification (arud/darb rules, orthography, pronoun-ha, tasri')
     plus capture of 1-2 near-miss broken hard negatives per request.

Usage (Colab A100):
    python scripts/dpo_generate_candidates.py \
        --out /content/drive/MyDrive/arabic-model-pro/v25_dpo/dpo_candidates.jsonl \
        --n-requests 500 --target-cands 5 --batch 256
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from core.fluency import ArabicFluencyAuditor  # noqa: E402
from core.inference import DIAC, METERS, RAWIS, load_tokenizer  # noqa: E402
from core.model import ArabicLLM, load_arabic_llm  # noqa: E402
from core.verifier_eval import EvalArudVerifier  # noqa: E402


def _words_ok(text: str) -> bool:
    return len(text.split()) >= 2


def _split_ok(sadr: str, ajuz: str) -> bool:
    sw, aw = sadr.split(), ajuz.split()
    if not sw or not aw:
        return False
    last, first = DIAC.sub("", sw[-1]), DIAC.sub("", aw[0])
    return not (last in ("ال", "وال", "فال", "بال", "كال", "لل", "ولل", "فلل", "و", "ف", "ب", "ل", "ك") or len(last) == 1 or len(first) == 1)


@torch.inference_mode()
def turbo_gen_batch(
    model: ArabicLLM,
    prompt_ids: Sequence[int],
    batch: int,
    max_new: int,
    temperature: float,
    top_p: float,
    eos_id: int,
    newline_ids: Optional[torch.Tensor],
    amp_dtype: torch.dtype,
    dev: torch.device,
) -> List[List[int]]:
    """Pure-GPU KV-cached batched sampling — ZERO CPU decode calls inside the token loop."""
    x = torch.tensor([list(prompt_ids)], dtype=torch.long, device=dev)
    with torch.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
        logits, cache = model(x, use_cache=True)
    last_logits = logits[0, -1, :].float()
    del logits

    # Prefill expansion: replicate KV cache to `batch` rows
    if cache is not None:
        cache = [
            (
                k.expand(batch, -1, -1, -1).contiguous(),
                v.expand(batch, -1, -1, -1).contiguous(),
            )
            for (k, v) in cache
        ]

    # Sample first token for all `batch` sequences from the shared prompt distribution
    probs = F.softmax(last_logits / temperature, dim=-1)
    sv, idx = torch.sort(probs, descending=True)
    mask = (torch.cumsum(sv, dim=-1) - sv) > top_p
    sv = sv.masked_fill(mask, 0.0)
    sv = sv / sv.sum().clamp_min(1e-12)
    nxt = idx.gather(0, torch.multinomial(sv, batch, replacement=True))  # [batch]

    out = torch.full((batch, max_new), eos_id, dtype=torch.long, device=dev)
    done = torch.zeros(batch, dtype=torch.bool, device=dev)

    for step in range(max_new):
        active_nxt = torch.where(done, torch.full_like(nxt, eos_id), nxt)
        out[:, step] = active_nxt
        done = done | (active_nxt == eos_id)
        if newline_ids is not None:
            done = done | torch.isin(active_nxt, newline_ids)
        if bool(done.all()) or step == max_new - 1:
            break

        x_step = active_nxt.unsqueeze(1)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
            logits, cache = model(x_step, kv_cache=cache, use_cache=True)
        step_logits = logits[:, -1, :].float()
        del logits

        probs = F.softmax(step_logits / temperature, dim=-1)
        sv, idx = torch.sort(probs, descending=True, dim=-1)
        mask = (torch.cumsum(sv, dim=-1) - sv) > top_p
        sv = sv.masked_fill(mask, 0.0)
        sv = sv / sv.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        nxt = idx.gather(1, torch.multinomial(sv, 1)).squeeze(1)

    return out.cpu().tolist()


@torch.inference_mode()
def batched_bayt_logprobs(
    model: ArabicLLM,
    tokenizer,
    header: str,
    bayts: Sequence[str],
    pad_id: int,
    amp_dtype: torch.dtype,
    dev: torch.device,
) -> List[float]:
    """Compute teacher-forced mean token log-probability for all bayts in ONE GPU forward pass."""
    if not bayts:
        return []
    plen = len(tokenizer.encode(header).ids)
    seqs = [tokenizer.encode(header + b).ids for b in bayts]
    max_len = max(len(s) for s in seqs)
    x = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=dev)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)

    with torch.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
        logits, _ = model(x, use_cache=False)
    lp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)

    scores: List[float] = []
    for i, s in enumerate(seqs):
        L = len(s)
        if L <= plen:
            scores.append(-99.0)
            continue
        tgt = torch.tensor(s[plen:], dtype=torch.long, device=dev)
        tok_lp = lp[i, plen - 1 : L - 1, :].gather(1, tgt.unsqueeze(1)).squeeze(1)
        scores.append(round(float(tok_lp.mean().item()), 4))
    return scores


def resolve_weights(drive_root: Optional[Path]) -> Tuple[str, str]:
    from huggingface_hub import hf_hub_download

    model_path = None
    tok_path = None
    if drive_root and drive_root.is_dir():
        for cand in (
            drive_root / "saaluk-weights/poetry/model.safetensors",
            drive_root / "v25/v25_phase3_ep2.pt",
        ):
            if cand.is_file():
                model_path = str(cand)
                break
        for cand in (
            drive_root / "saaluk-weights/poetry/tokenizer.json",
            drive_root / "v25/tokenizer-shair-hybrid-36k.json",
        ):
            if cand.is_file():
                tok_path = str(cand)
                break
    if not model_path:
        model_path = hf_hub_download("alucardx2010/saaluk", "poetry/model.safetensors")
    if not tok_path:
        tok_path = hf_hub_download("alucardx2010/saaluk", "poetry/tokenizer.json")
    return model_path, tok_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="Output JSONL path (resumes if exists)")
    ap.add_argument("--drive-root", type=Path, default=Path("/content/drive/MyDrive/arabic-model-pro"))
    ap.add_argument("--n-requests", type=int, default=500, help="Number of (meter, rawi) requests")
    ap.add_argument("--target-cands", type=int, default=5, help="Target Khalil-verified candidates per request")
    ap.add_argument("--batch", type=int, default=0, help="GPU batch size (0 = auto: 256 on A100, 128 on L4, 64 on T4)")
    ap.add_argument("--temperature", type=float, default=0.88)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        gpu_name = torch.cuda.get_device_name(0)
        dev = torch.device("cuda")
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if args.batch <= 0:
            if "A100" in gpu_name or "H100" in gpu_name:
                batch = 256
            elif "L4" in gpu_name:
                batch = 128
            else:
                batch = 64
        else:
            batch = args.batch
    else:
        gpu_name = "CPU"
        dev = torch.device("cpu")
        amp_dtype = torch.float32
        batch = args.batch if args.batch > 0 else 16

    print(f"[TURBO] GPU={gpu_name} | dtype={amp_dtype} | batch={batch} | requests={args.n_requests} | target_cands={args.target_cands}", flush=True)

    model_path, tok_path = resolve_weights(args.drive_root)
    print(f"[TURBO] Model={model_path}\n[TURBO] Tokenizer={tok_path}", flush=True)

    tokenizer = load_tokenizer(tok_path)
    eos_id = int(tokenizer.token_to_id("<|eos|>") or 2)
    pad_id = int(tokenizer.token_to_id("<|pad|>") or 0)
    # Pre-identify token IDs containing '\n' for early GPU stop
    nl_list = [tid for tid in range(tokenizer.get_vocab_size()) if "\n" in (tokenizer.id_to_token(tid) or "")]
    newline_ids = torch.tensor(nl_list, dtype=torch.long, device=dev) if nl_list else None

    model, info = load_arabic_llm(model_path, device=str(dev), dtype="auto")
    verifier = EvalArudVerifier()
    fluency = ArabicFluencyAuditor()
    print(f"[TURBO] Ready ({info.total_params/1e6:.2f}M params on {info.device} {info.runtime_dtype})", flush=True)

    # Balanced plan across all 10 meters x 12 rawis = 120 unique pairs
    rng = random.Random(args.seed)
    all_pairs = [(m, r) for m in METERS for r in RAWIS]
    plan: List[Tuple[str, str]] = []
    while len(plan) < args.n_requests:
        shuffled = list(all_pairs)
        rng.shuffle(shuffled)
        plan.extend(shuffled)
    plan = plan[: args.n_requests]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done_ids = set()
    total_verified = 0
    total_broken = 0
    reqs_with_pairs = 0
    if args.out.is_file():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                done_ids.add(rec["req_id"])
                total_verified += rec.get("verified_count", 0)
                total_broken += len(rec.get("broken_hard_negatives", []))
                if rec.get("verified_count", 0) >= 2:
                    reqs_with_pairs += 1
            except Exception:
                pass
    print(f"[TURBO] Output={args.out} | Resuming from {len(done_ids)}/{args.n_requests} (verified={total_verified})", flush=True)

    t0 = time.perf_counter()
    newly_done = 0

    with open(args.out, "a", encoding="utf-8") as fout:
        for req_id, (meter, rawi) in enumerate(plan):
            if req_id in done_ids:
                continue

            seed = 10_000 + req_id
            random.seed(seed)
            torch.manual_seed(seed)
            if dev.type == "cuda":
                torch.cuda.manual_seed_all(seed)

            header = f"<|bahr:{meter}|> <|rawi:{rawi}|>\n"
            pids = tokenizer.encode(header).ids

            # Phase 1: Pure-GPU sadr sampling + Rust decode_batch -> collect up to 6 Khalil-valid sadrs
            good_sadrs: List[str] = []
            seen_sadrs: set[str] = set()
            sadr_loops = 2 if batch >= 128 else 4
            for _ in range(sadr_loops):
                if len(good_sadrs) >= 6:
                    break
                tok_rows = turbo_gen_batch(
                    model, pids, batch=batch, max_new=22,
                    temperature=args.temperature, top_p=args.top_p,
                    eos_id=eos_id, newline_ids=newline_ids,
                    amp_dtype=amp_dtype, dev=dev,
                )
                decoded_rows = tokenizer.decode_batch(tok_rows, skip_special_tokens=True)
                for txt in decoded_rows:
                    if "  " not in txt:
                        continue
                    sadr = txt.split("  ", 1)[0].split("\n", 1)[0].strip()
                    if sadr in seen_sadrs or not _words_ok(sadr):
                        continue
                    if fluency.audit_hemistich(sadr, is_ajuz=False)[0]:
                        continue
                    if verifier.is_valid_sadr(sadr, meter, allow_tasri=True, strict_arud=True):
                        seen_sadrs.add(sadr)
                        good_sadrs.append(sadr)
                        if len(good_sadrs) >= 6:
                            break

            # Phase 2: Pure-GPU ajuz branching + Rust decode_batch -> strict Al-Khalil v3 verification
            verified_cands: List[Dict] = []
            seen_bayts: set[str] = set()
            broken_cands: List[Dict] = []
            seen_broken: set[str] = set()
            ajuz_loops = 1 if batch >= 128 else 2

            for sadr in good_sadrs:
                if len(verified_cands) >= args.target_cands:
                    break
                prefix_ids = tokenizer.encode(f"{header}{sadr}  ").ids
                for _ in range(ajuz_loops):
                    if len(verified_cands) >= args.target_cands:
                        break
                    tok_rows = turbo_gen_batch(
                        model, prefix_ids, batch=batch, max_new=22,
                        temperature=args.temperature, top_p=args.top_p,
                        eos_id=eos_id, newline_ids=newline_ids,
                        amp_dtype=amp_dtype, dev=dev,
                    )
                    decoded_rows = tokenizer.decode_batch(tok_rows, skip_special_tokens=True)
                    for raw_aj in decoded_rows:
                        ajuz = raw_aj.split("\n", 1)[0].split("  ", 1)[0].strip()
                        if len(ajuz.split()) < 2 or "<|" in ajuz or ajuz == sadr:
                            continue
                        if not _words_ok(ajuz) or not _split_ok(sadr, ajuz):
                            continue
                        bayt = f"{sadr}  {ajuz}"
                        if bayt in seen_bayts or bayt in seen_broken:
                            continue

                        ev = verifier.evaluate_bayt(
                            sadr, ajuz, target_meter=meter, strict_arud=True, allow_tasri=True, allow_rare_zihafat=False
                        )
                        if ev.valid and ev.detected_meter == meter and ev.rawi == rawi:
                            fl = fluency.audit_bayt(sadr, ajuz)
                            if fl.ok:
                                seen_bayts.add(bayt)
                                verified_cands.append({
                                    "bayt": bayt,
                                    "sadr": sadr,
                                    "ajuz": ajuz,
                                    "variant": ev.variant,
                                    "arud": ev.arud_tafila,
                                    "darb": ev.darb_tafila,
                                    "darb_class": ev.darb_class,
                                    "tasri": ev.is_tasri,
                                    "haraka": ev.rawi_haraka,
                                    "ridf": ev.ridf,
                                    "nahw_score": fl.score,
                                    "nahw_warnings": fl.soft_warnings,
                                })
                                if len(verified_cands) >= args.target_cands:
                                    break
                            elif len(broken_cands) < 2:
                                seen_broken.add(bayt)
                                broken_cands.append({
                                    "bayt": bayt,
                                    "min_edit_distance": 0,
                                    "notes": "nahw_or_diacritic_error",
                                    "nahw_errors": fl.hard_errors,
                                })
                        elif len(broken_cands) < 2 and ev.rawi == rawi and 1 <= ev.min_edit_distance <= 2:
                            seen_broken.add(bayt)
                            broken_cands.append({
                                "bayt": bayt,
                                "min_edit_distance": ev.min_edit_distance,
                                "notes": ev.notes,
                            })

            # Phase 3: Single batched GPU forward pass for all verified candidates' log-probabilities
            if verified_cands:
                lps = batched_bayt_logprobs(
                    model, tokenizer, header, [c["bayt"] for c in verified_cands],
                    pad_id=pad_id, amp_dtype=amp_dtype, dev=dev,
                )
                for c, lp in zip(verified_cands, lps):
                    c["logprob"] = lp

            rec = {
                "req_id": req_id,
                "meter": meter,
                "rawi": rawi,
                "seed": seed,
                "verified_count": len(verified_cands),
                "verified": verified_cands,
                "broken_hard_negatives": broken_cands,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

            total_verified += len(verified_cands)
            total_broken += len(broken_cands)
            if len(verified_cands) >= 2:
                reqs_with_pairs += 1
            newly_done += 1

            done_n = req_id + 1
            if done_n % 20 == 0 or done_n == args.n_requests:
                elapsed = time.perf_counter() - t0
                rate = newly_done / max(elapsed, 1e-3)
                rem = sum(1 for i in range(done_n, args.n_requests) if i not in done_ids)
                eta = rem / max(rate, 1e-6)
                print(
                    f"[{done_n:3d}/{args.n_requests}] verified={total_verified} | pairable={reqs_with_pairs} | "
                    f"hard_negs={total_broken} | {rate:.2f} req/s | elapsed={elapsed:.1f}s | ETA={eta:.0f}s",
                    flush=True,
                )

    elapsed_all = time.perf_counter() - t0
    print(
        f"\n[TURBO DONE] {total_verified} Khalil-verified verses ({reqs_with_pairs}/{args.n_requests} pairable requests, "
        f"{total_broken} hard negatives) in {elapsed_all:.1f}s -> {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
