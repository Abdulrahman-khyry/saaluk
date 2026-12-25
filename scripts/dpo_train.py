#!/usr/bin/env python3
"""DPO + NLL Anchor (RPO) Trainer for Sa'luk 127M (ArabicLLM).

Trains `v25_phase3_ep2` on critic-verified on-policy preference pairs (`chosen` vs `rejected`)
plus hard prosody negatives, preserving Al-Khalil v3 meter fidelity while suppressing
clunkiness, invented words, and corrupted diacritics.

Usage (Colab GPU):
    python scripts/dpo_train.py \
        --pairs /content/drive/MyDrive/arabic-model-pro/v25_dpo/dpo_pairs.jsonl \
        --out-dir /content/drive/MyDrive/arabic-model-pro/v25_dpo/v26_dpo_run1 \
        --epochs 2 --lr 1e-5 --beta 0.15 --nll-weight 0.08
"""
from __future__ import annotations

import argparse
import copy
import json
import math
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

from core.inference import METERS, RAWIS, load_tokenizer  # noqa: E402
from core.model import ArabicLLM, load_arabic_llm  # noqa: E402
from core.verifier_eval import EvalArudVerifier  # noqa: E402


def resolve_weights(drive_root: Optional[Path], model_arg: Optional[str], tok_arg: Optional[str]) -> Tuple[str, str]:
    from huggingface_hub import hf_hub_download

    model_path = model_arg
    tok_path = tok_arg
    if not model_path and drive_root and drive_root.is_dir():
        for cand in (
            drive_root / "v25/v25_phase3_ep2.pt",
            drive_root / "saaluk-weights/poetry/model.safetensors",
        ):
            if cand.is_file():
                model_path = str(cand)
                break
    if not tok_path and drive_root and drive_root.is_dir():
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


def encode_pair(tokenizer, prompt: str, completion: str, eos_id: int) -> Tuple[List[int], int]:
    p_ids = list(tokenizer.encode(prompt).ids)
    c_ids = list(tokenizer.encode(completion + "\n").ids)
    if not c_ids or c_ids[-1] != eos_id:
        c_ids.append(eos_id)
    return p_ids + c_ids, len(p_ids)


def sequence_logps(
    model: ArabicLLM,
    seqs: Sequence[Tuple[List[int], int]],
    pad_id: int,
    dev: torch.device,
    amp_dtype: torch.dtype,
    no_grad: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (sum_logp [B], mean_logp [B]) over completion tokens only."""
    max_len = max(len(ids) for ids, _ in seqs)
    B = len(seqs)
    x = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
    mask = torch.zeros((B, max_len - 1), dtype=torch.float32, device=dev)

    for i, (ids, plen) in enumerate(seqs):
        L = len(ids)
        x[i, :L] = torch.tensor(ids, dtype=torch.long, device=dev)
        # Position t predicts ids[t+1]; completion starts at ids[plen] -> predicted at t = plen - 1
        start = max(0, plen - 1)
        end = max(start, L - 1)
        mask[i, start:end] = 1.0

    ctx = torch.no_grad() if no_grad else torch.enable_grad()
    with ctx:
        with torch.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
            logits, _ = model(x[:, :-1], use_cache=False)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        targets = x[:, 1:].unsqueeze(-1)
        tok_lp = log_probs.gather(-1, targets).squeeze(-1) * mask
        sum_lp = tok_lp.sum(dim=-1)
        tok_counts = mask.sum(dim=-1).clamp_min(1.0)
        mean_lp = sum_lp / tok_counts
    return sum_lp, mean_lp


@torch.no_grad()
def evaluate_val(
    policy: ArabicLLM,
    ref_model: ArabicLLM,
    val_items: Sequence[Dict],
    tokenizer,
    eos_id: int,
    pad_id: int,
    beta: float,
    nll_weight: float,
    batch_size: int,
    dev: torch.device,
    amp_dtype: torch.dtype,
) -> Dict[str, float]:
    policy.eval()
    losses, accs, w_margins, l_margins = [], [], [], []
    for i in range(0, len(val_items), batch_size):
        chunk = val_items[i : i + batch_size]
        w_seqs = [encode_pair(tokenizer, it["prompt"], it["chosen"], eos_id) for it in chunk]
        l_seqs = [encode_pair(tokenizer, it["prompt"], it["rejected"], eos_id) for it in chunk]

        pi_w, pi_w_mean = sequence_logps(policy, w_seqs, pad_id, dev, amp_dtype, no_grad=True)
        pi_l, _ = sequence_logps(policy, l_seqs, pad_id, dev, amp_dtype, no_grad=True)
        ref_w, _ = sequence_logps(ref_model, w_seqs, pad_id, dev, amp_dtype, no_grad=True)
        ref_l, _ = sequence_logps(ref_model, l_seqs, pad_id, dev, amp_dtype, no_grad=True)

        rew_w = beta * (pi_w - ref_w)
        rew_l = beta * (pi_l - ref_l)
        dpo_loss = -F.logsigmoid(rew_w - rew_l)
        loss = dpo_loss - nll_weight * pi_w_mean

        losses.extend(loss.cpu().tolist())
        accs.extend((rew_w > rew_l).float().cpu().tolist())
        w_margins.extend(rew_w.cpu().tolist())
        l_margins.extend(rew_l.cpu().tolist())

    policy.train()
    n = max(1, len(losses))
    return {
        "val_loss": round(sum(losses) / n, 4),
        "val_reward_acc": round(100.0 * sum(accs) / n, 2),
        "val_chosen_rew": round(sum(w_margins) / n, 4),
        "val_rejected_rew": round(sum(l_margins) / n, 4),
    }


@torch.inference_mode()
def quick_raw_prosody_eval(
    model: ArabicLLM,
    tokenizer,
    verifier: EvalArudVerifier,
    combos: Sequence[Tuple[str, str]],
    eos_id: int,
    dev: torch.device,
    amp_dtype: torch.dtype,
    seed: int = 777,
) -> Dict[str, object]:
    """Single-shot raw generation eval (no search) to measure direct policy prosody + samples."""
    model.eval()
    random.seed(seed)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    valid_meter = 0
    valid_both = 0
    samples = []
    for meter, rawi in combos:
        header = f"<|bahr:{meter}|> <|rawi:{rawi}|>\n"
        ids = list(tokenizer.encode(header).ids)
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
            logits, cache = model(x, use_cache=True)
        last = logits[0, -1, :].float()
        gen_ids = []
        for _ in range(44):
            probs = F.softmax(last / 0.8, dim=-1)
            sv, idx = torch.sort(probs, descending=True)
            mask = (torch.cumsum(sv, dim=-1) - sv) > 0.92
            sv = sv.masked_fill(mask, 0.0)
            sv = sv / sv.sum().clamp_min(1e-12)
            nxt = int(idx[torch.multinomial(sv, 1)].item())
            if nxt == eos_id:
                break
            gen_ids.append(nxt)
            x_step = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
                logits, cache = model(x_step, kv_cache=cache, use_cache=True)
            last = logits[0, -1, :].float()

        line = tokenizer.decode(gen_ids, skip_special_tokens=True).split("\n", 1)[0].strip()
        ok_m = ok_b = False
        if "  " in line:
            s, a = line.split("  ", 1)
            ev = verifier.evaluate_bayt(s.strip(), a.strip(), target_meter=meter, strict_arud=True)
            ok_m = bool(ev.valid and ev.detected_meter == meter)
            ok_b = ok_m and (ev.rawi == rawi)
        valid_meter += int(ok_m)
        valid_both += int(ok_b)
        if len(samples) < 12:
            samples.append({"meter": meter, "rawi": rawi, "valid_meter": ok_m, "valid_both": ok_b, "line": line})

    n = max(1, len(combos))
    return {
        "n": len(combos),
        "raw_meter_pct": round(100.0 * valid_meter / n, 1),
        "raw_meter_rawi_pct": round(100.0 * valid_both / n, 1),
        "samples": samples,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=Path, required=True, help="JSONL with {prompt, chosen, rejected}")
    ap.add_argument("--out-dir", type=Path, required=True, help="Directory to save checkpoints & eval report")
    ap.add_argument("--drive-root", type=Path, default=Path("/content/drive/MyDrive/arabic-model-pro"))
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--tokenizer", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.2e-5)
    ap.add_argument("--beta", type=float, default=0.15)
    ap.add_argument("--nll-weight", type=float, default=0.08, help="RPO NLL anchor on chosen completion")
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ab-eval", type=int, default=40, help="Number of raw A/B test prompts before/after DPO")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        dev = torch.device("cuda")
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dev = torch.device("cpu")
        amp_dtype = torch.float32

    all_pairs = [json.loads(l) for l in args.pairs.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(args.seed)
    rng.shuffle(all_pairs)
    n_val = max(16, int(len(all_pairs) * args.val_frac))
    val_items = all_pairs[:n_val]
    train_items = all_pairs[n_val:]
    print(f"[DPO] Loaded {len(all_pairs)} pairs -> train={len(train_items)}, val={len(val_items)}", flush=True)

    model_path, tok_path = resolve_weights(args.drive_root, args.model, args.tokenizer)
    tokenizer = load_tokenizer(tok_path)
    eos_id = int(tokenizer.token_to_id("<|eos|>") or 2)
    pad_id = int(tokenizer.token_to_id("<|pad|>") or 0)

    # Load policy in fp32 (master weights for stable AdamW + autocast bf16) and frozen ref in bf16/fp16
    policy, info = load_arabic_llm(model_path, device=str(dev), dtype="fp32")
    ref_model = copy.deepcopy(policy).to(device=dev, dtype=amp_dtype)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    policy.train()
    print(f"[DPO] Loaded policy ({info.total_params/1e6:.2f}M fp32) + frozen ref ({amp_dtype}) on {dev}", flush=True)

    verifier = EvalArudVerifier()
    ab_combos = [(METERS[i % len(METERS)], RAWIS[(i * 7) % len(RAWIS)]) for i in range(args.ab_eval)]

    # Baseline metrics before DPO
    init_val = evaluate_val(
        policy, ref_model, val_items, tokenizer, eos_id, pad_id,
        args.beta, args.nll_weight, args.batch_size, dev, amp_dtype,
    )
    before_ab = quick_raw_prosody_eval(policy, tokenizer, verifier, ab_combos, eos_id, dev, amp_dtype)
    print(f"[DPO BEFORE] val={init_val} | raw_meter={before_ab['raw_meter_pct']}% | raw_both={before_ab['raw_meter_rawi_pct']}%", flush=True)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_items) / (args.batch_size * args.grad_accum))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(0.1 * total_steps))

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_val_acc = -1.0
    best_state = None
    history = []
    global_step = 0
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train_items)
        policy.train()
        optimizer.zero_grad(set_to_none=True)
        ep_losses, ep_accs = [], []
        micro = 0

        for i in range(0, len(train_items), args.batch_size):
            chunk = train_items[i : i + args.batch_size]
            w_seqs = [encode_pair(tokenizer, it["prompt"], it["chosen"], eos_id) for it in chunk]
            l_seqs = [encode_pair(tokenizer, it["prompt"], it["rejected"], eos_id) for it in chunk]

            pi_w, pi_w_mean = sequence_logps(policy, w_seqs, pad_id, dev, amp_dtype, no_grad=False)
            pi_l, _ = sequence_logps(policy, l_seqs, pad_id, dev, amp_dtype, no_grad=False)
            ref_w, _ = sequence_logps(ref_model, w_seqs, pad_id, dev, amp_dtype, no_grad=True)
            ref_l, _ = sequence_logps(ref_model, l_seqs, pad_id, dev, amp_dtype, no_grad=True)

            rew_w = args.beta * (pi_w - ref_w)
            rew_l = args.beta * (pi_l - ref_l)
            dpo_loss = -F.logsigmoid(rew_w - rew_l).mean()
            nll_loss = -pi_w_mean.mean()
            loss = (dpo_loss + args.nll_weight * nll_loss) / args.grad_accum
            loss.backward()

            ep_losses.append(float(dpo_loss.item()))
            ep_accs.append(float((rew_w > rew_l).float().mean().item()))
            micro += 1

            if micro % args.grad_accum == 0 or (i + args.batch_size) >= len(train_items):
                lr_now = get_lr(global_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

        val_m = evaluate_val(
            policy, ref_model, val_items, tokenizer, eos_id, pad_id,
            args.beta, args.nll_weight, args.batch_size, dev, amp_dtype,
        )
        ep_row = {
            "epoch": epoch,
            "train_dpo_loss": round(sum(ep_losses) / max(1, len(ep_losses)), 4),
            "train_acc": round(100.0 * sum(ep_accs) / max(1, len(ep_accs)), 2),
            **val_m,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        history.append(ep_row)
        print(f"[EPOCH {epoch}/{args.epochs}] {ep_row}", flush=True)

        if val_m["val_reward_acc"] >= best_val_acc:
            best_val_acc = val_m["val_reward_acc"]
            best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}

    if best_state is not None:
        policy.load_state_dict(best_state)
        policy.lm_head.weight = policy.emb.weight

    after_ab = quick_raw_prosody_eval(policy, tokenizer, verifier, ab_combos, eos_id, dev, amp_dtype)
    print(f"[DPO AFTER] raw_meter={after_ab['raw_meter_pct']}% | raw_both={after_ab['raw_meter_rawi_pct']}%", flush=True)

    # Save checkpoints (.pt + bf16 model.safetensors)
    pt_path = args.out_dir / "v26_dpo.pt"
    torch.save({"model": {k: v.detach().cpu() for k, v in policy.state_dict().items()}, "dpo_history": history}, pt_path)

    from safetensors.torch import save_file
    st_sd = {
        k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        for k, v in policy.state_dict().items()
        if k != "lm_head.weight"
    }
    st_path = args.out_dir / "model.safetensors"
    save_file(st_sd, str(st_path), metadata={"format": "pt", "architecture": "ArabicLLMForCausalLM", "stage": "v26_dpo"})

    report = {
        "train_pairs": len(train_items),
        "val_pairs": len(val_items),
        "hyperparams": {"epochs": args.epochs, "lr": args.lr, "beta": args.beta, "nll_weight": args.nll_weight},
        "init_val": init_val,
        "history": history,
        "ab_before": before_ab,
        "ab_after": after_ab,
    }
    (args.out_dir / "dpo_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DPO SAVED] {pt_path} & {st_path} + dpo_report.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
