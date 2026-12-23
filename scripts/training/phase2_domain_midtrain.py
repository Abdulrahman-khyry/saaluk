#!/usr/bin/env python3
"""v2.5 Phase 2 — two shuffled rounds over the m2 domain mix.

Sanitized reference of the approved Phase-2 script (private Colab paths removed,
private model importer replaced by ``model_utils``).  Starts from
``v25_phase1_500m.pt`` and consumes a streamed memmap of tokenized m2 sequences
(``m2_mix_train_h36k.bin``; target mix 67.8M tokens) for two rounds.  Round 1 and
Round 2 use independent global sequence shuffles (seeds 42 and 1337).

Dual validation:
  * ``val_h36k.bin`` — general Phase-1 validation stream.
  * 512 held-out m2 sequences (leak-free evaluation slice), evaluated every gate.

The script's own arithmetic gives 512 optimizer steps for two rounds; the
released ``v25_phase2_r2_end.pt`` checkpoint records ``step=514``.  The small
difference is kept as a provenance note and is not "corrected" here; no
confirmed cause is recorded and the checkpoint step is authoritative.
The run used an A100 and took 1,640 seconds.  Recorded gate losses
(general / m2): STEP0 3.6051/2.6898, r1_end 3.6464/2.5396,
r2_half 3.6525/2.5181, r2_end 3.6538/2.5088 (checkpoint metadata:
``val_loss=3.653783``, ``m2_val_loss=2.508793``).  The r1_half gate is
not recorded.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# Release-package bootstrap: model_utils sits next to this script.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_utils import load_model_and_state

VOCAB_SIZE = 36864


def env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        print(torch.cuda.get_device_name(0), flush=True)
        assert "G4" not in torch.cuda.get_device_name(0)

    workdir = env_path("ARABIC_MODEL_WORKDIR", Path("workdir/arabic-model-pro"))
    out_dir = env_path("ARABIC_V25_OUT", workdir / "v25")
    out_dir.mkdir(parents=True, exist_ok=True)
    start_ckpt = env_path(
        "ARABIC_PHASE2_START_CKPT", out_dir / "v25_phase1_500m.pt"
    )
    train_path = env_path(
        "ARABIC_PHASE2_TRAIN_BIN", workdir / "m2_mix_train_h36k.bin"
    )
    val_path = env_path(
        "ARABIC_PHASE2_VAL_BIN",
        workdir / "one-billion-mix" / "tokenized_h36k_1b" / "val_h36k.bin",
    )

    print("checkpoint", start_ckpt, flush=True)
    model, _ = load_model_and_state(start_ckpt, vocab_size=VOCAB_SIZE)
    model = model.to(dev)
    model.train()
    print("params", sum(p.numel() for p in model.parameters()), flush=True)

    train = np.memmap(train_path, dtype=np.uint16, mode="r")
    val = np.memmap(val_path, dtype=np.uint16, mode="r")
    print("mix tokens", len(train), "val", len(val), flush=True)

    seq, micro, accum = 1024, 16, 16
    seqs_per_step = micro * accum
    total_seqs = len(train) // seq

    # Stratified leak-free m2 validation holdout (512 seqs ~0.52M tokens, <0.8% of m2).
    val_m2_seqs = 512
    all_idx = np.random.default_rng(0).permutation(total_seqs)
    m2_val_idx = all_idx[:val_m2_seqs]
    train_idx_base = all_idx[val_m2_seqs:]

    steps_per_round = len(train_idx_base) // seqs_per_step
    usable_seqs = steps_per_round * seqs_per_step
    steps = steps_per_round * 2

    # Independent global sequence shuffles for Round 1 and Round 2.
    round1_order = np.random.default_rng(42).permutation(train_idx_base)[:usable_seqs]
    round2_order = np.random.default_rng(1337).permutation(train_idx_base)[:usable_seqs]
    print(
        f"steps_per_round {steps_per_round} total_steps {steps} "
        f"m2_val_seqs {val_m2_seqs}",
        flush=True,
    )

    peak, floor, warm = 5e-5, 5e-6, max(30, int(steps * 0.06))
    opt = torch.optim.AdamW(
        model.parameters(), lr=peak, betas=(0.9, 0.95), weight_decay=0.0, fused=True
    )

    def lr_at(step: int) -> float:
        if step < warm:
            return floor + (peak - floor) * (step + 1) / warm
        t = (step - warm) / max(1, steps - warm)
        return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * t))

    @torch.no_grad()
    def evaluate_general() -> float:
        was_training = model.training
        model.eval()
        losses = []
        for i in range(64):
            off = (i * seq * 8) % (len(val) - seq * 8 - 1)
            x = np.array(val[off : off + seq * 8]).reshape(8, seq).astype(np.int64)
            xb = torch.tensor(x, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                logits = model(xb).logits
            losses.append(
                F.cross_entropy(
                    logits[:, :-1].reshape(-1, VOCAB_SIZE).float(), xb[:, 1:].reshape(-1)
                ).item()
            )
        model.train(was_training)
        return sum(losses) / len(losses)

    @torch.no_grad()
    def evaluate_m2() -> float:
        was_training = model.training
        model.eval()
        losses = []
        for i in range(0, len(m2_val_idx), 8):
            batch_ids = m2_val_idx[i : i + 8]
            x = np.stack(
                [train[idx * seq : (idx + 1) * seq] for idx in batch_ids]
            ).astype(np.int64)
            xb = torch.tensor(x, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                logits = model(xb).logits
            losses.append(
                F.cross_entropy(
                    logits[:, :-1].reshape(-1, VOCAB_SIZE).float(), xb[:, 1:].reshape(-1)
                ).item()
            )
        model.train(was_training)
        return sum(losses) / len(losses)

    def save(tag: str, step: int, vl: float | None = None, m2_vl: float | None = None) -> None:
        torch.save(
            {"model": model.state_dict(), "step": step, "val_loss": vl, "m2_val_loss": m2_vl},
            out_dir / f"v25_phase2_{tag}.pt",
        )
        with open(out_dir / f"gate_phase2_{tag}.json", "w", encoding="utf-8") as fh:
            json.dump(
                {"gate": tag, "step": step, "val_loss": vl, "m2_val_loss": m2_vl}, fh
            )
        print(f"SAVED {tag}", flush=True)

    vl0, m2_vl0 = evaluate_general(), evaluate_m2()
    print(f"STEP0 val_loss {vl0:.4f} m2_val_loss {m2_vl0:.4f}", flush=True)

    half = steps_per_round // 2
    gates = {
        half: "r1_half",
        steps_per_round: "r1_end",
        steps_per_round + half: "r2_half",
        steps: "r2_end",
    }
    t0 = time.time()
    last_ckpt = time.time()

    for step in range(steps):
        lr = lr_at(step)
        for group in opt.param_groups:
            group["lr"] = lr

        order = round1_order if step < steps_per_round else round2_order
        step_in_round = step % steps_per_round
        base_seq = step_in_round * seqs_per_step

        opt.zero_grad(set_to_none=True)
        total = 0.0
        for a in range(accum):
            s0 = base_seq + a * micro
            batch_ids = order[s0 : s0 + micro]
            chunk = np.stack(
                [train[idx * seq : (idx + 1) * seq] for idx in batch_ids]
            ).astype(np.int64)
            xb = torch.tensor(chunk, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                logits = model(xb).logits
            loss = (
                F.cross_entropy(
                    logits[:, :-1].reshape(-1, VOCAB_SIZE).float(), xb[:, 1:].reshape(-1)
                )
                / accum
            )
            loss.backward()
            total += loss.item()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 20 == 0 or step + 1 in gates:
            print(
                f"step {step + 1}/{steps} loss {total:.4f} grad_norm {grad_norm:.3f} "
                f"lr {lr:.2e} elapsed {time.time() - t0:.0f}s",
                flush=True,
            )
        if time.time() - last_ckpt >= 600 and step + 1 not in gates:
            torch.save(
                {"model": model.state_dict(), "step": step + 1},
                out_dir / "v25_phase2_last.pt",
            )
            last_ckpt = time.time()
            print(f"ROLLING_CKPT step {step + 1}", flush=True)
        if step + 1 in gates:
            tag = gates[step + 1]
            vl, m2_vl = evaluate_general(), evaluate_m2()
            print(f"GATE {tag} val_loss {vl:.4f} m2_val_loss {m2_vl:.4f}", flush=True)
            save(tag, step + 1, vl, m2_vl)
            last_ckpt = time.time()

    print("PHASE2_DONE", flush=True)


if __name__ == "__main__":
    main()
