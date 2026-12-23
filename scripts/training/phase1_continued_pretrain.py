#!/usr/bin/env python3
"""v2.5 Phase 1 — 500M-token continued pretraining.

Reference script recovered from the research archive and sanitized (private
workspace paths replaced by environment-configurable paths; private model
importer replaced by ``model_utils`` using the released architecture).

Starting checkpoint: ``pre_cooldown_6933.pt`` from the v2 predecessor
(32,768-row embeddings).  The script expands the tied embedding table to
36,864 rows (new rows mean/0.1-std initialized, seed 0), then trains on one
500M-token pass of ``train_phase1.bin`` (uint16 token ids).

Recorded facts from the real Phase-1 script/log (while the available log tail
ended at step 421 of the partial file and step 1021 of the longer partial):
  * 1,907 total optimizer steps; SEQ 1024, MICRO 16, ACCUM 16 (262,144 tokens/step).
  * AdamW, betas (0.9, 0.95), weight_decay 0.0, grad-clip 1.0, bf16 autocast on A100.
  * LR linear warmup over 2% of steps, then cosine to 20% of peak 1.5e-4.
  * gates at steps 382 (100M), 954 (250M) and final step 1907 (500M).
  * recorded gate val_loss: STEP0 4.7301, 100M 3.6999, 250M 3.6340,
    500M (step 1907) 3.605135597288609; 6,021 s on A100-SXM4-40GB.

This is a historical reference: it expects the tokenized uint16 memmaps from
the data pipeline; raw corpora are not redistributed.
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
    print(torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", flush=True)
    if dev == "cuda":
        assert "G4" not in torch.cuda.get_device_name(0)

    workdir = env_path("ARABIC_MODEL_WORKDIR", Path("workdir/arabic-model-pro"))
    out_dir = env_path("ARABIC_V25_OUT", workdir / "v25")
    out_dir.mkdir(parents=True, exist_ok=True)
    start_ckpt = env_path(
        "ARABIC_PHASE1_START_CKPT", workdir / "checkpoints" / "pre_cooldown_6933.pt"
    )
    train_path = env_path(
        "ARABIC_PHASE1_TRAIN_BIN",
        workdir / "one-billion-mix" / "tokenized_h36k_1b" / "train_phase1.bin",
    )
    val_path = env_path(
        "ARABIC_PHASE1_VAL_BIN",
        workdir / "one-billion-mix" / "tokenized_h36k_1b" / "val_h36k.bin",
    )

    model, _ = load_model_and_state(
        start_ckpt, vocab_size=VOCAB_SIZE, expand_embeddings_from=32768
    )
    model = model.to(dev)
    model.train()
    print("params", sum(p.numel() for p in model.parameters()), flush=True)

    train = np.memmap(train_path, dtype=np.uint16, mode="r")
    val = np.memmap(val_path, dtype=np.uint16, mode="r")
    print("train tokens", len(train), "val", len(val), flush=True)

    seq, micro, accum = 1024, 16, 16
    tokens_per_step = seq * micro * accum
    steps = len(train) // tokens_per_step
    peak = 1.5e-4
    warm = int(steps * 0.02)
    opt = torch.optim.AdamW(
        model.parameters(), lr=peak, betas=(0.9, 0.95), weight_decay=0.0, fused=True
    )

    def lr_at(step: int) -> float:
        if step < warm:
            return peak * (step + 1) / max(1, warm)
        t = (step - warm) / max(1, steps - warm)
        return peak * (0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * t)))

    @torch.no_grad()
    def evaluate() -> float:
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

    print("STEP0 val_loss", round(evaluate(), 4), flush=True)
    t0 = time.time()
    pos = 0
    gates = {382: "100m", 954: "250m", steps: "500m"}

    for step in range(steps):
        lr = lr_at(step)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(accum):
            chunk = np.array(train[pos : pos + seq * micro]).reshape(micro, seq).astype(np.int64)
            pos += seq * micro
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
        if step + 1 in gates:
            val_loss = evaluate()
            name = gates[step + 1]
            print(f"GATE {name} val_loss {val_loss:.4f}", flush=True)
            torch.save(
                {"model": model.state_dict(), "step": step + 1, "val_loss": val_loss},
                out_dir / f"v25_phase1_{name}.pt",
            )
            with open(out_dir / f"gate_{name}.json", "w", encoding="utf-8") as fh:
                json.dump({"gate": name, "step": step + 1, "val_loss": val_loss}, fh)
            print(f"SAVED {name}", flush=True)

    print("PHASE1_DONE", flush=True)


if __name__ == "__main__":
    main()
