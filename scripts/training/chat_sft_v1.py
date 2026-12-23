#!/usr/bin/env python3
"""v2.5 Chat SFT v1 — recovered reference script (NOT the script of v25_chat_v2_ep3.pt).

This is the sanitized recovered Chat-SFT v1 script.  It starts from
``v25_phase2_r2_end.pt`` and trains for two epochs on a chat SFT JSONL
(``input_ids`` / ``labels`` with ``-100`` on prompt tokens).  Private Colab
paths and model importer were replaced by environment-configurable paths and
``model_utils``.  Raw chat data is NOT included in this release.

Recorded v1 script settings:
  * Seq 512, micro 16, accum 4 (64 examples/step), dynamic padding to a multiple
    of 8 (cap 512), 2 epochs.
  * AdamW peak 1.2e-5, floor 1.5e-6, warmup 5%, betas (0.9, 0.95), wd 0.0,
    grad-clip 1.0, bf16 autocast on L4-class GPU (G4 forbidden).
  * Shuffle seed 42 + epoch * 1000; half/full-epoch gates and rolling 10-min ckpt.

The shipped chat checkpoint ``v25_chat_v2_ep3.pt`` records step 1647 and
``val_sft_loss=2.62538477``.  Project notes say Chat SFT v2 raised the learning
rate and cleaned the chat data relative to v1, but the v2 script, exact LR and
data-cleanup details are not recorded in the archive.  This v1 script would give 514 steps at 64 examples/step
for 16,449 examples, so it does not reproduce step 1647.
"""

from __future__ import annotations

import json
import math
import os
import sys
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

# Release-package bootstrap: model_utils sits next to this script.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_utils import load_model_and_state

VOCAB_SIZE = 36864


def env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for training (L4/A100-class bf16-native GPU)")
    dev = "cuda"
    name = torch.cuda.get_device_name(0)
    print(name, flush=True)
    assert "G4" not in name, "G4 forbidden"
    assert torch.cuda.is_bf16_supported(), "need bf16-native GPU (L4/A100), not T4"

    workdir = env_path("ARABIC_MODEL_WORKDIR", Path("workdir/arabic-model-pro"))
    out_dir = env_path("ARABIC_V25_OUT", workdir / "v25")
    out_dir.mkdir(parents=True, exist_ok=True)
    start_ckpt = env_path(
        "ARABIC_CHAT_START_CKPT", out_dir / "v25_phase2_r2_end.pt"
    )
    train_path = env_path(
        "ARABIC_CHAT_TRAIN_JSONL", out_dir / "chat_train.jsonl"
    )
    val_path = env_path("ARABIC_CHAT_VAL_JSONL", out_dir / "chat_val.jsonl")

    model, _ = load_model_and_state(start_ckpt, vocab_size=VOCAB_SIZE)
    assert model.lm_head.weight is model.emb.weight
    model = model.to(dev)
    model.train()
    print("params", sum(p.numel() for p in model.parameters()), flush=True)

    train_ex = load_jsonl(train_path)
    val_ex = load_jsonl(val_path)
    print("train", len(train_ex), "val", len(val_ex), flush=True)

    SEQ, MICRO, ACCUM = 512, 16, 4  # 64 examples/step, dynamic padding
    EPOCHS = 2
    STEPS_PER_EPOCH = len(train_ex) // (MICRO * ACCUM)
    STEPS = STEPS_PER_EPOCH * EPOCHS
    PEAK, FLOOR, WARM = 1.2e-5, 1.5e-6, max(5, int(STEPS * 0.05))
    opt = torch.optim.AdamW(
        model.parameters(), lr=PEAK, betas=(0.9, 0.95), weight_decay=0.0, fused=True
    )
    print(f"steps_per_epoch {STEPS_PER_EPOCH} total {STEPS}", flush=True)

    def lr_at(step: int) -> float:
        if step < WARM:
            return FLOOR + (PEAK - FLOOR) * (step + 1) / WARM
        t = (step - WARM) / max(1, STEPS - WARM)
        return FLOOR + (PEAK - FLOOR) * 0.5 * (1 + math.cos(math.pi * t))

    def batch(examples: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = max(len(e["input_ids"][:SEQ]) for e in examples)
        length = min(SEQ, ((max_len + 7) // 8) * 8)  # dynamic padding, multiple of 8
        x = torch.zeros(len(examples), length, dtype=torch.long)
        y = torch.full((len(examples), length), -100, dtype=torch.long)
        for i, e in enumerate(examples):
            ids = e["input_ids"][:SEQ]
            labels = e["labels"][:SEQ]
            x[i, : len(ids)] = torch.tensor(ids)
            y[i, : len(labels)] = torch.tensor(labels)
        return x.to(dev), y.to(dev)

    def loss_on(examples: list[dict]) -> torch.Tensor:
        xb, yb = batch(examples)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb).logits
        # shift: predict labels[1:] from logits[:-1], ignore_index=-100 (masking)
        return F.cross_entropy(
            logits[:, :-1].reshape(-1, VOCAB_SIZE).float(),
            yb[:, 1:].reshape(-1),
            ignore_index=-100,
        )

    @torch.no_grad()
    def evaluate() -> float:
        model.eval()
        losses = []
        for i in range(0, len(val_ex), MICRO):
            losses.append(loss_on(val_ex[i : i + MICRO]).item())
        model.train()
        return sum(losses) / len(losses)

    def save(tag: str, step: int, val_loss: float) -> None:
        torch.save(
            {"model": model.state_dict(), "step": step, "val_sft_loss": val_loss},
            out_dir / f"v25_chat_{tag}.pt",
        )
        with open(out_dir / f"gate_chat_{tag}.json", "w", encoding="utf-8") as fh:
            json.dump({"gate": tag, "step": step, "val_sft_loss": val_loss}, fh)
        print(f"SAVED {tag} val_sft_loss {val_loss:.4f}", flush=True)

    print("STEP0 val_sft_loss", round(evaluate(), 4), flush=True)
    half = STEPS_PER_EPOCH // 2
    gates = {
        half: "ep1_half",
        STEPS_PER_EPOCH: "ep1",
        STEPS_PER_EPOCH + half: "ep2_half",
        STEPS: "ep2",
    }
    t0 = time.time()
    last_ckpt = time.time()
    step = 0
    for epoch in range(EPOCHS):
        order = list(range(len(train_ex)))
        random.Random(42 + epoch * 1000).shuffle(order)  # seed differs per epoch
        for s in range(STEPS_PER_EPOCH):
            lr = lr_at(step)
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for a in range(ACCUM):
                idx = order[(s * ACCUM + a) * MICRO : (s * ACCUM + a + 1) * MICRO]
                loss = loss_on([train_ex[i] for i in idx]) / ACCUM
                loss.backward()
                total += loss.item()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 20 == 0 or step in gates:
                print(
                    f"step {step}/{STEPS} loss {total:.4f} grad_norm {grad_norm:.3f} "
                    f"lr {lr:.2e} elapsed {time.time() - t0:.0f}s",
                    flush=True,
                )
            if time.time() - last_ckpt >= 600 and step not in gates:
                torch.save(
                    {"model": model.state_dict(), "step": step},
                    out_dir / "v25_chat_last.pt",
                )
                last_ckpt = time.time()
                print(f"ROLLING_CKPT step {step}", flush=True)
            if step in gates:
                save(gates[step], step, evaluate())
                last_ckpt = time.time()
    print("CHAT_SFT_DONE", flush=True)


if __name__ == "__main__":
    main()
