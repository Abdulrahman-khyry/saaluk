#!/usr/bin/env python3
"""Convert the original v2.5 training checkpoint to a Hugging Face model folder.

The source checkpoint (``v25_phase3_ep2.pt``) is a plain ``torch.save`` dict::

    {"model": OrderedDict(87 tensors, fp32), "step": 514, "val_sft_loss": 2.4977...}

with tied ``lm_head.weight`` / ``emb.weight``.  This script:

  1. validates the state dict (keys, shapes, finiteness, tied weights),
  2. casts every tensor to bfloat16 (or keeps fp32 with ``--dtype fp32``),
  3. drops the duplicate ``lm_head.weight`` (tied to ``emb.weight``),
  4. writes ``model.safetensors`` with provenance metadata,
  5. writes ``config.json``.

Usage::

    python scripts/convert_checkpoint.py \
        --checkpoint /path/to/v25_phase3_ep2.pt \
        --output-dir /path/to/huggingface/saaluk
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from arabic_poetry.configuration_arabic_llm import ArabicLLMConfig  # noqa: E402
from arabic_poetry.modeling_arabic_llm import ArabicLLMForCausalLM  # noqa: E402

UNIQUE_PARAMS = 127_424_256


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_source_checkpoint(path: Path, allow_unsafe_pickle: bool = False) -> dict:
    try:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception as exc:
        if not allow_unsafe_pickle:
            raise RuntimeError(
                "Safe weights_only=True load failed. Re-run with --allow-unsafe-pickle "
                "only if you fully trust this local checkpoint file."
            ) from exc
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise ValueError("Expected a dict checkpoint with a 'model' state_dict.")
    return ckpt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="Path to v25_phase3_ep2.pt (or compatible v2.5 checkpoint)")
    ap.add_argument("--output-dir", required=True, help="Target Hugging Face model folder")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--skip-sha256", action="store_true", help="Skip hashing the ~510 MB source checkpoint")
    ap.add_argument(
        "--allow-unsafe-pickle",
        action="store_true",
        help="Allow pickle fallback (weights_only=False) for trusted legacy checkpoints",
    )
    args = ap.parse_args()

    src = Path(args.checkpoint).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not src.is_file():
        raise FileNotFoundError(src)

    ckpt = load_source_checkpoint(src, allow_unsafe_pickle=args.allow_unsafe_pickle)
    raw_sd = ckpt["model"]
    state_dict = {k.removeprefix("_orig_mod."): v for k, v in raw_sd.items()}
    step = ckpt.get("step")
    val_sft_loss = ckpt.get("val_sft_loss")

    # --- Validate against the reference architecture -------------------------
    cfg = ArabicLLMConfig()
    ref_keys = set(ArabicLLMForCausalLM(cfg).state_dict().keys())
    got_keys = set(state_dict.keys())
    missing = sorted(ref_keys - got_keys)
    unexpected = sorted(got_keys - ref_keys)
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch. missing={missing[:5]} unexpected={unexpected[:5]}")

    for key, tensor in state_dict.items():
        if not torch.isfinite(tensor).all():
            raise RuntimeError(f"Non-finite values in tensor: {key}")

    ref = ArabicLLMForCausalLM(cfg).state_dict()
    for key in ref_keys:
        if tuple(state_dict[key].shape) != tuple(ref[key].shape):
            raise RuntimeError(f"Shape mismatch for {key}: {tuple(state_dict[key].shape)} vs {tuple(ref[key].shape)}")

    emb = state_dict["emb.weight"]
    tied = state_dict["lm_head.weight"].data_ptr() == emb.data_ptr() or torch.equal(state_dict["lm_head.weight"], emb)
    if not tied:
        raise RuntimeError("lm_head.weight is not tied/equal to emb.weight as expected for v2.5.")

    unique_params = sum(t.numel() for k, t in state_dict.items() if k != "lm_head.weight")
    if unique_params != UNIQUE_PARAMS:
        raise RuntimeError(f"Unexpected parameter count: {unique_params} (expected {UNIQUE_PARAMS})")

    # --- Cast and export -----------------------------------------------------
    target_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    out_sd = {
        k: v.detach().to(device="cpu", dtype=target_dtype).contiguous()
        for k, v in state_dict.items()
        if k != "lm_head.weight"  # tied to emb.weight; re-tied on load
    }
    metadata = {
        "format": "pt",
        "architecture": "ArabicLLMForCausalLM",
        "source_checkpoint": src.name,
        "source_step": str(step),
        "source_val_sft_loss": str(val_sft_loss),
        "dtype": args.dtype,
        "tied_embeddings": "true",
        "param_count": str(UNIQUE_PARAMS),
    }
    if not args.skip_sha256:
        metadata["source_sha256"] = sha256_file(src)

    weights_path = out_dir / "model.safetensors"
    save_file(out_sd, str(weights_path), metadata=metadata)

    cfg.architectures = ["ArabicLLMForCausalLM"]
    cfg.auto_map = {
        "AutoConfig": "configuration_arabic_llm.ArabicLLMConfig",
        "AutoModelForCausalLM": "modeling_arabic_llm.ArabicLLMForCausalLM",
    }
    # transformers >= 5 uses `dtype`; older releases read `torch_dtype` as a plain extra field.
    cfg.dtype = "bfloat16" if args.dtype == "bf16" else "float32"
    cfg.save_pretrained(str(out_dir))

    print(json.dumps({
        "output": str(out_dir),
        "weights": str(weights_path),
        "weights_bytes": weights_path.stat().st_size,
        "dtype": args.dtype,
        "unique_params": unique_params,
        "source_step": step,
        "source_val_sft_loss": val_sft_loss,
        "tied_embeddings": True,
        "metadata": metadata,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
