"""Load the released ArabicLLM architecture for the training reference scripts.

The original research scripts imported ``train_arabic_125m_exec.ArabicLLM`` from a
private Colab bundle.  That class has the same tensors and state-dict keys as
``arabic_poetry.modeling_arabic_llm.ArabicLLMForCausalLM`` released in ``src/``.
This small compatibility helper lets the sanitized training scripts run against
the public package instead of the private bundle.  The numerics of the layers
are identical; only the forward-call style changes (``out.logits`` instead of a
``(logits, cache)`` tuple).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from arabic_poetry.configuration_arabic_llm import ArabicLLMConfig  # noqa: E402
from arabic_poetry.modeling_arabic_llm import ArabicLLMForCausalLM  # noqa: E402


def read_checkpoint(path: str | Path) -> tuple[dict, dict]:
    """Load a training checkpoint and normalise its state-dict prefix."""
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    state = ck.get("model", ck.get("state_dict", ck))
    state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    return ck, state


def build_model(vocab_size: int = 36864) -> ArabicLLMForCausalLM:
    return ArabicLLMForCausalLM(ArabicLLMConfig(vocab_size=vocab_size))


def load_model_and_state(
    checkpoint_path: str | Path,
    *,
    vocab_size: int = 36864,
    expand_embeddings_from: Optional[int] = None,
) -> tuple[ArabicLLMForCausalLM, dict]:
    """Load a model from a v2.5 checkpoint.

    ``expand_embeddings_from=32768`` reproduces the Phase-1 vocabulary surgery:
    old rows are preserved, new rows are drawn from a Gaussian fitted to the old
    embedding statistics (mean + 0.1 * std * N(0,1), seed 0), and the output head
    is re-tied to the expanded input embedding.
    """
    ck, state = read_checkpoint(checkpoint_path)
    model = build_model(vocab_size)

    if expand_embeddings_from is not None:
        old = state["emb.weight"]
        if old.shape[0] != expand_embeddings_from:
            raise ValueError(
                f"expected {expand_embeddings_from} source embedding rows, got {old.shape[0]}"
            )
        if old.shape[0] > vocab_size:
            raise ValueError("source embedding is larger than the target vocabulary")
        new_emb = model.emb.weight.detach().clone()
        new_emb[: old.shape[0]] = old.to(new_emb.dtype)
        mean = old.float().mean(0, keepdim=True)
        std = old.float().std(0, keepdim=True)
        gen = torch.Generator(device="cpu").manual_seed(0)
        extra = torch.randn(
            (vocab_size - old.shape[0], old.shape[1]), generator=gen, dtype=torch.float32
        )
        new_emb[old.shape[0] :] = (mean + extra * std * 0.1).to(new_emb.dtype)
        state = dict(state)
        state["emb.weight"] = new_emb
        state.pop("lm_head.weight", None)

    target = model.state_dict()
    loaded = {}
    for key, value in target.items():
        if key in state and tuple(state[key].shape) == tuple(value.shape):
            loaded[key] = state[key]
        elif key != "lm_head.weight":
            print("missing/mismatch", key, flush=True)
    missing = [k for k in target if k not in loaded and k != "lm_head.weight"]
    if missing:
        raise RuntimeError(f"checkpoint is missing model tensors: {missing}")
    model.load_state_dict(loaded, strict=False)
    # The released architecture ties input and output embeddings.
    model.lm_head.weight = model.emb.weight
    assert model.lm_head.weight is model.emb.weight
    return model, ck
