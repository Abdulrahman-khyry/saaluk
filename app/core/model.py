"""
Exact Sa'luk v2.5 (ArabicLLM, 127.42M) architecture matching v2-kit-exec/train_arabic_125m_exec.py,
extended with optional KV-Cache for fast local CPU/GPU inference and robust
bf16/fp32/safetensors checkpoint loading.
"""

from __future__ import annotations

import gc
import json
import math
import os
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

KVCacheLayer = Tuple[torch.Tensor, torch.Tensor]
KVCache = List[KVCacheLayer]

DEFAULT_CONFIG: Dict[str, int] = {
    "vocab_size": 36864,
    "d_model": 768,
    "n_layers": 14,
    "n_heads": 12,
    "d_ff": 2048,
    "max_seq_len": 1024,
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def precompute_rope_cache(
    seq_len: int,
    head_dim: int,
    base: float = 10000.0,
    device: str | torch.device = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (seq_len, head_dim / 2)
    cos = torch.cos(freqs).unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, head_dim / 2)
    sin = torch.sin(freqs).unsqueeze(0).unsqueeze(0)
    return cos, sin


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    start_pos: int = 0,
) -> torch.Tensor:
    # x: (B, H, T, Dh); cos/sin: (1, 1, max_seq, Dh/2)
    seq_len = x.shape[2]
    c = cos[:, :, start_pos : start_pos + seq_len, :]
    s = sin[:, :, start_pos : start_pos + seq_len, :]
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2).type_as(x)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj._is_residual_proj = True

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[KVCacheLayer] = None,
        start_pos: int = 0,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[KVCacheLayer]]:
        bsz, seq_len, channels = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q = apply_rope(q, cos, sin, start_pos=start_pos)
        k = apply_rope(k, cos, sin, start_pos=start_pos)

        past_len = 0
        if kv_cache is not None:
            past_k, past_v = kv_cache
            past_len = past_k.shape[2]
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        present = (k, v) if use_cache else None

        if kv_cache is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=(seq_len > 1))
        elif seq_len == 1:
            # Single token at latest position attends to all past + current keys.
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            total_k = past_len + seq_len
            q_pos = torch.arange(past_len, total_k, device=x.device).unsqueeze(1)
            k_pos = torch.arange(0, total_k, device=x.device).unsqueeze(0)
            attn_mask = k_pos <= q_pos  # bool mask: True = attend
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)

        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, channels)
        return self.o_proj(y), present


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.w_down._is_residual_proj = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[KVCacheLayer] = None,
        start_pos: int = 0,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[KVCacheLayer]]:
        attn_out, present = self.attn(
            self.norm1(x),
            cos,
            sin,
            kv_cache=kv_cache,
            start_pos=start_pos,
            use_cache=use_cache,
        )
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, present


class ArabicLLM(nn.Module):
    """Exact weight-compatible ArabicLLM (127,424,256 params, vocab 36,864) from train_arabic_125m_exec.py."""

    def __init__(
        self,
        vocab_size: int = 36864,
        d_model: int = 768,
        n_layers: int = 14,
        n_heads: int = 12,
        d_ff: int = 2048,
        max_seq_len: int = 1024,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.d_ff = int(d_ff)
        self.max_seq_len = int(max_seq_len)

        self.emb = nn.Embedding(self.vocab_size, self.d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(self.d_model, self.n_heads, self.d_ff) for _ in range(self.n_layers)]
        )
        self.norm = RMSNorm(self.d_model)
        self.lm_head = nn.Linear(self.d_model, self.vocab_size, bias=False)
        self.lm_head.weight = self.emb.weight  # Tied input/output embeddings

        cos, sin = precompute_rope_cache(self.max_seq_len, self.d_model // self.n_heads, device="cpu")
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        resid_std = 0.02 / math.sqrt(2.0 * self.n_layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                std = resid_std if getattr(m, "_is_residual_proj", False) else 0.02
                nn.init.normal_(m.weight, mean=0.0, std=std)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
        use_cache: bool = False,
    ):
        start_pos = kv_cache[0][0].shape[2] if kv_cache is not None else 0
        seq_len = idx.shape[1]
        if start_pos + seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length ({start_pos + seq_len}) exceeds max_seq_len ({self.max_seq_len})"
            )

        x = self.emb(idx)
        new_cache: Optional[KVCache] = [] if use_cache else None
        for layer_idx, blk in enumerate(self.blocks):
            layer_past = kv_cache[layer_idx] if kv_cache is not None else None
            x, present = blk(
                x,
                self.rope_cos,
                self.rope_sin,
                kv_cache=layer_past,
                start_pos=start_pos,
                use_cache=use_cache,
            )
            if use_cache and present is not None and new_cache is not None:
                new_cache.append(present)

        x = self.norm(x)
        logits = self.lm_head(x)

        if use_cache:
            return logits, new_cache

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, self.vocab_size), targets.view(-1))
        return logits, loss

    def config_dict(self) -> Dict[str, int]:
        return {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "d_ff": self.d_ff,
            "max_seq_len": self.max_seq_len,
        }

    def num_unique_parameters(self) -> int:
        seen = set()
        total = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        return total


@dataclass
class LoadedModelInfo:
    model_path: str
    file_size_mb: float
    source_dtype: str
    runtime_dtype: str
    device: str
    config: Dict[str, int]
    total_params: int
    non_embedding_params: int
    step: Optional[int] = None
    eval_metrics: Dict[str, Any] = field(default_factory=dict)
    load_seconds: float = 0.0


def _strip_compiled_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if k.startswith("_orig_mod."):
            k = k[len("_orig_mod.") :]
        cleaned[k] = v
    return cleaned


def _infer_config_from_state_dict(
    state_dict: Dict[str, torch.Tensor],
    base_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, int]:
    cfg = dict(DEFAULT_CONFIG)
    if isinstance(base_cfg, dict):
        for key in DEFAULT_CONFIG:
            if key in base_cfg and base_cfg[key] is not None:
                cfg[key] = int(base_cfg[key])
        return cfg

    if "emb.weight" in state_dict:
        vocab_size, d_model = state_dict["emb.weight"].shape
        cfg["vocab_size"] = int(vocab_size)
        cfg["d_model"] = int(d_model)

    layer_indices = []
    for k in state_dict:
        if k.startswith("blocks."):
            parts = k.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                layer_indices.append(int(parts[1]))
    if layer_indices:
        cfg["n_layers"] = max(layer_indices) + 1

    if "blocks.0.mlp.w_down.weight" in state_dict:
        cfg["d_ff"] = int(state_dict["blocks.0.mlp.w_down.weight"].shape[1])

    # Default head_dim is 64 (768 / 12 = 64)
    if cfg["d_model"] % 64 == 0:
        cfg["n_heads"] = cfg["d_model"] // 64
    return cfg


def _torch_load_cpu(path: Path) -> Any:
    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError as exc:
        if os.environ.get("SAALUK_ALLOW_UNSAFE_PICKLE") == "1":
            return torch.load(str(path), map_location="cpu")
        raise RuntimeError(
            "Installed PyTorch does not support weights_only=True. Upgrade PyTorch "
            "or convert checkpoints to .safetensors (set SAALUK_ALLOW_UNSAFE_PICKLE=1 "
            "only for trusted local checkpoints)."
        ) from exc


def _is_safetensors_file(path: Path) -> bool:
    """Sniff the safetensors header instead of trusting the file extension.

    Hugging Face's cache on Linux stores downloads as extensionless blobs
    (``blobs/<sha256>``) behind a ``model.safetensors`` symlink, and
    ``Path.resolve()`` follows the symlink, so the suffix is lost. The format
    itself is unambiguous: an 8-byte little-endian header length followed by a
    JSON object whose entries carry dtype/shape/data_offsets.
    """
    try:
        with open(path, "rb") as f:
            prefix = f.read(8)
            if len(prefix) < 8:
                return False
            header_len = struct.unpack("<Q", prefix)[0]
            if header_len <= 0 or header_len > 100_000_000:
                return False
            header = f.read(header_len)
            if len(header) < header_len:
                return False
        meta = json.loads(header.decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return False
    if not isinstance(meta, dict):
        return False
    entries = [v for k, v in meta.items() if k != "__metadata__"]
    return bool(entries) and all(
        isinstance(v, dict) and {"dtype", "shape", "data_offsets"} <= v.keys()
        for v in entries
    )


def _select_device_and_dtype(
    requested_device: str,
    requested_dtype: str,
) -> Tuple[str, torch.dtype, str]:
    req_dev = (requested_device or "auto").lower().strip()
    if req_dev == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif req_dev.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    else:
        device = req_dev

    req_dt = (requested_dtype or "auto").lower().strip()
    if req_dt == "bf16":
        if device.startswith("cuda") and not torch.cuda.is_bf16_supported():
            return device, torch.float16, "fp16 (fallback: GPU lacks bf16)"
        return device, torch.bfloat16, "bf16"
    if req_dt == "fp16":
        if device == "cpu":
            return device, torch.float32, "fp32 (CPU fallback from fp16)"
        return device, torch.float16, "fp16"
    if req_dt == "fp32":
        return device, torch.float32, "fp32"

    # Auto dtype selection:
    # - CUDA (Ampere+/L4/RTX30xx/40xx): native bf16 for peak TensorCore speed & low VRAM
    # - CUDA (older): fp16
    # - CPU (Windows/Linux): fp32 (~497 MB RAM) for fast, universal AVX2/oneDNN inference
    if device.startswith("cuda"):
        if torch.cuda.is_bf16_supported():
            return device, torch.bfloat16, "bf16"
        return device, torch.float16, "fp16"
    return device, torch.float32, "fp32"


def load_arabic_llm(
    model_path: str | Path,
    device: str = "auto",
    dtype: str = "auto",
) -> Tuple[ArabicLLM, LoadedModelInfo]:
    """
    Load ArabicLLM weights from:
      - Slim bf16 checkpoint (e.g., sft_ep1.5_bf16.pt / arabic-125m-sft-best-bf16.pt)
      - Full SFT/Pretrain training checkpoint (e.g., sft_ep1.5.pt — strips optimizer state immediately)
      - .safetensors weights (with optional sibling config.json)
    """
    t0 = time.perf_counter()
    path = Path(model_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"ملف الأوزان غير موجود: {path}")

    file_size_mb = path.stat().st_size / (1024 * 1024)
    raw_cfg: Optional[Dict[str, Any]] = None
    step: Optional[int] = None
    eval_metrics: Dict[str, Any] = {}

    if path.suffix.lower() == ".safetensors" or _is_safetensors_file(path):
        try:
            from safetensors.torch import load_file as load_safetensors
        except ImportError as exc:
            raise ImportError(
                "لقراءة ملفات .safetensors يرجى تثبيت الحزمة: pip install safetensors"
            ) from exc
        state_dict = load_safetensors(str(path), device="cpu")
        cfg_file = path.parent / "config.json"
        if cfg_file.is_file():
            with open(cfg_file, "r", encoding="utf-8") as f:
                raw_cfg = json.load(f)
    else:
        ckpt = _torch_load_cpu(path)
        if isinstance(ckpt, dict):
            # Immediately release optimizer state if loading a full training checkpoint
            if "opt" in ckpt:
                del ckpt["opt"]
            if "optimizer" in ckpt:
                del ckpt["optimizer"]

            raw_cfg = ckpt.get("config")
            step = ckpt.get("step")
            if isinstance(ckpt.get("eval"), dict):
                eval_metrics = dict(ckpt["eval"])

            if "model" in ckpt and isinstance(ckpt["model"], dict):
                state_dict = ckpt["model"]
            elif "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
                state_dict = ckpt["state_dict"]
            else:
                state_dict = ckpt
            del ckpt
        else:
            raise ValueError("تنسيق ملف الأوزان غير مدعوم.")

    state_dict = _strip_compiled_prefix(state_dict)

    # Restore tied lm_head.weight if checkpoint omitted duplicate key
    if "lm_head.weight" not in state_dict and "emb.weight" in state_dict:
        state_dict["lm_head.weight"] = state_dict["emb.weight"]

    first_tensor = next(iter(state_dict.values()))
    source_dtype = str(first_tensor.dtype).replace("torch.", "")

    cfg = _infer_config_from_state_dict(state_dict, raw_cfg)
    model = ArabicLLM(**cfg)

    # Load weights cleanly (compatible with bf16, fp16, fp32 checkpoints)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    del state_dict
    gc.collect()

    non_buffer_missing = [k for k in missing if k not in ("rope_cos", "rope_sin")]
    if non_buffer_missing or unexpected:
        raise RuntimeError(
            f"عدم تطابق في أوزان المعمارية! مفاتيح مفقودة: {non_buffer_missing[:5]} | "
            f"مفاتيح غير متوقعة: {unexpected[:5]}"
        )

    target_device, target_dtype, runtime_dtype_label = _select_device_and_dtype(device, dtype)
    model.to(device=target_device, dtype=target_dtype)
    # Keep RoPE cos/sin in fp32 on target device for exact parity with train_arabic_125m_exec.py
    model.rope_cos = model.rope_cos.to(device=target_device, dtype=torch.float32)
    model.rope_sin = model.rope_sin.to(device=target_device, dtype=torch.float32)
    # Re-tie embedding and lm_head after dtype/device transfer
    model.lm_head.weight = model.emb.weight
    model.eval()

    total_params = model.num_unique_parameters()
    emb_params = model.emb.weight.numel()
    elapsed = time.perf_counter() - t0

    info = LoadedModelInfo(
        model_path=str(path),
        file_size_mb=round(file_size_mb, 1),
        source_dtype=source_dtype,
        runtime_dtype=runtime_dtype_label,
        device=target_device,
        config=model.config_dict(),
        total_params=total_params,
        non_embedding_params=total_params - emb_params,
        step=int(step) if step is not None else None,
        eval_metrics=eval_metrics,
        load_seconds=round(elapsed, 2),
    )
    return model, info
