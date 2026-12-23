"""ArabicLLM v2.5 — Hugging Face compatible implementation (127,424,256 params).

Weight-compatible with the original from-scratch training code
(``train_arabic_125m_exec.py`` / ``v25_phase3.py``); state-dict keys are unchanged:

    emb.weight                                   (36864, 768)   tied with lm_head.weight
    blocks.{0..13}.norm1.weight                  (768,)
    blocks.{0..13}.attn.qkv.weight               (2304, 768)    fused Q, K, V (no bias)
    blocks.{0..13}.attn.o_proj.weight            (768, 768)
    blocks.{0..13}.norm2.weight                  (768,)
    blocks.{0..13}.mlp.w_gate_up.weight          (4096, 768)    fused gate + up (SwiGLU)
    blocks.{0..13}.mlp.w_down.weight             (768, 2048)
    norm.weight                                  (768,)

Differences from the training script are inference-only: optional KV cache for
fast autoregressive decoding, 2D/4D attention-mask support, and Hugging Face
``generate()`` compatibility. Numerical ops (RMSNorm in fp32, interleaved RoPE
with theta=10000, SDPA, SwiGLU) are identical to training.

Usage::

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("alucardx2010/saaluk")
    model = AutoModelForCausalLM.from_pretrained(
        "alucardx2010/saaluk", trust_remote_code=True, dtype="auto"
    )
    ids = tok("<|bahr:tawil|> <|rawi:م|>\n", return_tensors="pt").input_ids
    out = model.generate(ids, max_new_tokens=64, do_sample=True, temperature=0.85, top_p=0.95)
    print(tok.decode(out[0], skip_special_tokens=True))
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

try:  # package import (GitHub repo) or dynamic-module import (Hugging Face)
    from .configuration_arabic_llm import ArabicLLMConfig
except ImportError:  # pragma: no cover
    from configuration_arabic_llm import ArabicLLMConfig

try:  # transformers >= 4.56 / 5.x
    from transformers.cache_utils import DynamicCache
except Exception:  # pragma: no cover - very old transformers
    DynamicCache = None  # type: ignore[assignment]


class ArabicLLMRMSNorm(nn.Module):
    """RMSNorm with fp32 variance accumulation, exactly as in training."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def _rope_cos_sin(position_ids: torch.Tensor, head_dim: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleaved RoPE cos/sin for arbitrary position ids. Returns (B, 1, T, head_dim/2) fp32."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=position_ids.device, dtype=torch.float32) / head_dim))
    freqs = position_ids.to(torch.float32).unsqueeze(-1) * inv_freq  # (B, T, head_dim/2)
    return freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Interleaved RoPE applied to (B, H, T, Dh). Matches the training script bit-for-bit."""
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2).type_as(x)


class ArabicLLMAttention(nn.Module):
    """Multi-head self-attention with fused QKV projection and RoPE (no biases)."""

    def __init__(self, config: ArabicLLMConfig):
        super().__init__()
        self.n_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=False)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
        kv_cache=None,
        layer_idx: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, channels = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_rope(q.transpose(1, 2), cos, sin)
        k = _apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)

        if kv_cache is not None:
            if hasattr(kv_cache, "update"):  # transformers DynamicCache / Cache API
                k, v = kv_cache.update(k, v, layer_idx)
            else:  # legacy tuple-of-(k, v) cache
                past_k, past_v = kv_cache
                k = torch.cat((past_k, k), dim=2)
                v = torch.cat((past_v, v), dim=2)

        if attn_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)

        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, channels)
        return self.o_proj(y), (k, v)


class ArabicLLMSwiGLU(nn.Module):
    """SwiGLU FFN with fused gate+up projection (2 * d_ff outputs)."""

    def __init__(self, config: ArabicLLMConfig):
        super().__init__()
        self.w_gate_up = nn.Linear(config.hidden_size, 2 * config.intermediate_size, bias=False)
        self.w_down = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class ArabicLLMBlock(nn.Module):
    """Pre-norm Transformer block: attention residual + SwiGLU residual."""

    def __init__(self, config: ArabicLLMConfig):
        super().__init__()
        self.norm1 = ArabicLLMRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = ArabicLLMAttention(config)
        self.norm2 = ArabicLLMRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = ArabicLLMSwiGLU(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
        kv_cache=None,
        layer_idx: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, present = self.attn(
            self.norm1(x), cos, sin, attn_mask=attn_mask, is_causal=is_causal, kv_cache=kv_cache, layer_idx=layer_idx
        )
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, present


class ArabicLLMForCausalLM(PreTrainedModel, GenerationMixin):
    """Sa'luk v2.5 (127.4M) for causal language modelling / generation."""

    config_class = ArabicLLMConfig
    base_model_prefix = "arabic_llm"
    main_input_name = "input_ids"
    _tied_weights_keys = {"lm_head.weight": "emb.weight"}
    _keys_to_ignore_on_load_missing = ["lm_head.weight"]
    _keys_to_ignore_on_load_unexpected = ["lm_head.weight"]
    _no_split_modules = ["ArabicLLMBlock"]
    _supports_sdpa = True
    _supports_flash_attn_2 = False
    _supports_attention_backend = False

    def __init__(self, config: ArabicLLMConfig):
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.emb = nn.Embedding(config.vocab_size, config.hidden_size)
        self.blocks = nn.ModuleList([ArabicLLMBlock(config) for _ in range(config.num_hidden_layers)])
        self.norm = ArabicLLMRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
        # Tied input/output embeddings (lm_head.weight is the same tensor as emb.weight)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.emb.weight

    def get_input_embeddings(self) -> nn.Module:
        return self.emb

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.emb = value

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = new_embeddings

    def tie_weights(self, *args, **kwargs) -> None:
        """Always keep lm_head.weight tied to emb.weight (the checkpoint stores them tied)."""
        if getattr(self.config, "tie_word_embeddings", True):
            self.lm_head.weight = self.emb.weight
        else:  # pragma: no cover
            super().tie_weights(*args, **kwargs)

    def _init_weights(self, module: nn.Module) -> None:
        """Initialization used by the from-scratch training code (overridden by loaded weights)."""
        if isinstance(module, nn.Linear):
            std = 0.02
            # residual output projections (o_proj, w_down) use 0.02 / sqrt(2 * n_layers)
            parent = None
            for name, child in self.named_modules():
                if child is module:
                    parent = name
                    break
            if parent and (parent.endswith("o_proj") or parent.endswith("w_down")):
                std = 0.02 / math.sqrt(2.0 * self.config.num_hidden_layers)
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @staticmethod
    def _cache_seq_len(cache) -> int:
        if cache is None:
            return 0
        if hasattr(cache, "get_seq_length"):
            return int(cache.get_seq_length())
        if len(cache) > 0 and cache[0] is not None:
            return int(cache[0][0].shape[-2])
        return 0

    @staticmethod
    def _build_additive_mask(attention_mask: torch.Tensor, past_len: int, seq_len: int, dtype: torch.dtype) -> torch.Tensor:
        """Build a (B, 1, T, past+T) additive mask from a 2D padding mask + causal triangle."""
        device = attention_mask.device
        total_len = past_len + seq_len
        key_valid = attention_mask[:, -total_len:].to(torch.bool)
        q_pos = torch.arange(past_len, past_len + seq_len, device=device).unsqueeze(1)
        k_pos = torch.arange(total_len, device=device).unsqueeze(0)
        allowed = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0) & key_valid[:, None, None, :]
        mask = torch.zeros((attention_mask.shape[0], 1, seq_len, total_len), dtype=dtype, device=device)
        return mask.masked_fill(~allowed, torch.finfo(dtype).min)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        cache=None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        logits_to_keep: int = 0,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds.")
        if cache is None:
            cache = past_key_values
        if use_cache is None:
            use_cache = cache is not None
        if inputs_embeds is None:
            inputs_embeds = self.emb(input_ids)

        bsz, seq_len, _ = inputs_embeds.shape
        device = inputs_embeds.device
        past_len = self._cache_seq_len(cache)
        total_len = past_len + seq_len
        if total_len > self.config.max_position_embeddings:
            raise ValueError(
                f"Sequence length {total_len} exceeds max_position_embeddings={self.config.max_position_embeddings}."
            )

        if position_ids is None:
            position_ids = torch.arange(past_len, total_len, device=device).unsqueeze(0).expand(bsz, -1)
        elif position_ids.dim() == 1:
            position_ids = position_ids.unsqueeze(0)
        position_ids = position_ids.to(device)

        head_dim = self.config.hidden_size // self.config.num_attention_heads
        cos, sin = _rope_cos_sin(position_ids, head_dim, self.config.rope_theta)

        # Attention mask: fast path (no mask, SDPA causal) vs general additive mask.
        attn_mask = None
        is_causal = False
        if attention_mask is not None:
            if attention_mask.dim() == 4:
                attn_mask = attention_mask
            elif past_len == 0 and seq_len > 1 and bool(attention_mask.all()):
                is_causal = True
            else:
                attn_mask = self._build_additive_mask(attention_mask, past_len, seq_len, inputs_embeds.dtype)
        else:
            if past_len == 0 and seq_len > 1:
                is_causal = True
            elif past_len > 0 and seq_len > 1:
                # Chunked prefill without an explicit mask: causal across past + current.
                ones = torch.ones((bsz, total_len), dtype=torch.long, device=device)
                attn_mask = self._build_additive_mask(ones, past_len, seq_len, inputs_embeds.dtype)

        presents = [] if use_cache else None
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config) if DynamicCache is not None else []

        x = inputs_embeds
        for layer_idx, block in enumerate(self.blocks):
            layer_past = None
            if use_cache:
                if isinstance(cache, (list, tuple)):
                    layer_past = cache[layer_idx] if layer_idx < len(cache) else None
                else:
                    layer_past = cache
            x, present = block(
                x, cos, sin, attn_mask=attn_mask, is_causal=is_causal, kv_cache=layer_past, layer_idx=layer_idx
            )
            if use_cache and presents is not None:
                presents.append(present)

        if use_cache and isinstance(cache, (list, tuple)):
            cache = tuple(presents) if presents is not None else None

        x = self.norm(x)
        logits = self.lm_head(x)
        if labels is None and isinstance(logits_to_keep, int) and logits_to_keep > 0:
            logits = logits[:, -logits_to_keep:, :]

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].float().contiguous()
            shift_labels = labels[..., 1:].contiguous().to(shift_logits.device)
            loss = F.cross_entropy(shift_logits.view(-1, self.config.vocab_size), shift_labels.view(-1), ignore_index=-100)

        try:
            return CausalLMOutputWithPast(loss=loss, logits=logits, cache=cache)
        except TypeError:  # transformers < 5 uses `past_key_values` in the output dataclass
            return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=cache)
