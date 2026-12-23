"""Configuration for Sa'luk v2.5 (ArabicLLM, 127.4M parameters).

The architecture is a compact Llama-style decoder trained from scratch:
pre-norm RMSNorm, multi-head attention with interleaved RoPE (12 heads x 64 dim),
fused-gate SwiGLU FFN (d_ff=2048), tied input/output embeddings, context 1024.
"""

from __future__ import annotations

from transformers import PretrainedConfig


class ArabicLLMConfig(PretrainedConfig):
    """Hugging Face configuration for ``ArabicLLMForCausalLM``."""

    model_type = "arabic_llm"
    attribute_map = {
        "d_model": "hidden_size",
        "n_layers": "num_hidden_layers",
        "n_heads": "num_attention_heads",
        "d_ff": "intermediate_size",
        "max_seq_len": "max_position_embeddings",
    }

    def __init__(
        self,
        vocab_size: int = 36864,
        hidden_size: int = 768,
        num_hidden_layers: int = 14,
        num_attention_heads: int = 12,
        num_key_value_heads: int | None = None,
        intermediate_size: int = 2048,
        max_position_embeddings: int = 1024,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        hidden_act: str = "silu",
        attention_bias: bool = False,
        mlp_bias: bool = False,
        tie_word_embeddings: bool = True,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        pad_token_id: int = 0,
        unk_token_id: int = 3,
        **kwargs,
    ):
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads or num_attention_heads)
        self.intermediate_size = int(intermediate_size)
        self.max_position_embeddings = int(max_position_embeddings)
        self.rope_theta = float(rope_theta)
        self.rms_norm_eps = float(rms_norm_eps)
        self.hidden_act = hidden_act
        self.attention_bias = bool(attention_bias)
        self.mlp_bias = bool(mlp_bias)
        self.unk_token_id = int(unk_token_id)

        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        if self.num_key_value_heads != self.num_attention_heads:
            raise ValueError("ArabicLLM v2.5 uses full multi-head attention (num_key_value_heads == num_attention_heads).")

        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
