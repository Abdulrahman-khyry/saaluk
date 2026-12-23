"""Model loading / equivalence tests (skipped unless ARABIC_POETRY_MODEL is set)."""

from __future__ import annotations

import torch


def test_model_architecture_and_tied_weights(loaded_model):
    model, _ = loaded_model
    assert model.__class__.__name__ == "ArabicLLMForCausalLM"
    cfg = model.config
    assert (cfg.vocab_size, cfg.hidden_size, cfg.num_hidden_layers, cfg.num_attention_heads) == (36864, 768, 14, 12)
    assert cfg.intermediate_size == 2048
    assert cfg.max_position_embeddings == 1024
    assert model.lm_head.weight is model.emb.weight
    assert model.lm_head.weight.data_ptr() == model.emb.weight.data_ptr()
    unique = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())
    assert unique == 127_424_256


def test_forward_shapes_and_finiteness(loaded_model):
    model, tokenizer = loaded_model
    ids = tokenizer("<|bahr:tawil|> <|rawi:م|>\n", return_tensors="pt", add_special_tokens=False).input_ids
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False)
    assert out.logits.shape == (1, ids.shape[1], 36864)
    assert torch.isfinite(out.logits.float()).all()


def test_kv_cache_matches_full_forward(loaded_model):
    model, tokenizer = loaded_model
    ids = tokenizer(
        "<|bahr:kamil|> <|rawi:م|>\nإِنَّ الْمُرَبَّعِ فِي السَّمَا",
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids
    total_len = ids.shape[1]
    assert total_len > 14
    with torch.no_grad():
        full = model(input_ids=ids, use_cache=False).logits
        first = model(input_ids=ids[:, :7], use_cache=True)
        assert first.cache.get_seq_length() == 7
        second = model(input_ids=ids[:, 7:], cache=first.cache, use_cache=True)
    assert second.cache.get_seq_length() == total_len
    max_diff = (second.logits[:, -1].float() - full[:, -1].float()).abs().max().item()
    assert max_diff < 2e-2  # fp32 class on fp32 weights is ~1e-6; bf16 weights ~1e-2


def test_generate_greedy_deterministic(loaded_model):
    model, tokenizer = loaded_model
    ids = tokenizer("<|bahr:tawil|> <|rawi:م|>\n", return_tensors="pt", add_special_tokens=False).input_ids
    with torch.no_grad():
        out1 = model.generate(ids, max_new_tokens=8, do_sample=False, pad_token_id=0, eos_token_id=2)
        out2 = model.generate(ids, max_new_tokens=8, do_sample=False, pad_token_id=0, eos_token_id=2)
    assert out1.shape[0] == 1 and out1.shape[1] <= ids.shape[1] + 8
    assert torch.equal(out1, out2)


def test_labels_loss_matches_manual(loaded_model):
    model, tokenizer = loaded_model
    ids = tokenizer(
        "<|bahr:tawil|> <|rawi:م|>\nوَلَقَدْ ذَكَرْتُكِ وَالرِّمَاحُ نَوَاهِلٌ",
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids
    labels = ids.clone()
    labels[labels == 0] = -100
    with torch.no_grad():
        out = model(input_ids=ids, labels=labels, use_cache=False)
        manual = torch.nn.functional.cross_entropy(
            out.logits[:, :-1].float().reshape(-1, out.logits.shape[-1]),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
        )
    assert out.loss is not None
    assert abs(out.loss.item() - manual.item()) < 1e-4
