"""Tokenizer tests (no model weights needed).

These tests load ``tokenizer/tokenizer.json`` from the repository.  The same file
is published in the Hugging Face model repo as ``tokenizer.json``.
"""

from __future__ import annotations

from tokenizers import Tokenizer

PROMPT = "<|bahr:tawil|> <|rawi:م|>\n"
PROMPT_IDS = [36784, 15422, 95, 6032, 90, 76, 29, 269, 95, 33, 202]


def _load(tokenizer_file) -> Tokenizer:
    tok = Tokenizer.from_file(str(tokenizer_file))
    if hasattr(tok, "compile") and not hasattr(tok, "get_vocab_size"):
        return tok.compile()
    return tok


def test_vocab_size_and_special_tokens(tokenizer_file):
    tok = _load(tokenizer_file)
    assert tok.get_vocab_size() == 36864
    # every added special token encodes to one token and round-trips
    for token_id in range(36768, 36864):
        piece = tok.id_to_token(token_id)
        enc = tok.encode(piece, add_special_tokens=False)
        assert enc.ids == [token_id], (token_id, piece, enc.ids)
        assert tok.decode([token_id], skip_special_tokens=False) == piece


def test_prompt_header_ids_and_decode(tokenizer_file):
    tok = _load(tokenizer_file)
    enc = tok.encode(PROMPT, add_special_tokens=False)
    assert enc.ids == PROMPT_IDS
    assert tok.decode(enc.ids, skip_special_tokens=False) == PROMPT
    # skip_special_tokens=True drops <|bahr:...|> but keeps the rawi text (not a special token)
    assert tok.decode(enc.ids, skip_special_tokens=True) == " <|rawi:م|>\n"


def test_roundtrip_vocalized_and_unvocalized(tokenizer_file):
    tok = _load(tokenizer_file)
    samples = [
        "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ  بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ",
        "قال الوزير في مؤتمر صحفي إن الحكومة تعمل على تسريع وتيرة الإصلاحات.",
        "هٰذَا لٰكِنَّ بِهِۦ لَهُۥ وَالشَّمْسُ وَالْقَمَرِ",
        "سَمَنْدَلُ بَرْقَشٌ قَزْمَرَانُ",  # invented words (wug-like)
    ]
    for text in samples:
        ids = tok.encode(text, add_special_tokens=False).ids
        assert tok.decode(ids, skip_special_tokens=False) == text
        assert len(ids) > 0


def test_no_byte_level_fallback_on_arabic(tokenizer_file):
    tok = _load(tokenizer_file)
    # Raw byte tokens produced by the byte-level BPE are single characters (or byte-mapped glyphs)
    # in the low token range; check that Arabic letters / diacritics never land there.
    probe = "قَ قُ قِ قْ قَّ قُّ قِّ قً قٌ قٍ قًا هٰذَا بِهِۦ آمَالُ وَالشَّمْسُ فَتًى"
    ids = tok.encode(probe, add_special_tokens=False).ids
    vocab = tok.get_vocab()
    id_to_tok = {v: k for k, v in vocab.items()}
    suspicious = [i for i in ids if len(id_to_tok[i].encode("utf-8")) == 1 and i < 300]
    # Note: single-byte Arabic is impossible (Arabic is 2-byte UTF-8); flag if any single byte token is used
    # for Arabic letters. A few ASCII spaces (token id in byte range) may legitimately appear.
    bad = [i for i in suspicious if id_to_tok[i] not in (" ", "\n")]
    assert not bad, bad[:10]


def test_auto_tokenizer_from_model_dir_if_present(model_path):
    """If ARABIC_POETRY_MODEL points to a model folder, check the HF tokenizer loads it identically."""
    from pathlib import Path

    from transformers import AutoTokenizer

    if not Path(model_path).is_dir():
        return
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    ids = tok(PROMPT, add_special_tokens=False)["input_ids"]
    assert ids == PROMPT_IDS
    assert tok.decode(ids, skip_special_tokens=False) == PROMPT
    assert len(tok) == 36864
