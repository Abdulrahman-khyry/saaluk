"""Generation pipeline smoke tests (model tests skipped unless ARABIC_POETRY_MODEL is set)."""

from __future__ import annotations

import inspect

from arabic_poetry.generation import (
    BranchedConfig,
    app_runtime_branched_config,
    build_prompt,
    generate_branched_bayt,
    generate_poem,
    generate_raw,
    parse_bayts_from_text,
    poem_rhyme_ok,
    run_branched_benchmark,
)
from arabic_poetry.verifier import ArudVerifier


def test_build_prompt_and_parse_bayts():
    assert build_prompt("tawil", "م") == "<|bahr:tawil|> <|rawi:م|>\n"
    text = "وَكَمْ لَهُمْ فِي الْبَدْرِ  بَرِيدٌ\nسطر بلا فاصل\nثَانِي بَيْتٍ  آخَرُ"
    bayts = parse_bayts_from_text(text)
    assert bayts == ["وَكَمْ لَهُمْ فِي الْبَدْرِ  بَرِيدٌ", "ثَانِي بَيْتٍ  آخَرُ"]
    assert parse_bayts_from_text(text, max_bayts=1) == ["وَكَمْ لَهُمْ فِي الْبَدْرِ  بَرِيدٌ"]


def test_app_runtime_generation_defaults():
    """Runtime preset, optional-lexicon default and hard poem guards match docs."""
    default_cfg = BranchedConfig()
    assert (default_cfg.max_sadr_loops, default_cfg.max_ajuz_loops, default_cfg.batch_size) == (4, 2, 32)
    assert default_cfg.use_lexicon is False  # no lexicon bundled

    gpu = app_runtime_branched_config("cuda")
    cpu = app_runtime_branched_config("cpu")
    assert (gpu.max_sadr_loops, gpu.max_ajuz_loops, gpu.batch_size) == (6, 3, 32)
    assert (cpu.max_sadr_loops, cpu.max_ajuz_loops, cpu.batch_size) == (6, 3, 16)
    for cfg in (gpu, cpu):
        assert (cfg.max_good_sadrs, cfg.max_candidates, cfg.max_new_tokens) == (4, 6, 24)
        assert (cfg.temperature, cfg.top_p, cfg.use_lexicon) == (0.85, 0.95, False)

    raw_params = inspect.signature(generate_raw).parameters
    assert raw_params["temperature"].default == 0.85
    assert raw_params["top_p"].default == 0.95

    # Poem-level iqwaa + itaa are hard rejections by default.
    assert inspect.signature(generate_poem).parameters["strict_rhyme"].default is True
    assert inspect.signature(run_branched_benchmark).parameters["use_lexicon"].default is False


def test_poem_rhyme_policy_hard_iqwaa_and_itaa():
    verifier = ArudVerifier()
    # Same rawi vowel (kasra on ب): accepted.
    assert poem_rhyme_ok(
        "سطر الْقَلْبِ", "ب", set(), target_haraka="kasra", verifier=verifier,
    )
    # Iqwaa: first bayt had kasra, candidate has damma -> hard rejection by default.
    assert not poem_rhyme_ok(
        "سطر الْكِتَابُ", "ب", set(), target_haraka="kasra", verifier=verifier,
    )
    # Legacy opt-out only affects iqwaa, not itaa.
    assert poem_rhyme_ok(
        "سطر الْكِتَابُ", "ب", set(), target_haraka="kasra",
        strict_rhyme=False, verifier=verifier,
    )
    # Itaa: normalized final rhyme word already used -> rejected even in legacy mode.
    assert not poem_rhyme_ok(
        "سطر الْكِتَابِ", "ب", {"كتاب"}, target_haraka="kasra", verifier=verifier,
    )
    assert not poem_rhyme_ok(
        "سطر الْكِتَابِ", "ب", {"كتاب"}, target_haraka="kasra",
        strict_rhyme=False, verifier=verifier,
    )
    # Ha-wasl consistency: pronoun-ha ending must match the poem target.
    assert not poem_rhyme_ok(
        "سطر كِتَابُهُ", "ب", set(), target_ha_wasl=False, target_haraka="damma",
        verifier=verifier,
    )


def test_generate_raw_runs(loaded_model):
    model, tokenizer = loaded_model
    results = generate_raw(
        model, tokenizer, meter="tawil", rawi="م", num_bayts=1, num_samples=2,
        max_new_tokens=12, temperature=0.85, top_p=0.95, seed=11,
    )
    assert len(results) == 2
    for r in results:
        assert r["meter"] == "tawil" and r["rawi"] == "م"
        assert isinstance(r["raw_text"], str) and r["completion_tokens"] <= 12
        for bayt in r["bayts"]:
            assert "  " in bayt


def test_generate_branched_tiny_runs(loaded_model):
    """Tiny protocol budget: exercises sampling, verifier filters, branching and reranking.

    With only 2 sadr samples and 10 tokens a valid bayt is usually not found, so we
    assert on the pipeline bookkeeping rather than requiring ``found``.
    """
    model, tokenizer = loaded_model
    verifier = ArudVerifier()
    cfg = BranchedConfig(
        batch_size=2, max_sadr_loops=1, max_good_sadrs=1, max_ajuz_loops=1,
        max_candidates=1, max_new_tokens=10, use_lexicon=False,
    )
    res = generate_branched_bayt(
        model, tokenizer, meter="kamil", rawi="م", verifier=verifier, config=cfg, seed=3,
    )
    assert res.meter == "kamil" and res.rawi == "م"
    assert res.sadr_tries >= 1
    if res.found is not None:
        sadr, ajuz = res.found.split("  ", 1)
        check = verifier.evaluate_bayt(sadr, ajuz, target_meter="kamil")
        assert check.valid and check.detected_meter == "kamil" and check.rawi == "م"
        assert res.found in res.scores
        assert selected_is_max(res.scores) == res.found


def selected_is_max(scores: dict[str, float]) -> str:
    return max(scores, key=lambda k: scores[k])
