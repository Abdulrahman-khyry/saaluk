# Sa'luk (صعلوك) v2.5 — code and tools

English | [العربية](README.ar.md) | [Weights on Hugging Face](https://huggingface.co/alucardx2010/saaluk) | [Live demo](https://saaluk.streamlit.app/)

![Sa'luk](assets/saaluk-cover.png)

**Sa'luk v2.5** is a 127.4M-parameter Arabic classical poetry language model trained from scratch (`ArabicLLMForCausalLM`, Llama-style decoder-only, 14 layers, `d_model=768`, 12 heads, context 1,024), with a hybrid prosody-aware tokenizer (36,864 tokens), an **independent arud (prosody) verifier covering 16 meters**, and a **branched generation protocol** that searches, verifies and reranks candidates instead of trusting raw sampling. This repository is the code/tools package; the weights are a separate Hugging Face package (see [Variants and weights](#variants-and-weights)).

A real generated bayt (branched protocol, no lexicon, from `eval/results/branched_results.json` section `none`, meter mutaqarib (المتقارب), rawi ب, re-verified by the independent verifier):

> وَأَصْبَحَ فِي الْحَسْنِ مَا بَيْنَنَا &nbsp;&nbsp; وَكَمْ لَوْعَةٍ مِنْ أَصِيبِ الشَّغَبْ

That is branched search + verification + reranking, not one raw sample — and meaning is the model's current ceiling, as stated next.

**Try it live: [saaluk.streamlit.app](https://saaluk.streamlit.app/)** — poetry, chat, base completion and the standalone prosody verifier in one English interface. It runs on a free CPU instance with one model variant in memory at a time, so the first request in a tab loads its weights and generation can take 20–60 seconds; the verifier needs no weights and answers in milliseconds. A temporary mirror on the author's own machine is at [demo.saaluk.me](https://demo.saaluk.me/) and may be offline.

## Honest limits first

- **Semantics is the ceiling.** Sa'luk is good at form and style — vocalized Arabic, classical verse shape, sermon/heritage register — and weak at understanding: meaning gets tangled, facts are invented, logic is thin, repetition appears. At 127M parameters trained on a very small budget, its general intelligence is very weak next to any modern model. Treat it as a small open base to build on, not a smart assistant.
- **Raw one-shot generation is not prosodically reliable.** The branched protocol (sampling + independent verifier + reranking) is what raises meter/rhyme compliance; do not quote its results as raw accuracy.
- **Never trust generated factual, religious, heritage or historical claims.** It can hallucinate hadith-like wording, attributions and quotations. Not a knowledge base, and not for fatwa, medical, legal or factual use. It may also reproduce memorized classical verses — check quotations before publishing.
- **Scope:** fully vocalized classical poetry; the generation protocol covers 10 meters and 12 rawis (the verifier itself covers 16 meters). Not unvocalized prose, dialect, free verse or Nabati poetry. Context is 1,024 tokens. The chat variant can be factually wrong, repetitive or off-topic.

## Sample outputs

Real screenshots from running Sa'luk locally, with no cosmetic selection:

**Poetry — al-Tawil meter, rawi م, 4 bayts:**

![Poetry example](assets/examples/poetry-tawil.png)

**Chat — reply to «اهلا» with a list of Ramadan foods:**

![Chat example](assets/examples/chat-foods.png)

**Base — sermon-style completion from «اذكركم ونفسي بتقوى الله»:**

![Base example](assets/examples/base-sermon.png)

## What's in this repository

- **Architecture** compatible with Hugging Face `transformers` (`ArabicLLMForCausalLM`), same weight keys as training, plus the **independent prosody verifier** (`src/arabic_poetry/verifier.py`, 16 meters, Classical Khalil mode vs Strict generation mode, no heavy dependencies) and the **high-precision Nahw & diacritic integrity auditor** (`src/arabic_poetry/fluency.py` — surface syntax & vocalization rules, not a full semantic parser).
- **Branched generation pipeline** used in the 100-request experiment, multi-bayt poem extension, raw generation, and the local app's runtime preset (`runtime_config.json`).
- **Strict post-verifier filters by default** for iqwaa (الإقواء, unified rawi vowel/majra), itaa (الإيطاء, no repeated rhyme word) and ha-wasl (هاء الوصل) consistency, instead of reranking penalties only.
- **No bundled lexicon:** there is no `arabic_lexicon.txt` in the package; an external lexicon can be passed explicitly via `--use-lexicon --lexicon-path ...` or `ARABIC_LEXICON_PATH`.
- **ArudBench-OOD** (400 sealed tasks), component results, and the raw branched-search results.
- **Training, data-prep, filtering and tokenizer scripts** (paths sanitized) and the full [training recipe](TRAINING_RECIPE.md).
- **Local three-mode app source** (`app/`: poetry/chat/base; no weights, binaries or lexicon), **CLI** (`arabic-poetry`) and `pytest` tests.

## Results and verification

Verified during packaging (JSON records in [`eval/results/`](eval/results/README.md) + tests):

| Component | Result |
|---|---|
| Prosody verifier (current hardened v3 in CI) | Two modes: **Classical mode** (`allow_rare_zihafat=True`, includes rare Khalil zihafat like الشكل، كف مستفعِ لُ، الخبل، الوقص، الخزل) and **Strict generation mode** (`allow_rare_zihafat=False`, mainstream subset used in branched search & DPO). Committed CI suites: `test_verifier_redteam.py` (**100/100** classical verses across 16 meters + **50/50** single-bayt attacks + **6/6** poem attacks + **6/6** dual-mode rare-zihaf tests) and `test_fluency.py` (**100/100** classical zero-false-positive Nahw/diacritic checks). Measured latency on CPU: **~1.0–1.5 ms/bayt** (up from 0.2–0.28 ms/bayt in the simpler historical v2.5 snapshot in `eval/results/verifier_benchmark_results.json`, 227 cases: 187/187 valid, 39/40 broken) |
| Saved branched search (`branched_results.json`) | Historical v2.5 snapshot (200 requests: 100 with lexicon + 100 without, SHA-256 locked). Under the original packaging verifier all **200/200** matched target meter and rawi; under the current hardened Khalil rules (`test_branched_results.py`) **182/200** pass legacy lattice mode, **108/200** pass strict classical mode, and **105/200** pass strict generation mode (rawi still 200/200); mean tries 31.76 sadr / 21.27 ajuz with lexicon, 27.58 / 12.11 without |
| ArudBench-OOD | 400 tasks (80/80/100/60/80 across five suites), 64 held-out poets, held-out rhymes ظ/ض, 7/7 SHA-256 checksums valid; recorded PASS is for **benchmark construction and leakage isolation, not a model score** |
| Tokenizer (9 tests) | All PASS; lossless round-trip 392/392; byte fallback = 0; vocalized-poetry fertility 2.8911 tok/word vs 6.8626 for v2; 27.12 tok/bayt vs 64.37; unvocalized prose 100% identical to v2; rawi boundary 105/105 |
| Weights / export | 127,424,256 unique parameters; no NaN/Inf; full key/shape match; `emb.weight`/`lm_head.weight` tied; recomputed `val_sft_loss` 2.4975–2.4985 vs recorded 2.4977; bf16 export top-1 agreement 100% with fp32 original on a fixed probe (mean logit difference 0.033); KV-cache matches full inference within ~2e-6 in fp32 |

**Read the 100/100 correctly:** it is the **protocol success rate** — finding at least one bayt that passes the verifier and filters among many candidates — **not** single-shot model accuracy. Raw per-request records (`meter`, `rawi`, `found`, `good_sadrs`, `sadr_tries`, `ajuz_tries`) are in `eval/results/branched_results.json`; `branched_results_summary.json` documents its SHA-256, statistics and the re-verification rule. Max `sadr_tries = 128` and `good_sadrs ≤ 4` match the reference protocol (4 sadr loops / 2 ajuz loops, batch 32). Results were not regenerated during packaging; only the saved texts were re-verified. Author-reported older numbers without raw records in the archive (historical context only): earlier checkpoint 75/100 and 72/100 (with/without lexicon); Best-of-N 46 → 51 of 100; v2 base `val_bpb = 0.6962`, BLiMP-50 = 86%; direct metered generation ~11%.

## Variants and weights

Weights live in the separate Hugging Face package [alucardx2010/saaluk](https://huggingface.co/alucardx2010/saaluk), in self-contained `poetry/`, `base/` and `chat/` folders (each with `config.json`, architecture code, tokenizer and `generation_config.json`). No weights or raw data are in this code package.

| Folder | Source checkpoint | Role | Recorded step | Recorded validation loss |
|---|---|---|---:|---|
| `poetry/` | `v25_phase3_ep2.pt` | Vocalized classical poetry (primary variant) | 514 | `val_sft_loss=2.497725` |
| `base/` | `v25_phase2_r2_end.pt` | Raw text continuation, before Chat SFT | 514 | `val_loss=3.653783`, `m2_val_loss=2.508793` |
| `chat/` | `v25_chat_v2_ep3.pt` | General Arabic chat and Q&A | 1647 | `val_sft_loss=2.625385` |

```bash
# Example: download only the poetry folder (resulting path: models/saaluk/poetry)
hf download alucardx2010/saaluk --include "poetry/*" --local-dir models/saaluk
```

Loading, generation and KV-cache were tested on `transformers 5.27.1` + `tokenizers 0.23.3` and on `transformers 4.57.3` + `tokenizers 0.22.1` (with `torch 2.16.0+cpu`, Python 3.12, Windows). A compatibility path for `transformers` 4.44–4.55 exists in `load_model_and_tokenizer` (uses `torch_dtype` instead of `dtype`) but was not directly tested. Direct `transformers` use needs `trust_remote_code=True` and the prompt format below.

## Install

```bash
git clone https://github.com/Abdulrahman-khyry/saaluk.git
cd saaluk
pip install -e .            # or: pip install -r requirements.txt, then use PYTHONPATH=src
```

Requirements: Python ≥ 3.10, `torch>=2.1`, `transformers>=4.44`, `tokenizers>=0.19`, `safetensors>=0.4`.

## Quickstart (CLI)

### 0) Use as an MCP Server / AI Plugin (Claude, Cursor, Antigravity, Gemini CLI, VS Code — no model, no torch)

Give any LLM deterministic mastery over all 16 Khalil meters, Qafiya anatomy, and Classical Arabic Nahw/Sarf/diacritics verification via the zero-dependency stdio MCP server (`src/arabic_poetry/mcp_server.py`) and ready-to-install plugin bundle (`plugins/saaluk-arud/`):

```json
{
  "mcpServers": {
    "saaluk-arud-mcp": {
      "command": "python",
      "args": ["-m", "arabic_poetry.mcp_server"],
      "env": { "PYTHONUTF8": "1" }
    }
  }
}
```

It exposes 6 tools (`verify_bayt`, `verify_poem`, `scan_hemistich`, `diagnose_and_guide_repair`, `audit_nahw_and_sarf`, `list_meters_and_rules`), 2 guided prompts (`compose_classical_poem`, `repair_broken_verse`), and 2 reference resources (`arud://meters/all`, `arud://rules/nahw-sarf`). See [`plugins/saaluk-arud/README.md`](plugins/saaluk-arud/README.md) for zero-install standalone usage and client configs.

### 1) Prosody verification (no model, no GPU)

```bash
arabic-poetry verify \
  --sadr "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ" \
  --ajuz "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ" \
  --meter tawil --rawi ل
```

This prints the detected meter (tawil, الطويل), whether it matches the target, the tafail (التفعيلات) of each hemistich, and the verdict. Add `--json` for the full output (syllabic weights, tafail, ridf, edit/break distance, and more).

### 2) Generation

```bash
# a) Raw generation (single samples from the poetry model — meter not guaranteed)
arabic-poetry generate --model models/saaluk/poetry \
  --meter tawil --rawi م --mode raw --num-samples 2 --max-new-tokens 48 --seed 1
# b) One bayt, reference protocol (BranchedConfig defaults: batch 32, 4 sadr loops, 2 ajuz loops)
arabic-poetry generate --model models/saaluk/poetry \
  --meter kamil --rawi م --mode branched --seed 23
# c) Multi-bayt poem (default up to 4 bayts; unified rhyme, no iqwaa/itaa, ha-wasl consistent)
arabic-poetry generate --model models/saaluk/poetry \
  --meter basit --rawi ب --mode poem --num-bayts 4 --seed 7
```

Local-app settings instead of (b): add `--batch-size 32 --max-sadr-loops 6 --max-ajuz-loops 3` (batch 16 on CPU). Optional external lexicon (none bundled): add `--use-lexicon --lexicon-path /path/to/wordlist.txt`, or set `ARABIC_LEXICON_PATH`. Protocol defaults: `--batch-size 32 --max-sadr-loops 4 --max-good-sadrs 4 --max-ajuz-loops 2 --max-candidates 6 --max-new-tokens 24 --temperature 0.85 --top-p 0.95 --device auto --dtype auto --json`. Strict filters are **on by default** (`--strict-rhyme`); `--no-strict-rhyme` is a legacy mode that demotes iqwaa to a reranking penalty only and is not recommended. On CPU `--dtype auto` loads fp32 (faster than bf16 there); on GPU use bf16 + batch 32, with 6/3 loops for app settings or 4/2 for the reference protocol. Note `generate_raw` is raw generation from the poetry variant itself, not the app's `base` mode.

### 3) Re-run the 100-request experiment

```bash
# Default in this release: no lexicon (optional: --use-lexicon --lexicon-path /path/to/wordlist.txt)
arabic-poetry benchmark --model models/saaluk/poetry \
  --n-prompts 100 --seed 23 --batch-size 32 --out benchmark_no_lexicon.json
```

`benchmark` draws 100 random `(meter, rawi)` combinations with the original seed (23) and reports per request the chosen bayt, valid sadr count, try counts, etc. **The full 100-request run was not re-executed on CPU during packaging**; the author's saved results are raw in `eval/results/branched_results.json` and were machine re-verified (200/200). Re-run on GPU to reproduce.

### Python: verifier and generation

```python
from arabic_poetry.verifier import ArudVerifier

v = ArudVerifier()
r = v.evaluate_bayt(
    "وَلَقَدْ ذَكَرْتُكِ وَالرِّمَاحُ نَوَاهِلٌ",
    "مِنِّي وَبِيضُ الْهِنْدِ تَقْطُرُ مِنْ دَمِي",
    target_meter="kamil",   # kamil = الكامل
)
print(r.valid, r.detected_meter, r.detected_meter_ar, r.rawi, r.sadr_tafail, r.ajuz_tafail)
```

```python
from arabic_poetry.generation import (
    load_model_and_tokenizer, generate_branched_bayt, generate_poem,
    BranchedConfig, app_runtime_branched_config,
)

model, tokenizer = load_model_and_tokenizer("models/saaluk/poetry", device="auto", dtype="auto")

# Reference protocol: BranchedConfig() = 4 sadr loops / 2 ajuz loops / batch 32, no lexicon by default
res = generate_branched_bayt(model, tokenizer, meter="kamil", rawi="م", seed=23)
print(res.found)        # "sadr  ajuz" or None
print(res.candidates)   # every candidate that passed filtering
print(res.scores)       # logprob - rep_penalty per candidate

# Multi-bayt poem: strict_rhyme=True by default => hard rejection of iqwaa/itaa/ha-wasl violations
poem = generate_poem(model, tokenizer, meter="basit", rawi="ب", num_bayts=4, seed=7)
for bayt in poem["bayts"]:
    print(bayt)

# Local app settings (6 sadr loops, 3 ajuz loops, batch 32 on CUDA / 16 on CPU):
app_cfg = app_runtime_branched_config("cuda")
poem_app = generate_poem(model, tokenizer, meter="basit", rawi="ب", num_bayts=4,
                         config=app_cfg, seed=7, strict_rhyme=True)
```

`BranchedConfig.use_lexicon` defaults to `False`; for optional lexicon filtering pass `Lexicon(path)` with `use_lexicon=True`, or use `ARABIC_LEXICON_PATH` with the CLI. No lexicon ships in the package.

## Prompt format, meters and tokenizer

```
<|bahr:{meter}|> <|rawi:{rawi}|>\n{sadr}  {ajuz}\n{sadr}  {ajuz}\n...
```

- Sadr and ajuz are separated by **two spaces** (`"  "`); bayts by `\n`. Multi-bayt poems repeat the same header, then newline-separated bayts, up to the 1,024-token context.
- Protocol meters (10): `tawil` (الطويل), `kamil` (الكامل), `basit` (البسيط), `wafir` (الوافر), `mutaqarib` (المتقارب), `madid` (المديد), `hazaj` (الهزج), `ramal` (الرمل), `khafif` (الخفيف), `rajaz` (الرجز). The verifier itself covers 16 meters.
- Rawis (12): `م ب ر ل ن د ق ع س ت ح ف`.
- `<|bahr:tawil|>` is a single special token; `<|rawi:م|>` is **plain Arabic text**, not a special token — as in training. Do not decode with `skip_special_tokens=True` if you want to keep the meter tag.
- Vocabulary 36,864 = 32,768 base + 4,096 new (96 special + 652 grapheme-atomic + 3,348 prosodic-syllable tokens).

## Branched generation protocol

`BranchedConfig` defaults are the **reference protocol** (4 sadr batches, 2 ajuz batches, batch 32); the local app searches wider (6 sadr batches, 3 ajuz batches per sadr) with strict post-verifier filters. For each `(meter, rawi)` request:

1. **Generate sadrs:** batches (batch 32, up to 4 batches, max 24 new tokens, stop at `"  "` or `\n`, temperature 0.85, top-p 0.95).
2. **Filter sadrs:** ≥ 2 words, no `<|`, optional external lexicon, then `closest_meter_distance == 0` via the independent verifier. Collect up to 4 distinct sadrs.
3. **Branch ajuzs:** for each sadr, up to 2 batches × 32 ajuzs after `context + sadr + "  "`, requiring ≥ 2 words, no `<|`, not equal to the sadr, lexicon pass if enabled, `split_ok` (no word/tool cut at the boundary), then `evaluate_bayt(sadr, ajuz, target_meter=meter)` returning `valid and detected_meter == meter and rawi == rawi`. Collect up to 6 candidates.
4. **Rerank:** `mean token logprob(prompt + bayt) − rep_penalty`; highest wins. Poem mode adds penalties for repeated words across bayts and repeated earlier rhyme.
5. **Strict post-verifier filters (default in poem mode):** iqwaa — the rawi vowel/majra (`rawi_haraka`) must match the first accepted bayt, violators are rejected not reranked; itaa — the normalized rhyme word (`norm_word`) must not repeat inside the poem; ha-wasl — the pronoun-ha pattern in the rhyme stays consistent across bayts.

`strict_rhyme=False` (or `--no-strict-rhyme`) is a legacy compatibility option that turns iqwaa into a reranking penalty (weight 1.5) instead of rejection; not used by default.

## Runtime settings (local three-mode app)

Machine-readable version: [`runtime_config.json`](runtime_config.json).

| Mode | Checkpoint | Settings |
|---|---|---|
| **poetry** | `v25_phase3_ep2.pt` | Branched search: 6 sadr batches, 3 ajuz batches per sadr, batch 32 on CUDA / 16 on CPU, 24 tokens per hemistich, temp 0.85, top-p 0.95, no lexicon, verifier + strict iqwaa/itaa/ha-wasl filters + logprob − repetition-penalty reranking |
| **chat** (optional) | `v25_chat_v2_ep3.pt` | Single reply, no multi-turn context; prompt `[36780] + encode("\n" + text + "\n") + [36782] + encode("\n")`; temp 0.5, top-p 0.85, top-k 40, repetition_penalty 1.12 over the last 128 tokens, 4-gram no-repeat inside the reply only; default 256 tokens (16–512) |
| **base** (optional) | `v25_phase2_r2_end.pt` | Raw continuation of the prompt as-is, no header; temp 0.85, top-p 0.95, default 180 tokens (16–512), no lexicon/verifier/filters/repetition penalty, stop at EOS or the cap |

Device/dtype: `auto` → CUDA if present, else CPU; bf16 on CUDA when supported, else fp16; fp32 on CPU. Optional chat/base checkpoints lazy-load on first use on the same device/dtype; all three use KV-cache. Hugging Face `generation_config.json` defaults are for direct `generate()` calls and differ from the app: `poetry/` temp 0.85 / top-p 0.95; `chat/` temp 0.5, top-p 0.85, top-k 40, repetition_penalty 1.12, `no_repeat_ngram_size` 4, `max_new_tokens` 200; `base/` `do_sample=true`, temp 0.8, top-p 0.9, repetition_penalty 1.08. The headline poetry protocol needs the branched loop in this package, not one `generate()` call.

## Training and data summary

Full tables, losses, hardware, lessons and documented gaps: [`TRAINING_RECIPE.md`](TRAINING_RECIPE.md). Values absent from the archive are marked "not recorded" there rather than guessed.

| Phase | Data / steps | Key settings | Recorded validation |
|---|---|---|---|
| v2 base | ~2.017B tokens, 32k tokenizer; main stream 1,817,684,746 tokens including 26,787,550 (1.47%) machine-translated Arabic TinyStories, 0 in the 199,824,359-token cooldown and 0 in all v2.5 phases | Predecessor of v2.5 | — |
| v2.5 Phase 1 — continued pretraining | 500,000,000 tokens; 1,907 steps; mix quotas: FineWeb-2 Arabic 140M, Abu El-Khair news 60M, Arabic Wikipedia 50M, heritage 100M, vocalized literary prose 75M, commentary/lexicon/grammar 40M, prosody-verified poetry 35M | Vocab expanded 32,768 → 36,864; seq 1024 × micro 16 × accum 16; AdamW LR 1.5e-4 → 20% cosine floor; A100-SXM4-40GB, 6,021 s | STEP0 4.7301; 100M 3.6999; 250M 3.6340; final 500M **3.6051** |
| v2.5 Phase 2 — domain mid-training | 67,812,714 tokens: poetry 35,436,235 (52.3%), prose 19,763,410 (29.1%), modern replay 7,160,068 (10.6%), literary/commentary 5,453,001 (8.0%); 2 shuffled rounds (seeds 42, 1337) | LR 5e-5 → 5e-6; 262,144 tokens/step; A100, 514 recorded steps, 1,640 s | General/m2 gates: STEP0 3.6051/2.6898; `r1_end` 3.6464/2.5396; `r2_half` 3.6525/2.5181; `r2_end` 3.6538/2.5088 (`r1_half` not recorded) |
| v2.5 Phase 3 — poetry SFT | 16,449 train examples / 2,034,512 tokens; val 332 / 41,352; elite vocalized segments only, meaning pairs removed, Jahili poets upsampled 2× in train only | Seq 512 × micro 16 × accum 4; 2 epochs = 514 steps; dynamic padding; LR 1.2e-5 → 1.5e-6 | ep1 2.5196; ep2_half 2.5053; final `val_sft_loss=2.497725` (STEP0, ep1_half and exact hardware not recorded) |
| Chat SFT v1/v2 | v1 script recovered (settings similar to Phase 3); v2 raised the LR and cleaned the chat data | Only `v25_chat_v2_ep3.pt` metadata survives: step 1647, `val_sft_loss=2.625385`; v2 script, exact LR and cleaning details not recorded | v2 final 2.625385 |

Documented discrepancy, kept as-is: Phase-2 script arithmetic gives 512 steps for two rounds while the checkpoint records step 514; no confirmed cause is recorded, and the checkpoint step is authoritative. Lessons recorded in the recipe include: repeated/stagnating Phase-1 data slowed validation progress; raw one-shot poetry is far weaker than branched search + verifier + reranking; semantics is the ceiling at 127M.

## Data sources and licensing (no raw data shipped)

Scripts only name upstream sources; obtain each from its provider and comply with its terms. Full table in [`TRAINING_RECIPE.md` §10](TRAINING_RECIPE.md#10-data-sources-and-licensing-no-raw-data-shipped) and [`NOTICE`](NOTICE). In short: `HuggingFaceFW/fineweb-2` (`arb_Arab`, ODC-BY); `wikimedia/wikipedia` (`20231101.ar`, CC-BY-SA-3.0 + GFDL); `MoMonir/shamela_books_text_full` (permissive tag on the card, underlying book rights vary/unclear); `Abdou/arabic-tashkeel-dataset` (MIT per card, mixed origins in derived buckets); `arbml/Ashaar` (no explicit license on card); `MohamedRashad/arabic-billion-words` (Abu El-Khair, no explicit license on card); `Bayanat-Labs/open-arabic-books` (Hindawi; redistribution rights unclear); `ahmadsy/tashkeel-nano-1p1m` (diacritization model, check its card); `sboughorbel/tinystories_dataset_arabic` (English TinyStories generated with GPT-3.5/GPT-4 and machine-translated into Arabic; **v2 main pretraining only**, 26,787,550 tokens = 1.47% of the main stream, 0 in cooldown and v2.5 phases; no explicit license); `arabic_lexicon.txt` (777,848 words, source/license undocumented — **removed for good; optional external lexicon only**). All raw texts, `.bin` files, SFT files, validation sets and lexicons are **not included**.

## Documentation map

| Document | What it covers |
|---|---|
| [`README.ar.md`](README.ar.md) | Complete Arabic version of this README |
| [`TRAINING_RECIPE.md`](TRAINING_RECIPE.md) | Full training recipe: tables, losses, provenance, gaps, lessons, data-source licensing |
| [`eval/arudbench_ood/README.md`](eval/arudbench_ood/README.md) | ArudBench-OOD: 400 sealed tasks, suites, leakage guard, evaluator usage |
| [`eval/results/README.md`](eval/results/README.md) | Component results and the raw author-reported branched run, with caveats |
| [`scripts/README.md`](scripts/README.md) | Training/data-prep/tokenizer scripts: purposes, env vars, known non-runnable historical scripts |
| [`app/README.md`](app/README.md) | Local three-mode desktop app: run from source, API summary, honest limits in the UI |
| [`runtime_config.json`](runtime_config.json) / [`NOTICE`](NOTICE) | Machine-readable app runtime settings / license scope and per-source attribution |

## Repository structure

```
saaluk/
├── README.md / README.ar.md     # this file / complete Arabic version
├── TRAINING_RECIPE.md           # full training recipe + lessons + gaps
├── LICENSE / NOTICE / CITATION.cff / runtime_config.json
├── src/arabic_poetry/           # modeling, verifier.py (16 meters), generation.py, cli.py, lexicon.py, normalizer.py
├── tokenizer/                   # tokenizer.json (shair-hybrid-36k) + tokenizer_config.json
├── scripts/                     # convert_checkpoint.py; training/; data_prep/; tokenizer/
├── app/                         # local three-mode app source (sanitized; no weights/lexicon/binaries)
├── examples/                    # short runnable examples
├── eval/                        # arudbench_ood/ (sealed benchmark) + results/ (raw JSON results)
└── tests/                       # pytest; model tests need ARABIC_POETRY_MODEL set
```

## Tests

```bash
pip install -e ".[dev]"
pytest                                      # no-weights tests: verifier + lexicon + tokenizer + results
ARABIC_POETRY_MODEL=models/saaluk/poetry pytest   # plus model/generation tests (need local weights)
```

On PowerShell: `$env:ARABIC_POETRY_MODEL="models/saaluk/poetry"; pytest`. CI (`.github/workflows/tests.yml`) runs the full no-torch suite (`test_verifier.py`, `test_verifier_redteam.py`, `test_fluency.py`, `test_tokenizer.py`, `test_lexicon.py`, `test_arudbench.py`, `test_branched_results.py`) on Python 3.11 and 3.12; the model and generation tests need torch (and local weights for generation) and run locally.

## Checkpoint conversion

If you have the original `v25_phase3_ep2.pt` (a `{"model", "step", "val_sft_loss"}` dict, fp32, with tied `lm_head.weight`):

```bash
python scripts/convert_checkpoint.py \
  --checkpoint /path/to/v25_phase3_ep2.pt \
  --output-dir /path/to/saaluk/poetry
```

The script checks keys, shapes, non-finite values and tying, drops the duplicate `lm_head.weight` (tied to `emb.weight`), converts to bf16 (or `--dtype fp32`), and writes `model.safetensors` with metadata (step, loss, source SHA-256) plus `config.json`. Then copy `tokenizer.json`, `tokenizer_config.json`, `configuration_arabic_llm.py`, `modeling_arabic_llm.py` (and the matching `generation_config.json`) into the output folder. Architecture state-dict shapes: `emb.weight` (36864, 768, tied with `lm_head.weight`); per block `blocks.{0..13}.`: `norm1.weight` (768,), `attn.qkv.weight` (2304, 768), `attn.o_proj.weight` (768, 768), `norm2.weight` (768,), `mlp.w_gate_up.weight` (4096, 768, SwiGLU), `mlp.w_down.weight` (768, 2048); final `norm.weight` (768,).

## License

The code package (this repository) and the weights package (Hugging Face) are **separate packages with separate licenses** — do not conflate them.

| Part | License |
|---|---|
| Code: `src/`, `app/`, `scripts/`, `tests/`, `examples/` | **AGPL-3.0-or-later** — full official text in [`LICENSE`](LICENSE) |
| Evaluation/benchmark: `eval/` (ArudBench-OOD and its results) | **CC-BY-NC-SA-4.0** — text in `eval/arudbench_ood/LICENSE` |
| Tokenizer: `tokenizer/` | **CC-BY-NC-SA-4.0** |
| Documentation: this file, `README.ar.md`, `TRAINING_RECIPE.md` and other docs | **CC-BY-NC-SA-4.0** |
| Model weights on Hugging Face (`base/`, `poetry/`, `chat/` folders and model card) | **CC-BY-NC-SA-4.0** |
| Raw third-party datasets (not included) | Covered by neither license — see the source table in `TRAINING_RECIPE.md` and `NOTICE` |

## Citation

```bibtex
@misc{arabic_poetry_v25,
  title        = {Sa'luk v2.5: A 127M From-Scratch Arabic Poetry LM with a Hybrid Prosodic Tokenizer and Independent Arud Verifier},
  author       = {alucardx2010},
  year         = {2026},
  howpublished = {GitHub: \url{https://github.com/Abdulrahman-khyry/saaluk}},
  note         = {Weights: \url{https://huggingface.co/alucardx2010/saaluk}}
}
```
