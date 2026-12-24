# Training Recipe — Sa'luk v2.5 (127.4M)

This recipe reconstructs the v2.5 training run from the real scripts, archived
logs, the Phase-3 data report/stats, and checkpoint metadata recovered during
packaging. **No raw corpora, tokenized `.bin` files, SFT JSONL data, lexicons or
weights are redistributed in this repository.** The scripts under `scripts/`
are sanitized historical references; private workstation/Colab paths and the
private model importer were replaced. Where a value is absent from the archive
it is marked **not recorded in the archive** rather than guessed.

## 1. Model and tokenizer

| Item | Value |
|---|---|
| Architecture | `ArabicLLMForCausalLM` — Llama-style decoder-only, trained from scratch in PyTorch |
| Parameters | 127,424,256 unique (tied input/output embeddings; 99,112,704 non-embedding) |
| Layers / width / heads | 14 layers, `d_model=768`, 12 heads (`head_dim=64`, full MHA, no GQA) |
| FFN | SwiGLU fused gate+up, `intermediate_size=2048` |
| Norm / position | RMSNorm (`eps=1e-6`, fp32), interleaved RoPE, `rope_theta=10000`, context 1,024 |
| Vocabulary | 36,864 tokens (mod 64 = 0), hybrid prosody-aware BPE (`tokenizer-shair-hybrid-36k`) |
| Tokenizer structure | 32,768 base tokens preserved from v2 + 4,096 new tokens: 96 special + 652 grapheme-atomic + 3,348 prosodic-syllable tokens |
| Predecessor | v2: ~2.017B tokens, 32k tokenizer; see the TinyStories provenance correction below |

**TinyStories provenance correction (2026-12-24).** The v2 main pretraining
stream contained 1,817,684,746 tokens, including **26,787,550 tokens (1.47%)**
from `sboughorbel/tinystories_dataset_arabic`, subsampled from an
80,000,096-word raw slice. Per project records, the source is English
TinyStories generated with GPT-3.5/GPT-4 and machine-translated into Arabic
(NLLB-3B). It contributed **0 tokens** to the 199,824,359-token cooldown and
was not part of the v2.5 Phase-1, Phase-2, or Phase-3 mixes. Earlier release
text incorrectly described this dataset as excluded.

Prompt/completion format for poetry and SFT:
`<|bahr:{meter}|> <|rawi:{rawi}|>\n{sadr}  {ajuz}\n{sadr}  {ajuz}\n...` + EOS.
Two spaces separate sadr and ajuz; `<|bahr:...|>` is one special token while
`<|rawi:...|>` is plain Arabic text, as in training.

## 2. Checkpoint metadata (verified by loading the original `.pt` files)

| Checkpoint | Role | Recorded step | Recorded validation metric |
|---|---|---:|---|
| `v25_phase2_r2_end.pt` | End of Phase 2; source checkpoint for `base/` (original `.pt` not in this repository) | 514 | `val_loss=3.6537831723690033`, `m2_val_loss=2.508792970329523` |
| `v25_phase3_ep2.pt` | Phase 3 poetry SFT; source checkpoint for `poetry/` (original `.pt` not in this repository) | 514 | `val_sft_loss=2.4977253618694486` |
| `v25_chat_v2_ep3.pt` | Chat SFT v2; source checkpoint for `chat/` (original `.pt` not in this repository) | 1647 | `val_sft_loss=2.6253847694396972` |

These metadata values were read from the checkpoint dictionaries; none of the
three `.pt` files is included in this repository; the converted bf16
weights are published in the separate Hugging Face package
(`alucardx2010/saaluk`).

## 3. Phase 1 — continued pretraining (500M tokens)

Source script: `scripts/training/phase1_continued_pretrain.py` (sanitized from
the archived `v25_phase1.py`); gate losses below are from the training records.

| Item | Value |
|---|---|
| Start checkpoint | `pre_cooldown_6933.pt` from v2 (32,768-row embeddings) |
| Embedding surgery | Tied table expanded 32,768 → 36,864 rows; old rows preserved; new rows = per-column mean + 0.1 × std × N(0,1), seed 0 |
| Training data | 500,000,000 tokens from `train_phase1.bin` (uint16 token IDs) |
| Validation data | 3,036,991 tokens from `val_h36k.bin` |
| Batch shape | seq 1,024 × micro 16 × accum 16 = 262,144 tokens/step |
| Steps | 1,907 steps total |
| Optimizer | AdamW, betas (0.9, 0.95), weight_decay 0.0, grad-clip 1.0, bf16 autocast |
| LR schedule | linear warmup over 2% of steps, then cosine decay from peak 1.5e-4 to a 20% floor (3e-5) |
| Hardware | NVIDIA A100-SXM4-40GB; 6,021 seconds total for the 1,907 steps (~3.16 s/step) |
| Evaluation | 64 batches of 8 × 1,024 tokens from general `val_h36k.bin`; gates at steps 382 (100M), 954 (250M), 1907 (500M) |

**Recorded validation losses**

| Gate | Step | `val_loss` |
|---|---:|---|
| STEP0 | 0 | 4.7301 |
| 100m | 382 | 3.6999 |
| 250m | 954 | 3.6340 |
| 500m | 1907 | 3.6051 (`3.605135597288609`) |

**Phase-1 data quota manifest** (from `build_one_billion_mix.py`, 500M tokens per phase):

| Source bucket | Tokens per 500M phase |
|---|---:|
| FineWeb-2 Arabic | 140M |
| Abu El-Khair news (`arabic-billion-words`) | 60M |
| Arabic Wikipedia | 50M |
| Heritage literary/historical (Shamela etc.) | 100M |
| Vocalized literary prose | 75M |
| Commentary / lexicon / grammar | 40M |
| Prosody-verified poetry | 35M |

The builder could fill part of the vocalized-prose quota with automatically
diacritized Hindawi prose (via `diacritize_hindawi.py`) when available; the
exact final share of Hindawi in the run is not recorded in the archive.

## 4. Phase 2 — domain mid-training (67.8M-token mix, 2 shuffled rounds)

Source script: `scripts/training/phase2_domain_midtrain.py` (sanitized from the
approved `script.py`). Data builders: `build_m2_mix.py` (earlier 45/25/15/15
draft) and `build_m2_mix_v2.py` (final mix used for the 67.8M manifest).

| Item | Value |
|---|---|
| Start checkpoint | `v25_phase1_500m.pt` |
| Mix manifest | 67,812,714 tokens: poetry 35,436,235 (52.3%), prose 19,763,410 (29.1%), modern replay 7,160,068 (10.6%), literary/commentary 5,453,001 (8.0%) |
| Tokenized stream | `m2_mix_train_h36k.bin` (uint16), 2 rounds with independent global sequence shuffles (seeds 42 and 1337) |
| Validation | General `val_h36k.bin` (64 × 8 × 1,024 windows) + 512 held-out m2 sequences (~0.52M tokens, split by seed 0) |
| Batch shape | seq 1,024 × micro 16 × accum 16 = 262,144 tokens/step |
| Steps | 514 recorded (1,640 seconds total). Script arithmetic gives 256 steps/round = 512 total, while **`v25_phase2_r2_end.pt` records step 514** — a 2-step provenance discrepancy kept as documented; no confirmed cause is recorded, and the checkpoint step is the authoritative figure |
| Optimizer | AdamW, betas (0.9, 0.95), weight_decay 0.0, grad-clip 1.0, bf16 |
| LR schedule | peak 5e-5 → floor 5e-6, linear warmup `max(30, int(STEPS*0.06))` steps, then cosine |
| Gates | `r1_half`, `r1_end`, `r2_half`, `r2_end` |
| Hardware | NVIDIA A100; 1,640 seconds wall time for the 514 steps |

**Recorded validation losses**

| Gate | Step | `val_loss` (general) | `m2_val_loss` |
|---|---:|---:|---:|
| STEP0 | 0 | 3.6051 | 2.6898 |
| `r1_half` | ~128 | not recorded | not recorded |
| `r1_end` | ~256 | 3.6464 | 2.5396 |
| `r2_half` | ~384 | 3.6525 | 2.5181 |
| `r2_end` | 514 (checkpoint) | 3.653783 | 2.508793 |

## 5. Phase 3 — poetry SFT (elite classical segments, 2 epochs)

Source scripts: `scripts/training/phase3_poetry_sft.py` (sanitized from
`v25_phase3.py`), `scripts/data_prep/build_sft.py` (archived draft builder;
see note below), `phase3_stats.json` (real archived stats), and the Phase-3
report.

**Final data decision** (reported in the archive's `report.md` / `stats.json`):
elite-only vocalized segments, **meaning pairs removed entirely**, Jahili poets
upsampled 2× in the training split only.

| Item | Value |
|---|---|
| Start checkpoint | `v25_phase2_r2_end.pt` |
| Raw elite segments | 16,615 segments / 2,053,799 tokens |
| Split | train base 16,283 examples / 2,012,447 tokens before upsampling; val 332 / 41,352 tokens |
| Jahili 2× upsample (train only) | +166 examples (زهير 98, امرؤ القيس 52, عنترة 16) / +22,065 tokens |
| Final train / val | 16,449 examples (16,283 + 166 upsampled) / 2,034,512 tokens (2,012,447 + 22,065); val 332 examples / 41,352 tokens; avg length 127.28 tokens; max 512 |
| Poets (18) | ابن الرومي, الشريف الرضي, أحمد شوقي, البحتري, أبو العلاء المعري, أبو تمام, لسان الدين بن الخطيب, المتنبي, حافظ إبراهيم, الفرزدق, جرير, بهاء الدين زهير, أبو فراس الحمداني, حسان بن ثابت, ابن زيدون, زهير بن أبي سلمى, امرؤ القيس, عنترة بن شداد. **Missing: الأخطل** |
| Batch shape | seq cap 512 × micro 16 × accum 4 = 64 examples/step; dynamic padding to batch max rounded up to multiple of 8 |
| Epochs / steps | 2 epochs; 257 steps/epoch = 514 total |
| Optimizer | AdamW, betas (0.9, 0.95), weight_decay 0.0, grad-clip 1.0, bf16 autocast |
| LR schedule | peak 1.2e-5 → floor 1.5e-6, warmup 5%, cosine decay |
| Shuffle | `random.Random(42 + epoch*1000)` → seeds 42 (epoch 1) and 1042 (epoch 2) |
| Hardware | Script asserts a bf16-native L4/A100-class GPU and forbids G4/T4; the actual GPU used for this run is not recorded in the archive |
| Loss | Cross-entropy shifted by one token; `-100` labels ignored (pair masking existed only in the draft) |
| Gates | `ep1_half` (step 128), `ep1` (257), `ep2_half` (385), `ep2` (514); rolling checkpoint every 10 minutes |

**Recorded validation SFT loss**

| Gate | Step | `val_sft_loss` |
|---|---:|---:|
| STEP0 | 0 | not recorded |
| `ep1_half` | 128 | not recorded |
| `ep1` | 257 | 2.5196 |
| `ep2_half` | 385 | 2.5053 |
| `ep2` | 514 | **2.49772536** (checkpoint metadata) |

**Draft vs final SFT data:** The recovered `build_sft.py` builds the earlier
draft with 4,859 “meaning” pairs (679,364 tokens, ~24.9%) plus elite segments.
The report itself flags that those pairs were prose context/introductions, not
true meaning annotations of the linked (often unvocalized) bayt. The final
decision was to **drop all pairs** and use elite vocalized segments only, with
Jahili 2× upsample in train. `scripts/data_prep/build_sft.py` is retained as a
draft provenance script and is marked accordingly.

## 6. Chat SFT v1 / v2

**v1 (recovered script: `scripts/training/chat_sft_v1.py`)** starts from
`v25_phase2_r2_end.pt` and otherwise mirrors the Phase-3 SFT schedule: seq 512,
micro 16, accum 4, 2 epochs, dynamic padding, AdamW 1.2e-5 → 1.5e-6 with 5%
warmup, betas (0.9, 0.95), bf16, half/full-epoch gates. Data paths point to
`chat_train.jsonl` / `chat_val.jsonl` (not included). The chat prompt template
used by inference is:
`[36780] + encode("\n" + user_text + "\n") + [36782] + encode("\n")`.

**v2 (`v25_chat_v2_ep3.pt`)**: only checkpoint metadata (step 1647,
`val_sft_loss=2.62538477`) and the project note that v2 **raised the learning
rate and cleaned the chat data relative to v1** survive in the archive. The v2
script, exact LR values, cleaning criteria, token/example counts, epochs and
hyperparameters are not recorded in the archive. The 1647 steps are
also not reproduced by the recovered v1 script (514 steps at 64 examples/step
for 16,449 examples), confirming that v2 used a different configuration.
The original chat checkpoint `.pt` is not included in this code package;
its converted bf16 weights are published in the separate Hugging Face
package (`alucardx2010/saaluk`), in the self-contained `chat/` folder with
its code/config.

## 7. Checkpoint lineage

```
v2 model (~2.017B tokens, 32k vocab)
  └─ pre_cooldown_6933.pt
       └─ Phase 1: 500M continued pretraining, vocab 32,768 → 36,864
            └─ v25_phase1_500m.pt
                 └─ Phase 2: 67.8M m2 mid-training × 2 rounds
                      └─ v25_phase2_r2_end.pt  (serves as base mode)
                           ├─ Phase 3 poetry SFT (2 epochs)
                           │    └─ v25_phase3_ep2.pt  (poetry weights)
                           └─ Chat SFT v1 … v2 (configs partly missing)
                                └─ v25_chat_v2_ep3.pt  (optional chat mode)
```

## 8. Provenance, logging gaps and what was not re-run

- Phase 1: all four gate losses are recorded (STEP0 4.7301, 100M 3.6999,
  250M 3.6340, 500M 3.6051 at step 1907; 6,021 seconds on A100-SXM4-40GB).
  The exact Hindawi share of the vocalized-prose quota is not recorded.
- Phase 2: A100, 514 steps, 1,640 seconds; gate losses are recorded for
  STEP0, `r1_end`, `r2_half` and `r2_end` (see section 4); `r1_half` is not
  recorded. Script arithmetic gives 512 steps for two rounds while the
  checkpoint records step 514 — the discrepancy is documented as-is, with no
  confirmed cause; the checkpoint metadata is authoritative.
- Phase 3: `ep1` (2.5196), `ep2_half` (2.5053) and final `ep2`
  (`val_sft_loss=2.49772536`, step 514) are recorded; STEP0 and `ep1_half`
  gate losses and the exact GPU model are not recorded in the archive.
- Chat v2 script, log, LR/data-cleanup details and most v1 metrics are not
  recorded in the archive. The v1 script is the only recovered chat
  training script.
- No training run was re-executed during release packaging. Weight metadata
  and validation loss for Phase 3 were checked on CPU against the original
  checkpoint; component results (tokenizer, verifier, benchmark construction)
  and the raw saved branched requests were re-verified as documented in
  `eval/results/README.md`.

## 9. Lessons learned

1. **LR and data cleanup mattered for Chat SFT v2 vs v1.** Raising the learning
   rate and cleaning the chat data were the reported changes between v1 and
   v2; v2 produced the shipped optional chat checkpoint (`v25_chat_v2_ep3.pt`,
   step 1647, val SFT loss 2.6254). Exact v2 values are not recorded in the archive — do not copy v1
   hyperparameters blindly.
2. **Repeated/stagnating Phase-1 data produced slow or stalled validation
   progress.** Phase-1 `val_loss` moved 4.7301 → 3.6999 (100M) → 3.6340 (250M),
   with long plateaus noted alongside repeated/low-diversity data in the mix;
   deduplication, cleanup and mix rebalancing were needed. Quantified
   repetition rates/per-source diagnostics are not preserved in the archive.
3. **Raw one-shot poetry is far weaker than branched generation + verifier +
   candidate roster/rerank.** The model's raw prior does not reliably respect
   meter/rhyme; the reported 100/100 is a **protocol success rate** from
   rejection sampling with independent prosodic verification and log-probability
   reranking, not single-shot accuracy. The saved raw results confirm the
   protocol consumes many candidates (means 31.76 sadr / 21.27 ajuz tries with
   the lexicon; 27.58 / 12.11 without it). Do not quote 100/100 as raw-model
   accuracy.
4. **At 127M parameters, semantics is the ceiling.** Correct meter and rhyme do
   not imply coherent meaning; outputs can be repetitive, disjoint or trivial.
   Keep the verifier and filters, and treat generated poetry as a draft.
5. **Never trust generated religious, heritage, historical or factual claims.**
   The model is a small classical-poetry language model, not a knowledge base
   or authority; it can hallucinate hadith/religious wording, attributions,
   historical claims or quotes. Do not use it for fatwa, medical, legal or
   factual advice, and check quotations/memorization before publishing.

## 10. Data sources and licensing (no raw data shipped)

| Source (Hugging Face unless noted) | Used in scripts for | Card/license status | Redistributed here? |
|---|---|---|---|
| `HuggingFaceFW/fineweb-2` (`arb_Arab`) | Phase-1 modern Arabic prose (140M quota) | ODC-BY | No |
| `wikimedia/wikipedia` (`20231101.ar`) | Phase-1 encyclopedia (50M quota) | CC-BY-SA-3.0 + GFDL | No |
| `MoMonir/shamela_books_text_full` | Phase-1 heritage bucket (100M quota) | Permissive license tag on the dataset card; underlying book rights vary/unclear | No |
| `Abdou/arabic-tashkeel-dataset` | Vocalized text in Phase-1 prose/commentary buckets | MIT per card (mixed origins exist in derived buckets) | No |
| `arbml/Ashaar` | Poetry/diacritization/verification pipelines | No explicit license on card | No |
| `MohamedRashad/arabic-billion-words` (Abu El-Khair) | Phase-1 news (60M quota) | No explicit license on card | No |
| `Bayanat-Labs/open-arabic-books` (Hindawi) | Optional diacritized literary prose | Hindawi free-book terms; redistribution rights unclear | No |
| `ahmadsy/tashkeel-nano-1p1m` | Diacritization model used by `diacritize_hindawi.py` | Check upstream model card | No |
| `sboughorbel/tinystories_dataset_arabic` | Machine-translated Arabic TinyStories; **included in v2 main pretraining only**: 26,787,550 tokens (1.47% of the main stream; 0 in cooldown and v2.5 phases) | No explicit license | No |
| `arabic_lexicon.txt` (777,848 words) | Earlier optional lexicon filter | Source/license undocumented | **No — removed; optional external lexicon only** |

Raw datasets, validation corpora, tokenized binaries and the lexicon are
intentionally excluded from the release packages. Scripts that reference
upstream datasets only name them; users must obtain them from the original
providers and comply with their terms.

## 11. License of this release

| Part | License |
|---|---|
| Code: `src/`, `app/`, `scripts/`, `tests/`, `examples/` | **AGPL-3.0-or-later** (`LICENSE` in the repository root) |
| Evaluation/benchmark: `eval/` (ArudBench-OOD and its results) | **CC-BY-NC-SA-4.0** (`eval/arudbench_ood/LICENSE`) |
| Tokenizer: `tokenizer/` | **CC-BY-NC-SA-4.0** |
| Documentation: `README.md`, `TRAINING_RECIPE.md` and other docs | **CC-BY-NC-SA-4.0** |
| Model weights on Hugging Face (`base/`, `poetry/`, `chat/` folders and model card) | **CC-BY-NC-SA-4.0** |
| Raw third-party datasets listed above | Not covered by either license and not redistributed; see `NOTICE` for attribution and per-source status |

## 12. Reference runtime settings (app) vs HF `generation_config.json`

The local app's three-mode runtime is documented in `runtime_config.json`.
Hugging Face variant folders carry these requested `generation_config.json`
defaults for direct `transformers.generate()` use:

| Variant | HF `generation_config.json` | App runtime (for reference) |
|---|---|---|
| `poetry/` | `do_sample=true`, `temperature=0.85`, `top_p=0.95` | Branched 6/3 search, batch 32 CUDA / 16 CPU, 24 new tokens/hemistich, temp 0.85, top-p 0.95, no bundled lexicon, hard iqwaa/itaa/ha-wasl filters |
| `chat/` | `temperature=0.5`, `top_p=0.85`, `top_k=40`, `repetition_penalty=1.12`, `no_repeat_ngram_size=4`, `max_new_tokens=200` | Fixed temp 0.5, top-p 0.85, top-k 40, repetition_penalty 1.12 over last 128 tokens, no_repeat_ngram 4 in reply only; default 256 new tokens |
| `base/` | `do_sample=true`, `temperature=0.8`, `top_p=0.9`, `repetition_penalty=1.08` | Raw continuation: temp 0.85, top-p 0.95, default 180 new tokens, no penalty |

The HF configs are single-call defaults; the poetry headline protocol requires
the branched loop in the GitHub package, not a single `generate()` call.
