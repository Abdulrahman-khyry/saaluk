# Training, data-prep, filtering and tokenizer scripts

These are sanitized versions of the real scripts recovered from the research
archive. Private workstation / Colab paths were replaced by environment
variables or relative `work_dir/...` defaults; private helper imports (for
example the old in-Colab model class) were replaced by the released
`src/arabic_poetry` architecture. They are provided for **transparency** —
to show exactly how the data and training were done — and the parts whose
inputs exist can be run; they are **not** a turnkey reproduction pipeline:
**no raw corpora, tokenized `.bin` files, SFT JSONL files or model weights
are included in this release**, and one data-prep script depends on modules
that are not shipped (see below). Extra dependencies for these scripts are
in `requirements-scripts.txt` at the repository root.

Run scripts from a working directory laid out as expected or set the documented
environment variables. Values absent from the archive are marked "not
recorded" in `TRAINING_RECIPE.md` rather than guessed.

**Known limitation:** `data_prep/diacritize_and_verify_poetry.py` imports
`verifier_train` (TrainArudVerifier) and `labels`, which are **not included**
in this package and are not recreated; it is a historical reference and is
not runnable as shipped. `data_prep/build_contiguous_segments.py` imports
it, so it inherits the same limitation. The other bundled imports
(`normalizer`, `leakage_guard`, `verifier_eval`, `model_utils`,
`build_tokenizer`) resolve to copies inside this repository via a small
path bootstrap at the top of each script, so they also work when invoked
from the repository root.

## `training/`

| File | Purpose |
|---|---|
| `model_utils.py` | Loads the released `ArabicLLMForCausalLM` / `ArabicLLMConfig` from `src/` and normalizes checkpoints (`_orig_mod.` prefix, tied embeddings, Phase-1 32,768→36,864 embedding expansion). |
| `phase1_continued_pretrain.py` | Phase 1: 500M-token continued pretraining from `pre_cooldown_6933.pt`; 1,907 steps, seq 1024, micro 16, accum 16, AdamW 1.5e-4 → 20% cosine. |
| `phase2_domain_midtrain.py` | Phase 2: two shuffled rounds over the m2 domain mix from the Phase-1 checkpoint; dual validation (general + held-out m2); LR 5e-5 → 5e-6. |
| `phase3_poetry_sft.py` | Phase 3: poetry SFT from `v25_phase2_r2_end.pt`; 2 epochs, seq 512, micro 16, accum 4, dynamic padding, LR 1.2e-5 → 1.5e-6. |
| `chat_sft_v1.py` | Recovered **Chat SFT v1** script (not the script of `v25_chat_v2_ep3.pt`; see `TRAINING_RECIPE.md`). |

Environment variables for the training scripts:

- `ARABIC_MODEL_WORKDIR`: base work directory (default `work_dir/arabic-model-pro`).
- `ARABIC_V25_OUT`: checkpoint output directory (default `<workdir>/v25`).
- Phase 1: `ARABIC_PHASE1_START_CKPT`, `ARABIC_PHASE1_TRAIN_BIN`, `ARABIC_PHASE1_VAL_BIN`.
- Phase 2: `ARABIC_PHASE2_START_CKPT`, `ARABIC_PHASE2_TRAIN_BIN`, `ARABIC_PHASE2_VAL_BIN`.
- Phase 3: `ARABIC_PHASE3_START_CKPT`, `ARABIC_PHASE3_TRAIN_JSONL`, `ARABIC_PHASE3_VAL_JSONL`.
- Chat v1: `ARABIC_CHAT_START_CKPT`, `ARABIC_CHAT_TRAIN_JSONL`, `ARABIC_CHAT_VAL_JSONL`.

All training scripts expect CUDA hardware and write checkpoints/gate JSONs to
`ARABIC_V25_OUT`.

## `data_prep/`

| File | Purpose |
|---|---|
| `build_one_billion_mix.py` | Builds the 2 × 500M-token Phase-1 mix (quota manifest, cleanup, tokenization with the 36k hybrid tokenizer). Streams missing raw sources from Hugging Face at run time when present; raw data is not shipped. |
| `audit_sources.py` | Audits Shamela / tashkeel source composition and writes an audit JSON. |
| `diacritize_hindawi.py` | Diacritizes Hindawi literary prose from `Bayanat-Labs/open-arabic-books` using `ahmadsy/tashkeel-nano-1p1m` (requires the external datasets/model at run time). |
| `build_m2_mix.py` | Earlier M2 mix draft (45/25/15/15 buckets), decontaminated against ArudBench-OOD. |
| `build_m2_mix_v2.py` | Final M2 mix builder: poetry ~52%, prose ~29%, literary/commentary ~8%, modern replay ~10.5% (actual final manifest 52.3/8.0/29.1/10.6%). |
| `clean_and_filter_ashaar.py` | Streams/cleans Ashaar poetry and applies OOD guards. |
| `diacritize_and_verify_poetry.py` | Multi-core diacritization + independent prosodic verification pipeline. **Historical reference only — imports unshipped `verifier_train`/`labels`, not runnable as shipped.** |
| `build_contiguous_segments.py` | Rebuilds contiguous verified-poetry segments (gap-aware) for the M2 mix. Inherits the `diacritize_and_verify_poetry` limitation above. |
| `tokenize_mix.py` | Small helper that tokenizes the `m2_mix_{train,val}.jsonl.gz` files into uint16 token binaries. |
| `build_sft.py` | Archived **draft** Phase-3 SFT builder (includes ~25% meaning pairs). Final decision removed pairs and upsampled Jahili poets 2× in train only; see `phase3_stats.json` and `TRAINING_RECIPE.md`. |
| `phase3_stats.json` | Real archived Phase-3 data statistics (final selection and draft counts). |

Working paths inside these scripts are relative (`arabic-model-planning/...`,
`poetry/...`, `raw/...`, `mix/...`) or read from `ARABIC_MODEL_PLANNING_ROOT`,
`ARABIC_MODEL_WORKDIR`, `ARABIC_WORK_DIR`, `ARABIC_DATASETS_DIR`,
`ARABIC_SOURCE_AUDIT_OUT`, `ARABIC_TOKENIZER_JSON`,
`ARABIC_VERIFIED_POEMS_GOLD` and `ARABIC_ASHAAR_SHURUH` where present.

## `tokenizer/`

| File | Purpose |
|---|---|
| `build_tokenizer.py` | Builds `tokenizer-shair-hybrid-36k` (32,768 base tokens + 4,096 new special/grapheme/prosodic tokens = 36,864). Requires the base v2 tokenizer via `ARABIC_BASE_TOKENIZER` and the extracted data directory used during M0. |
| `normalizer.py` | Canonical Arabic poetry pre-normalizer (shadda ordering, no hamza normalization, tatweel removal, explicit sukun on vocalized words). |
| `embedding_init_plan.py` | Deterministic map for smart initialization of the 4,096 new embedding rows (planning helper; the actual Phase-1 run used mean-init with 0.1×std noise, seed 0). |
| `vocab_manifest.json` | Archived manifest of the 36,864-token vocabulary. |

The tokenizer itself is shipped at `tokenizer/tokenizer.json` in the GitHub
package and inside each variant folder of the Hugging Face package.
