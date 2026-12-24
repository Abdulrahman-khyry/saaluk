# Sa'luk v2.5 — local three-mode desktop app (sanitized source)

This folder contains the sanitized source of the local desktop application
`Sa'luk127M` (`app.py`, `server.py`, `core/`, `web/`). It is a local
HTTP+SSE backend bound to `127.0.0.1` with an RTL web UI. Binary builds,
`gpu_runtime/`, `model/` weights, logs, old licenses and external lexicons are
**not** included.

## Modes

| Mode | Checkpoint (in `model/`) | Behaviour |
|---|---|---|
| **poetry** (default) | `v25_phase3_ep2.pt` | Branched sadr→ajuz search + independent prosodic verifier + log-prob reranking; hard post-verifier filters for **iqwaa** (unified rawi vowel/majra), **itaa** (no repeated rhyme word inside the poem) and **ha-wasl** consistency. **No bundled lexicon and no lexicon filter.** |
| **chat** (optional) | `v25_chat_v2_ep3.pt` | General Arabic chat; fixed config `temperature=0.5, top_p=0.85, top_k=40, repetition_penalty=1.12, no_repeat_ngram_size=4` (penalty over the last 128 tokens, n-gram ban inside the reply only); default 256 new tokens. |
| **base** (optional) | `v25_phase2_r2_end.pt` | Raw continuation of the exact prompt; no header, no meter/rhyme verifier, no filters (pre-chat-SFT checkpoint). Default 180 new tokens. |

The app uses `core/model.py` (same 127.4M architecture, KV-cache) and
`core/verifier_eval.py` (independent prosodic verifier). Tokenizer file
discovery expects `tokenizer-shair-hybrid-36k.json` or `tokenizer.json` in
`model/` next to the weights; a copy of the released tokenizer is available at
`../tokenizer/tokenizer.json` in the GitHub package.

## Run from source

Requires Python ≥ 3.10 and `torch` (CPU or CUDA build). Web UI uses only Python
standard-library HTTP server code; `pywebview` is optional (falls back to the
default browser). There is no `transformers` dependency for the app.

1. Create `app/model/` and place the original checkpoints there (weights are
   not part of this code package; the converted bf16 weights are published
   in the separate Hugging Face package `alucardx2010/saaluk`):
   - `app/model/v25_phase3_ep2.pt` (required for poetry mode)
   - `app/model/v25_chat_v2_ep3.pt` (optional)
   - `app/model/v25_phase2_r2_end.pt` (optional)
   - copy `../tokenizer/tokenizer.json` to `app/model/tokenizer.json` (or pass
     `--tokenizer`).
2. Run:

```bash
cd app
python app.py --device auto --dtype auto
# open http://127.0.0.1:8765 (or use --browser / --no-open / --port N)
```

Useful options: `--model PATH`, `--chat-model PATH`, `--base-model PATH`,
`--tokenizer PATH`, `--device {auto,cpu,cuda}`, `--dtype {auto,bf16,fp32,fp16}`,
`--browser`, `--no-open`, `--no-gpu-relaunch`. On CUDA the app selects bf16
when supported, otherwise fp16; on CPU it uses fp32. Optional chat/base
checkpoints are lazy-loaded on first use. If a local `gpu_runtime/` folder with
a CUDA Python is present, `app.py` can re-launch into it; that folder is not
included here.

Environment overrides: `ARABIC_LLM_MODEL`, `ARABIC_LLM_CHAT_MODEL`,
`ARABIC_LLM_BASE_MODEL`, `ARABIC_LLM_TOKENIZER`.

## API summary

- `GET /api/status` — model/base/chat availability, discovery paths, metadata.
- `POST /api/chat/stream` — SSE stream; body `{message, config}` with
  `config.mode` = `poetry` (default) | `chat` | `base`, plus `meter`, `rawi`,
  `bayts`, `max_new_tokens`, `temperature`, optional `seed`.
- `POST /api/stop` — stop current generation.
- `POST /api/load` — reload poetry weights/tokenizer and rediscover optional
  checkpoints.

## Honest limits shown in the UI

The UI metadata (`server.py` and `web/index.html`) states that this is a small
127M research model: meaning/coherence varies even when meter/rhyme are valid;
chat may be factual errors or repeat itself; base mode is raw completion; and
**generated religious, heritage or historical claims must not be trusted**.
The author-reported branched result (100/100 with lexicon and 100/100 without)
is shown as author-reported, with raw per-request records in
`../eval/results/branched_results.json` and post-hoc independent verifier
re-verification 200/200.

## Licensing

The app source in this package is licensed under **AGPL-3.0-or-later** (see
`../LICENSE`). No external lexicon or raw training corpus is bundled.
