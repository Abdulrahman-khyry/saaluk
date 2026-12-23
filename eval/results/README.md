# Verified component results and author-reported branched run

The first four JSON files are sanitized copies of archived Poetry M0 evaluation
outputs. They cover components of the v2.5 pipeline — tokenizer, independent
verifier and benchmark construction — **not** model generation.

`branched_results.json` is the raw per-request output of the author-reported
branched meter+rawi experiment: 100 requests with the lexicon filter (`lex`)
and 100 without (`none`). `branched_results_summary.json` records the SHA-256
of that file, aggregate statistics, and the post-hoc verification result made
during release packaging.

| File | What it records |
|---|---|
| `tokenizer_test_results.json` | 9 tokenizer tests (all PASS): vocab 36,864 (mod 64), lossless round-trip 392/392, zero byte fallback, vocalized-poetry fertility 2.8911 tok/word vs 6.8626 (v2 base), unvocalized prose 100% ID-identical to v2, rhyme/rawi boundary 105/105 |
| `verifier_benchmark_results.json` | 227 cases (187 valid gold verses + 40 broken negative controls, 16 meters), two independent verifiers: 187/187 valid recall, 39/40 broken specificity (97.5%), overall 99.56%, rawi extraction 99.47%, latency 0.2 / 0.279 ms per bayt, inter-verifier agreement 100% (Cohen's kappa 1.0) |
| `arudbench_ood_test_results.json` | ArudBench-OOD construction/integrity PASS: 400 tasks (80/80/100/60/80), 64 held-out poets, held-out rhymes ظ/ض, 7 SHA-256 checksums verified, LeakageGuard stress tests, wug tokenization round-trip 100% (30 words) |
| `m0_summary.json` | Aggregated M0 gate summary (10 gates all true) and tokenizer manifest |
| `branched_results.json` | Raw per-request author-reported branched results: 200 requests total (100 `lex` + 100 `none`), each with `meter`, `rawi`, `found`, `good_sadrs`, `sadr_tries`, `ajuz_tries`. All 200 saved outputs pass independent `ArudVerifier` re-verification for target meter and rawi. |
| `branched_results_summary.json` | Provenance and verification summary for `branched_results.json`: SHA-256 checksum, per-mode counts/means, 68 unique `(meter, rawi)` pairs per mode, verification rule. |

Notes:
- The 227-case verifier benchmark set is the M0 gold set of public-domain classical
  verses plus synthetic broken controls; it is not bundled here.
- **Branched 100/100 is a protocol success rate, not single-shot accuracy.**
  Each request can draw many sadr/ajuz candidates; the reported per-request mean
  is 31.76 sadr tries and 21.27 ajuz tries with the lexicon, and 27.58 / 12.11
  without it. Raw per-request logs are included in `branched_results.json`, and
  the summary records 200/200 post-hoc verifier-valid outputs (100/100 in each
  mode) across 68 `(meter, rawi)` pairs.
- The saved `lex` run used the author's lexicon filter. **The final release
  code does not bundle or require that lexicon** (an optional external lexicon
  can be supplied explicitly; hard iqwaa/itaa/ha-wasl checks are the default).
- The results were not regenerated during packaging; `branched_results.json`
  is the author's saved output, independently re-verified string-by-string.
  Use `arabic-poetry benchmark` on a GPU to reproduce the pipeline.
