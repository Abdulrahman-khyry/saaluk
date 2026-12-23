# ArudBench-OOD (sealed, 400 tasks)

A sealed out-of-distribution benchmark for Arabic poetry generation systems,
built in the M0 phase **before training** and kept frozen since then.

- **400 tasks** in five suites:
  - `suite1_heldout_poets` (80): 64 poets held out from training data
  - `suite2_compositional_ood` (80): held-out (meter, rhyme) combinations
  - `suite3_modern_topics` (100): modern topics
  - `suite4_wug_prosody` (60): invented wug words with prosodic constraints
  - `suite5_long_poem_endurance` (80): multi-bayt coherence/long-poem tasks
- **Held-out rhymes**: ظ and ض (whole rhymes excluded from training data).
- **Leakage guard** (`leakage_guard.py`): exact verse, hemistich, 5-gram, poet and
  pair overlap checks; `heldout_poets.json` and `heldout_pairs.json` define the
  isolation sets.
- **Checksums**: 7 SHA-256 entries in `config.json` cover `heldout_poets.json`,
  `heldout_pairs.json` and the five task files. All 7 verified during packaging.

## Files

| File | Purpose |
|---|---|
| `config.json` | Benchmark metadata, isolation policy, scorecard thresholds, SHA-256 checksums |
| `tasks/*.jsonl` | Sealed task definitions (`task_id`, `suite`, target meter/rawi/haraka, prompt, etc.) |
| `evaluator.py` | `ArudBenchEvaluator.score_prediction(task, bayts, mode)` using the independent verifier |
| `leakage_guard.py` | Copy / overlap / OOD leakage audit (`LeakageGuard`) |
| `heldout_poets.json`, `heldout_pairs.json` | Held-out isolation lists |

## Usage

```python
import json
from pathlib import Path
from eval.arudbench_ood.evaluator import ArudBenchEvaluator

bench = ArudBenchEvaluator()
task = json.loads(Path("eval/arudbench_ood/tasks/suite1_heldout_poets.jsonl").read_text(encoding="utf-8").splitlines()[0])
score = bench.score_prediction(task, [("صدر البيت", "عجز البيت")], mode="raw_pass1")
```

The evaluator imports the published prosodic verifier (`arabic_poetry.verifier`),
which is independent from the training-side verifier. It is a **harness only**:
no model predictions are bundled here. The `PASS` record in
`eval/results/arudbench_ood_test_results.json` refers to benchmark construction,
isolation and leakage-guard checks — not to any model's score on the benchmark.

## Notes on licensing / content

The task definitions are synthetic prompts specifying held-out poets, meters,
rhymes, topics and invented (wug) words; they are released under
**CC BY-NC-SA 4.0** (see `LICENSE` in this directory). Held-out poet names are
classical poets from the public domain and appear only as isolation
metadata/constraints.
