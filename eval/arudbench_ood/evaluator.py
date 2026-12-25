"""
evaluator.py — ArudBench-OOD Evaluation Harness (uses the independent arabic_poetry.verifier).

Separates `Raw Pass@1` from `Guided Pass@8` and computes the 5-metric Victory Scorecard
against frontier giant baselines without ever touching the training-side verifier.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from leakage_guard import LeakageGuard  # noqa: E402
from arabic_poetry.verifier import EvalArudVerifier  # noqa: E402


class ArudBenchEvaluator:
    """Clean, reward-hacking-proof evaluator for ArudBench-OOD predictions."""

    def __init__(self, reference_verses: Optional[Sequence[Tuple[str, str]]] = None) -> None:
        self.verifier = EvalArudVerifier()
        self.guard = LeakageGuard(BENCH_DIR)
        if reference_verses:
            self.guard.index_reference_verses(reference_verses)

    def score_prediction(
        self,
        task: Dict,
        bayts: Sequence[Tuple[str, str]],
        mode: str = "raw_pass1",
    ) -> Dict:
        """
        Evaluate a model's output bayts [(sadr, ajuz), ...] on a single ArudBench-OOD task.
        `mode` must be 'raw_pass1' or 'guided_pass8'.
        """
        assert mode in ("raw_pass1", "guided_pass8"), f"Invalid mode: {mode}"
        tgt_meter = task["target_meter"]
        tgt_rawi = task["target_rawi"]
        tgt_haraka = task.get("target_haraka")
        wug_word = task.get("wug_word")

        total_b = len(bayts)
        valid_meter_b = 0
        valid_rhyme_b = 0
        novel_valid_b = 0
        exact_copies = 0
        hemistich_copies = 0
        max_4grams: List[float] = []
        rawis_seen: List[str] = []
        harakas_seen: List[str] = []
        darb_classes_seen: List[str] = []
        last_words: List[str] = []
        itaa_hits = 0
        wug_present = False

        for idx, (sadr, ajuz) in enumerate(bayts):
            ev = self.verifier.evaluate_bayt(
                sadr, ajuz, target_meter=tgt_meter,
                strict_arud=True, allow_tasri=(idx == 0),
            )
            audit = self.guard.audit_generated_bayt(sadr, ajuz)

            if audit["exact_verse_copy"]:
                exact_copies += 1
            if audit["hemistich_copy"]:
                hemistich_copies += 1
            max_4grams.append(audit["max_4gram_overlap"])

            meter_ok = ev.valid
            rhyme_ok = (ev.rawi == tgt_rawi) and (tgt_haraka is None or ev.rawi_haraka == tgt_haraka)
            if meter_ok:
                valid_meter_b += 1
                if ev.darb_class:
                    darb_classes_seen.append(ev.darb_class)
            if rhyme_ok:
                valid_rhyme_b += 1
            if meter_ok and rhyme_ok and audit["is_novel"]:
                novel_valid_b += 1

            if ev.rawi:
                rawis_seen.append(ev.rawi)
            if ev.rawi_haraka:
                harakas_seen.append(ev.rawi_haraka)

            ajuz_words = ajuz.strip().split()
            if ajuz_words:
                lw = ajuz_words[-1]
                if lw in last_words[-7:]:
                    itaa_hits += 1
                last_words.append(lw)

            if wug_word and (wug_word in sadr or wug_word in ajuz):
                wug_present = True

        iqwaa = len(set(harakas_seen)) > 1
        darb_consistent = len(set(darb_classes_seen)) <= 1
        req_bayts = task.get("num_bayts", total_b)
        full_poem_ok = (
            total_b >= req_bayts
            and novel_valid_b == total_b
            and darb_consistent
            and not iqwaa
            and itaa_hits == 0
            and (wug_word is None or wug_present)
        )

        return {
            "task_id": task["task_id"],
            "suite": task["suite"],
            "mode": mode,
            "num_bayts": total_b,
            "valid_meter_bayts": valid_meter_b,
            "valid_rhyme_bayts": valid_rhyme_b,
            "novel_valid_bayts": novel_valid_b,
            "novel_valid_bayt_pct": round(100.0 * novel_valid_b / max(1, total_b), 2),
            "exact_copy_bayts": exact_copies,
            "hemistich_copy_bayts": hemistich_copies,
            "mean_max_4gram_overlap": round(sum(max_4grams) / max(1, len(max_4grams)), 4),
            "darb_consistent": darb_consistent,
            "iqwaa_detected": iqwaa,
            "itaa_hits": itaa_hits,
            "wug_present": wug_present if wug_word else None,
            "full_poem_integrity": full_poem_ok,
        }
