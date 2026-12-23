"""Integrity tests for the bundled ArudBench-OOD assets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _bench_dir(repo_root: Path) -> Path:
    return repo_root / "eval" / "arudbench_ood"


def test_checksums_match_config(repo_root):
    bench = _bench_dir(repo_root)
    cfg = json.loads((bench / "config.json").read_text(encoding="utf-8"))
    checksums = cfg["sha256_checksums"]
    assert len(checksums) == 7
    for rel, expected in checksums.items():
        data = (bench / rel).read_bytes()
        assert hashlib.sha256(data).hexdigest() == expected, rel


def test_task_counts(repo_root):
    bench = _bench_dir(repo_root)
    cfg = json.loads((bench / "config.json").read_text(encoding="utf-8"))
    total = 0
    for suite, expected in cfg["suite_counts"].items():
        lines = [l for l in (bench / "tasks" / f"{suite}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(lines) == expected, (suite, len(lines), expected)
        total += len(lines)
    assert total == 400 == cfg["total_tasks"]


def test_evaluator_scores_a_bayt(repo_root):
    import importlib.util

    bench = _bench_dir(repo_root)
    spec = importlib.util.spec_from_file_location("arudbench_evaluator", bench / "evaluator.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    evaluator = module.ArudBenchEvaluator()
    task = json.loads((bench / "tasks" / "suite1_heldout_poets.jsonl").read_text(encoding="utf-8").splitlines()[0])
    if task.get("num_bayts", 1) == 1:
        score = evaluator.score_prediction(
            task,
            [("قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ", "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ")],
            mode="raw_pass1",
        )
        assert score["task_id"] == task["task_id"]
        assert score["num_bayts"] == 1
        assert 0.0 <= score["novel_valid_bayt_pct"] <= 100.0
        assert isinstance(score["full_poem_integrity"], bool)
