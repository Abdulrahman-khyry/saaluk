"""Shared pytest configuration.

Set ``ARABIC_POETRY_MODEL`` to a local model folder (or Hub repo id) to enable
the model/generation tests; they are skipped automatically when it is unset.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def tokenizer_file(repo_root: Path) -> Path:
    path = repo_root / "tokenizer" / "tokenizer.json"
    if not path.is_file():
        pytest.skip(f"Tokenizer file not found: {path}")
    return path


@pytest.fixture(scope="session")
def model_path() -> str:
    path = os.environ.get("ARABIC_POETRY_MODEL")
    if not path:
        pytest.skip("Set ARABIC_POETRY_MODEL to a local model folder or Hub repo id to run model tests.")
    return path


@pytest.fixture(scope="session")
def loaded_model(model_path: str):
    from arabic_poetry.generation import load_model_and_tokenizer

    return load_model_and_tokenizer(model_path, device="cpu", dtype="fp32")
