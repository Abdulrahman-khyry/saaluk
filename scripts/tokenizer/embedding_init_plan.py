"""
Vocab Surgery Embedding Initialization Plan (FOCUS / Mean-Init + Diacritic Offset).

Prepares the exact mathematical mapping to expand v2 pre_cooldown_6933.pt
embeddings from (32,768, 768) to (36,864, 768) in M2 WITHOUT training in M0.
Purely deterministic helper + dry-run unit verification on synthetic tensors.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Release-package bootstrap: prefer the copies bundled in this repository
# (normalizer / leakage_guard / verifier_eval) over the archival poetry-m0
# layout, so this script also runs from the repository root.
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _bundled in (_REPO_ROOT / "scripts" / "tokenizer",
                 _REPO_ROOT / "eval" / "arudbench_ood",
                 _REPO_ROOT / "app" / "core"):
    if str(_bundled) not in sys.path:
        sys.path.insert(0, str(_bundled))

from build_tokenizer import BASE_VOCAB_SIZE, TARGET_VOCAB_SIZE, bytelevel_to_text

DIAC_STRIP_RE = re.compile(r"[\u064B-\u065F\u0670\u06E5\u06E6]")


def compute_embedding_init_map(
    hybrid_tokenizer_path: Path,
    base_tokenizer_path: Path,
) -> Dict[int, Dict]:
    """
    For every new token ID in [32768 .. 36863], map it to its base v2 constituent
    unvocalized token IDs + prosodic diacritic signature for smart initialization.
    """
    hybrid = json.loads(hybrid_tokenizer_path.read_text(encoding="utf-8"))
    base = json.loads(base_tokenizer_path.read_text(encoding="utf-8"))
    base_vocab: Dict[str, int] = base["model"]["vocab"]
    special_ids = {t["id"] for t in hybrid.get("added_tokens", []) if t.get("special")}

    # Invert hybrid vocab
    id_to_tok = {tid: tok for tok, tid in hybrid["model"]["vocab"].items()}

    # Build quick lookup from decoded unvocalized chars to base IDs
    base_decoded_to_id: Dict[str, int] = {}
    for tok, tid in base_vocab.items():
        if tid < 4:
            continue
        dec = bytelevel_to_text(tok)
        if dec not in base_decoded_to_id:
            base_decoded_to_id[dec] = tid

    init_map: Dict[int, Dict] = {}
    for tid in range(BASE_VOCAB_SIZE, TARGET_VOCAB_SIZE):
        tok = id_to_tok[tid]
        if tid in special_ids:
            init_map[tid] = {
                "token": tok,
                "kind": "special",
                "base_source_ids": [],
                "diacritics": [],
            }
            continue
        decoded = bytelevel_to_text(tok)
        stripped = DIAC_STRIP_RE.sub("", decoded)
        diacs = DIAC_STRIP_RE.findall(decoded)
        src_ids: List[int] = []
        if stripped in base_decoded_to_id:
            src_ids = [base_decoded_to_id[stripped]]
        else:
            for ch in stripped:
                if ch in base_decoded_to_id:
                    src_ids.append(base_decoded_to_id[ch])
        init_map[tid] = {
            "token": decoded,
            "kind": "vocalized_subword",
            "base_source_ids": src_ids,
            "diacritics": diacs,
        }
    return init_map
