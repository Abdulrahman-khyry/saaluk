"""PyInstaller-safe path resolution and auto-discovery for model/tokenizer/web assets."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

PREFERRED_MODEL_NAMES = (
    "v25_phase3_ep2.pt",
    "v25_phase3_ep2_bf16.pt",
    "model.safetensors",
)

PREFERRED_BASE_MODEL_NAMES = (
    "v25_phase2_r2_end.pt",
    "v25_phase2_r2.pt",
    "v25_phase2.pt",
    "v25_base.pt",
    "base.pt",
)

PREFERRED_CHAT_MODEL_NAMES = (
    "v25_chat_v2_ep3.pt",
    "v25_chat_v2.pt",
    "v25_chat.pt",
    "chat.pt",
)

PREFERRED_TOKENIZER_NAMES = (
    "tokenizer-shair-hybrid-36k.json",
    "tokenizer.json",
)


@dataclass
class AppPaths:
    app_root: Path
    bundle_dir: Path
    web_dir: Path
    model_dirs: List[Path]
    model_path: Optional[Path]
    tokenizer_path: Optional[Path]
    is_frozen: bool
    base_model_path: Optional[Path] = None
    chat_model_path: Optional[Path] = None


def get_runtime_dirs() -> tuple[Path, Path, bool]:
    """Return (app_root, bundle_dir, is_frozen) for both source runs and PyInstaller builds."""
    is_frozen = bool(getattr(sys, "frozen", False))
    if is_frozen:
        exe_dir = Path(sys.executable).resolve().parent
        bundle_dir = Path(getattr(sys, "_MEIPASS", exe_dir)).resolve()
        return exe_dir, bundle_dir, True
    app_root = Path(__file__).resolve().parent.parent
    return app_root, app_root, False


def _candidate_model_dirs(app_root: Path, bundle_dir: Path) -> List[Path]:
    raw_dirs = [
        app_root / "model",
        app_root,
        bundle_dir / "model",
        bundle_dir,
        Path.cwd() / "model",
        Path.cwd(),
    ]
    seen: set[Path] = set()
    unique: List[Path] = []
    for d in raw_dirs:
        try:
            resolved = d.resolve()
        except OSError:
            resolved = d
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def discover_model_file(
    search_dirs: List[Path],
    explicit: Optional[str] = None,
) -> Optional[Path]:
    """Find the winning checkpoint (preferring slim bf16 weights, then v25_phase3_ep2.pt, then any .pt/.safetensors)."""
    if explicit:
        p = Path(explicit).expanduser()
        return p.resolve() if p.exists() else p

    env_val = os.environ.get("ARABIC_LLM_MODEL")
    if env_val:
        p = Path(env_val).expanduser()
        if p.exists():
            return p.resolve()

    for d in search_dirs:
        if not d.is_dir():
            continue
        for name in PREFERRED_MODEL_NAMES:
            cand = d / name
            if cand.is_file():
                return cand.resolve()

    # Never mistake chat/base weights for the main (poetry) checkpoint in the generic fallback.
    side_names = {
        *PREFERRED_BASE_MODEL_NAMES,
        *PREFERRED_CHAT_MODEL_NAMES,
    }
    for d in search_dirs:
        if not d.is_dir():
            continue
        for pattern in ("*.safetensors", "*.pt", "*.pth"):
            matches = [
                m for m in sorted(d.glob(pattern))
                if m.is_file()
                and m.name not in side_names
                and "chat" not in m.name.lower()
                and not m.name.lower().startswith("v25_phase2")
            ]
            if matches:
                return matches[0].resolve()
    return None


def discover_base_model_file(
    search_dirs: List[Path],
    explicit: Optional[str] = None,
) -> Optional[Path]:
    """Find the pre-chat-SFT base checkpoint (continuation-only model, e.g. v25_phase2_r2_end.pt)."""
    if explicit:
        p = Path(explicit).expanduser()
        return p.resolve() if p.exists() else p

    env_val = os.environ.get("ARABIC_LLM_BASE_MODEL")
    if env_val:
        p = Path(env_val).expanduser()
        if p.exists():
            return p.resolve()

    for d in search_dirs:
        if not d.is_dir():
            continue
        for name in PREFERRED_BASE_MODEL_NAMES:
            cand = d / name
            if cand.is_file():
                return cand.resolve()

    # Generic fallbacks: any phase2 / base / pre-SFT checkpoint, never poetry SFT or chat SFT.
    for d in search_dirs:
        if not d.is_dir():
            continue
        for pattern in ("*phase2*.pt", "*phase1*.pt", "*base*.pt", "*presft*.pt", "*pre_sft*.pt"):
            matches = [
                m for m in sorted(d.glob(pattern))
                if m.is_file()
                and m.resolve() != (d / "v25_phase3_ep2.pt").resolve()
                and "chat" not in m.name.lower()
                and "phase3" not in m.name.lower()
            ]
            if matches:
                return matches[0].resolve()
    return None


def discover_chat_model_file(
    search_dirs: List[Path],
    explicit: Optional[str] = None,
) -> Optional[Path]:
    """Find the v2.5 chat-SFT checkpoint (e.g. v25_chat_v2_ep3.pt)."""
    if explicit:
        p = Path(explicit).expanduser()
        return p.resolve() if p.exists() else p

    env_val = os.environ.get("ARABIC_LLM_CHAT_MODEL")
    if env_val:
        p = Path(env_val).expanduser()
        if p.exists():
            return p.resolve()

    for d in search_dirs:
        if not d.is_dir():
            continue
        for name in PREFERRED_CHAT_MODEL_NAMES:
            cand = d / name
            if cand.is_file():
                return cand.resolve()

    # Generic fallback: any *chat*.pt checkpoint, never the poetry/base phase checkpoints.
    for d in search_dirs:
        if not d.is_dir():
            continue
        matches = [
            m for m in sorted(d.glob("*chat*.pt"))
            if m.is_file() and not m.name.lower().startswith("v25_phase")
        ]
        if matches:
            return matches[0].resolve()
    return None


def discover_tokenizer_file(
    search_dirs: List[Path],
    explicit: Optional[str] = None,
    model_path: Optional[Path] = None,
) -> Optional[Path]:
    """Find tokenizer-shair-hybrid-36k.json (or any *tokenizer*.json) near the model or app."""
    if explicit:
        p = Path(explicit).expanduser()
        return p.resolve() if p.exists() else p

    env_val = os.environ.get("ARABIC_LLM_TOKENIZER")
    if env_val:
        p = Path(env_val).expanduser()
        if p.exists():
            return p.resolve()

    ordered_dirs: List[Path] = []
    if model_path is not None:
        ordered_dirs.append(model_path.parent)
    ordered_dirs.extend(search_dirs)

    seen: set[Path] = set()
    for d in ordered_dirs:
        if d in seen or not d.is_dir():
            continue
        seen.add(d)
        for name in PREFERRED_TOKENIZER_NAMES:
            cand = d / name
            if cand.is_file():
                return cand.resolve()
        matches = sorted(d.glob("*tokenizer*.json"))
        if matches:
            return matches[0].resolve()
    return None


def resolve_app_paths(
    model_override: Optional[str] = None,
    tokenizer_override: Optional[str] = None,
    base_model_override: Optional[str] = None,
    chat_model_override: Optional[str] = None,
) -> AppPaths:
    app_root, bundle_dir, is_frozen = get_runtime_dirs()

    web_dir = bundle_dir / "web"
    if not web_dir.is_dir():
        web_dir = app_root / "web"

    model_dirs = _candidate_model_dirs(app_root, bundle_dir)
    model_path = discover_model_file(model_dirs, explicit=model_override)
    tokenizer_path = discover_tokenizer_file(
        model_dirs,
        explicit=tokenizer_override,
        model_path=model_path,
    )
    base_model_path = discover_base_model_file(model_dirs, explicit=base_model_override)
    chat_model_path = discover_chat_model_file(model_dirs, explicit=chat_model_override)
    return AppPaths(
        app_root=app_root,
        bundle_dir=bundle_dir,
        web_dir=web_dir,
        model_dirs=model_dirs,
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        is_frozen=is_frozen,
        base_model_path=base_model_path,
        chat_model_path=chat_model_path,
    )
