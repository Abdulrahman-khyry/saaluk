#!/usr/bin/env python3
"""Single-source-of-truth sync, parity verifier, and package builder for Sa'luk Al-Khalil v3.

Canonical source files:
  - src/arabic_poetry/verifier.py
  - src/arabic_poetry/fluency.py
  - src/arabic_poetry/mcp_server.py
  - plugins/saaluk-arud/{plugin.json, README.md, SHOWCASE_AND_INSTALL_AR.md,
                         rules/AGENTS.md, skills/arabic-prosody-arud/SKILL.md,
                         commands/{poem.md, arud.md}, configs/*.json}

Modes:
  python scripts/sync_plugin.py              # Sync in-repo mirrors (app/core & plugins/saaluk-arud/server) + verify
  python scripts/sync_plugin.py --check      # Read-only parity + py_compile check (safe for CI)
  python scripts/sync_plugin.py --sync-local # Also sync Antigravity, OpenCode, Desktop bundle & clean ZIP
"""

from __future__ import annotations

import argparse
import hashlib
import py_compile
import shutil
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src" / "arabic_poetry"
APP_CORE_DIR = REPO_ROOT / "app" / "core"
PLUGIN_DIR = REPO_ROOT / "plugins" / "saaluk-arud"

# Canonical -> in-repo mirrors (must always be byte-for-byte identical)
IN_REPO_MIRRORS: list[tuple[Path, Path]] = [
    (SRC_DIR / "verifier.py", APP_CORE_DIR / "verifier_eval.py"),
    (SRC_DIR / "fluency.py", APP_CORE_DIR / "fluency.py"),
    (SRC_DIR / "verifier.py", PLUGIN_DIR / "server" / "verifier.py"),
    (SRC_DIR / "fluency.py", PLUGIN_DIR / "server" / "fluency.py"),
    (SRC_DIR / "mcp_server.py", PLUGIN_DIR / "server" / "saaluk_arud_mcp.py"),
]

# Plugin files mirrored to local installs (preserving client-specific mcp_config.json / opencode.json)
PLUGIN_REL_FILES: list[str] = [
    "plugin.json",
    "README.md",
    "SHOWCASE_AND_INSTALL_AR.md",
    "rules/AGENTS.md",
    "skills/arabic-prosody-arud/SKILL.md",
    "commands/poem.md",
    "commands/arud.md",
    "configs/claude_desktop_config.json",
    "configs/cursor_mcp.json",
    "configs/gemini_cli_settings.json",
    "configs/opencode.json",
    "configs/vscode_mcp.json",
    "server/verifier.py",
    "server/fluency.py",
    "server/saaluk_arud_mcp.py",
]


def _sha256(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix.lower() in {".py", ".md", ".json", ".txt", ".yml", ".yaml"}:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def _copy_file(src: Path, dst: Path) -> bool:
    """Copy src -> dst (normalized to LF for text files) if missing or content differs."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    raw = src.read_bytes()
    is_text = src.suffix.lower() in {".py", ".md", ".json", ".txt", ".yml", ".yaml"}
    normalized = raw.replace(b"\r\n", b"\n") if is_text else raw
    if dst.exists() and dst.read_bytes() == normalized:
        return False
    dst.write_bytes(normalized)
    return True


def sync_in_repo() -> int:
    changed = 0
    for src, dst in IN_REPO_MIRRORS:
        if not src.exists():
            raise FileNotFoundError(f"Missing canonical source: {src}")
        if _copy_file(src, dst):
            changed += 1
            print(f"[SYNC] {src.relative_to(REPO_ROOT)} -> {dst.relative_to(REPO_ROOT)}")
    return changed


def check_in_repo_parity() -> list[str]:
    errors: list[str] = []
    for src, dst in IN_REPO_MIRRORS:
        if not src.exists():
            errors.append(f"Missing source: {src}")
            continue
        if not dst.exists():
            errors.append(f"Missing mirror: {dst}")
            continue
        if _sha256(src) != _sha256(dst):
            errors.append(
                f"Drift detected: {src.relative_to(REPO_ROOT)} != {dst.relative_to(REPO_ROOT)}"
            )
    return errors


def check_py_compile() -> tuple[int, list[str]]:
    py_files = sorted(
        p
        for p in REPO_ROOT.rglob("*.py")
        if ".git" not in p.parts
        and "__pycache__" not in p.parts
        and ".venv" not in str(p)
        and "node_modules" not in p.parts
    )
    errors: list[str] = []
    for pf in py_files:
        try:
            py_compile.compile(str(pf), doraise=True)
        except py_compile.PyCompileError as exc:
            errors.append(f"Compile error in {pf.relative_to(REPO_ROOT)}: {exc}")
    return len(py_files), errors


def sync_local_installs(home: Path) -> list[str]:
    """Sync Antigravity plugin, OpenCode plugin/commands/skill, and Desktop bundle + ZIP."""
    errors: list[str] = []
    targets: list[tuple[str, Path, bool]] = [
        ("Antigravity", home / ".gemini" / "config" / "plugins" / "saaluk-arud", False),
        ("OpenCode", home / ".config" / "opencode" / "saaluk-arud", False),
        ("Desktop", home / "Desktop" / "saaluk-arud-mcp-plugin", True),
    ]

    for label, target_root, include_mcp_config in targets:
        if not target_root.parent.exists():
            print(f"[SKIP] {label} parent missing: {target_root.parent}")
            continue
        rel_list = list(PLUGIN_REL_FILES)
        if include_mcp_config and (PLUGIN_DIR / "mcp_config.json").exists():
            rel_list.append("mcp_config.json")
        written = 0
        for rel in rel_list:
            src = PLUGIN_DIR / rel
            if not src.exists():
                continue
            dst = target_root / rel
            if _copy_file(src, dst):
                written += 1
            if _sha256(src) != _sha256(dst):
                errors.append(f"{label} hash mismatch on {rel}")
        print(f"[LOCAL:{label}] synced ({written} updated, {len(rel_list)} verified)")

    # OpenCode top-level commands + skill mirrors
    opencode_root = home / ".config" / "opencode"
    if opencode_root.exists():
        extra_pairs = [
            (PLUGIN_DIR / "commands" / "poem.md", opencode_root / "commands" / "poem.md"),
            (PLUGIN_DIR / "commands" / "arud.md", opencode_root / "commands" / "arud.md"),
            (
                PLUGIN_DIR / "skills" / "arabic-prosody-arud" / "SKILL.md",
                opencode_root / "skills" / "arabic-prosody-arud" / "SKILL.md",
            ),
        ]
        for src, dst in extra_pairs:
            if src.exists():
                _copy_file(src, dst)
                if _sha256(src) != _sha256(dst):
                    errors.append(f"OpenCode extra hash mismatch: {dst}")
        print("[LOCAL:OpenCode commands/skill] synced & verified")

    # Build clean Desktop ZIP (no __pycache__ / .pyc)
    desktop_bundle = home / "Desktop" / "saaluk-arud-mcp-plugin"
    desktop_zip = home / "Desktop" / "saaluk-arud-mcp-plugin.zip"
    if desktop_bundle.exists():
        # Clean any stray __pycache__ inside the desktop bundle
        for pycache in desktop_bundle.rglob("__pycache__"):
            shutil.rmtree(pycache, ignore_errors=True)
        with zipfile.ZipFile(desktop_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(desktop_bundle.rglob("*")):
                if not item.is_file():
                    continue
                if "__pycache__" in item.parts or item.suffix == ".pyc":
                    continue
                arcname = Path("saaluk-arud-mcp-plugin") / item.relative_to(desktop_bundle)
                zf.write(item, arcname.as_posix())
        print(f"[LOCAL:Desktop ZIP] rebuilt {desktop_zip} ({desktop_zip.stat().st_size:,} bytes)")

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync and verify Sa'luk Al-Khalil v3 mirrors.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify parity and py_compile without modifying in-repo files (unless --sync-local).",
    )
    parser.add_argument(
        "--sync-local",
        action="store_true",
        help="Also sync local Antigravity, OpenCode, and Desktop bundle + ZIP.",
    )
    args = parser.parse_args(argv)

    if not args.check or args.sync_local:
        changed = sync_in_repo()
        print(f"[IN-REPO] sync complete ({changed} files updated)")

    parity_errors = check_in_repo_parity()
    compiled_count, compile_errors = check_py_compile()
    local_errors = sync_local_installs(Path.home()) if args.sync_local else []

    all_errors = parity_errors + compile_errors + local_errors
    if all_errors:
        for err in all_errors:
            print(f"[ERROR] {err}", file=sys.stderr)
        return 1

    print(
        f"[OK] All {len(IN_REPO_MIRRORS)} in-repo mirrors match SHA-256 "
        f"and {compiled_count}/{compiled_count} Python files compile cleanly."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
