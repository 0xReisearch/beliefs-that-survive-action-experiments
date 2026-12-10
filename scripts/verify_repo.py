#!/usr/bin/env python3
"""Standalone stdlib repository integrity verifier.

Checks:
  1. Absence of OS, bytecode, VCS, or secret artifacts
     (.DS_Store, __pycache__, *.pyc, *.pyo, .env, .venv, .git, __MACOSX).
     Git-ignored .cache/ directories are skipped.
  2. In-memory Python syntax compilation across all .py files (no .pyc written).
  3. Strict finite RFC-8259 JSON parsing (rejecting NaN, Infinity, -Infinity,
     and duplicate keys) across all .json files.
  4. Absence of committed private keys or hardcoded API credentials.
  5. MANIFEST.json file inventory, byte size, and SHA-256 verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Tuple

IGNORED_DIR_NAMES = {".cache"}
FORBIDDEN_DIR_NAMES = {
    "__pycache__",
    "__MACOSX",
    ".git",
    ".venv",
    "venv",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}
FORBIDDEN_FILE_NAMES = {".DS_Store", ".env", "Thumbs.db"}
FORBIDDEN_SUFFIXES = {".pyc", ".pyo"}

TEXT_SUFFIXES = {
    ".py",
    ".json",
    ".jsonl",
    ".md",
    ".txt",
    ".toml",
    ".csv",
    ".tsv",
    ".yml",
    ".yaml",
    ".sh",
    ".cfg",
    ".ini",
    ".example",
}
TEXT_EXACT_NAMES = {".gitignore", ".env.example", "LICENSE", "Makefile"}

SECRET_RULES: List[Tuple[str, re.Pattern[str]]] = [
    (
        "private_key_block",
        re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----"),
    ),
    (
        "secret_token",
        re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16})\b"),
    ),
    (
        "hardcoded_api_key",
        re.compile(
            r"\bADAPT1_API_KEY\s*[:=]\s*['\"]?"
            r"(?!your_api_key_here|<|\$|\{|test|dummy|changeme|placeholder|os\.environ)"
            r"[A-Za-z0-9._-]{20,}"
        ),
    ),
]


def _reject_non_rfc_constant(token: str) -> None:
    raise ValueError(f"Non-finite RFC-8259 JSON constant: {token!r}")


def _reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _assert_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_finite(item, f"{path}[{idx}]")


def is_text_file(path: Path) -> bool:
    return path.suffix.lower() in TEXT_SUFFIXES or path.name in TEXT_EXACT_NAMES


def iter_repo_entries(repo_root: Path) -> Tuple[List[Path], List[str]]:
    """Collect all files under repo_root while reporting forbidden artifacts."""
    files: List[Path] = []
    errors: List[str] = []
    for dirpath, dirnames, filenames in os.walk(repo_root):
        base = Path(dirpath)
        keep_dirs: List[str] = []
        for d in sorted(dirnames):
            if d in IGNORED_DIR_NAMES:
                continue
            rel_d = (base / d).relative_to(repo_root).as_posix()
            if d in FORBIDDEN_DIR_NAMES or d.endswith(".egg-info"):
                errors.append(f"[artifact] forbidden directory present: {rel_d}")
            else:
                keep_dirs.append(d)
        dirnames[:] = keep_dirs

        for name in sorted(filenames):
            p = base / name
            rel = p.relative_to(repo_root).as_posix()
            if name in FORBIDDEN_FILE_NAMES or p.suffix.lower() in FORBIDDEN_SUFFIXES:
                errors.append(f"[artifact] forbidden file present: {rel}")
                continue
            files.append(p)
    return files, errors


def check_python_syntax(repo_root: Path, files: List[Path]) -> Tuple[int, List[str]]:
    checked = 0
    errors: List[str] = []
    for path in files:
        if path.suffix.lower() != ".py":
            continue
        checked += 1
        rel = path.relative_to(repo_root).as_posix()
        try:
            src = path.read_text(encoding="utf-8")
            compile(src, rel, "exec")
        except Exception as exc:
            errors.append(f"[py_compile] {rel}: {exc}")
    return checked, errors


def check_json_files(repo_root: Path, files: List[Path]) -> Tuple[int, List[str]]:
    checked = 0
    errors: List[str] = []
    for path in files:
        if path.suffix.lower() != ".json":
            continue
        checked += 1
        rel = path.relative_to(repo_root).as_posix()
        try:
            raw = path.read_text(encoding="utf-8")
            parsed = json.loads(
                raw,
                parse_constant=_reject_non_rfc_constant,
                object_pairs_hook=_reject_duplicate_keys,
            )
            _assert_finite(parsed)
            json.dumps(parsed, allow_nan=False)
        except Exception as exc:
            errors.append(f"[json_strict] {rel}: {exc}")
    return checked, errors


def check_secrets(repo_root: Path, files: List[Path]) -> Tuple[int, List[str]]:
    checked = 0
    errors: List[str] = []
    for path in files:
        if not is_text_file(path):
            continue
        checked += 1
        rel = path.relative_to(repo_root).as_posix()
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            errors.append(f"[encoding] {rel}: non-UTF-8 text file ({exc})")
            continue
        for lineno, line in enumerate(content.splitlines(), start=1):
            for rule_name, pattern in SECRET_RULES:
                m = pattern.search(line)
                if m:
                    errors.append(f"[{rule_name}] {rel}:{lineno}: matched credential pattern")
    return checked, errors


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def check_manifest(repo_root: Path, files: List[Path], *, skip_manifest: bool) -> Tuple[int, List[str]]:
    if skip_manifest:
        return 0, []
    manifest_path = repo_root / "MANIFEST.json"
    if not manifest_path.is_file():
        return 0, ["[manifest] missing required file: MANIFEST.json"]

    errors: List[str] = []
    try:
        data = json.loads(
            manifest_path.read_text(encoding="utf-8"),
            parse_constant=_reject_non_rfc_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except Exception as exc:
        return 0, [f"[manifest] invalid JSON: {exc}"]

    entries = data.get("files")
    if not isinstance(entries, list) or not entries:
        errors.append("[manifest] 'files' must be a non-empty list")
        return 0, errors

    manifest_map: Dict[str, Dict[str, Any]] = {}
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict) or "path" not in entry or "sha256" not in entry:
            errors.append(f"[manifest] files[{idx}] missing 'path' or 'sha256'")
            continue
        rel = str(entry["path"])
        if rel.startswith("/") or ".." in Path(rel).parts:
            errors.append(f"[manifest] non-portable path in files[{idx}]: {rel!r}")
            continue
        if rel in manifest_map:
            errors.append(f"[manifest] duplicate path entry: {rel}")
            continue
        manifest_map[rel] = entry

    disk_rels = {
        p.relative_to(repo_root).as_posix()
        for p in files
        if p.relative_to(repo_root).as_posix() != "MANIFEST.json"
    }

    for rel, entry in sorted(manifest_map.items()):
        target = repo_root / rel
        if not target.is_file():
            errors.append(f"[manifest] referenced file missing on disk: {rel}")
            continue
        actual_sha = _sha256_file(target)
        expected_sha = str(entry["sha256"])
        if actual_sha != expected_sha:
            errors.append(
                f"[manifest] sha256 mismatch for {rel}: manifest={expected_sha}, disk={actual_sha}"
            )
        if "bytes" in entry and int(entry["bytes"]) != target.stat().st_size:
            errors.append(
                f"[manifest] size mismatch for {rel}: manifest={entry['bytes']}, disk={target.stat().st_size}"
            )

    for rel in sorted(disk_rels - set(manifest_map.keys())):
        errors.append(f"[manifest] untracked file present on disk: {rel}")

    return len(manifest_map), errors


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify Python syntax, strict finite JSON, secrets, artifacts, and MANIFEST.json."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root path (defaults to parent of scripts/).",
    )
    parser.add_argument(
        "--skip-manifest",
        action="store_true",
        help="Skip MANIFEST.json validation.",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    if not repo_root.is_dir():
        print(f"FAIL: repository root does not exist: {repo_root}", file=sys.stderr)
        return 1

    files, all_errors = iter_repo_entries(repo_root)

    py_count, py_errors = check_python_syntax(repo_root, files)
    all_errors.extend(py_errors)

    json_count, json_errors = check_json_files(repo_root, files)
    all_errors.extend(json_errors)

    text_count, secret_errors = check_secrets(repo_root, files)
    all_errors.extend(secret_errors)

    manifest_count, manifest_errors = check_manifest(
        repo_root, files, skip_manifest=args.skip_manifest
    )
    all_errors.extend(manifest_errors)

    if all_errors:
        print(f"FAIL: {len(all_errors)} violation(s) found:")
        for err in all_errors:
            print(f"  - {err}")
        return 1

    print(
        f"OK: 0 violations | files={len(files)} | py_compiled={py_count} | "
        f"json_checked={json_count} | text_scanned={text_count} | "
        f"manifest_entries={manifest_count}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
