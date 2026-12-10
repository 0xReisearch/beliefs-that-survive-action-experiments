"""Environment configuration, shared constants, and runtime build-stamp helpers (stdlib only).

Automatically loads ./.env when present; explicit environment variables and
function arguments take precedence over .env values.
"""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent

DEFAULT_API_BASE = "https://api.reilabs.org"
EXPECTED_SCHEMA_VERSION = "5"
AUTH_SCHEME = "Bearer"
DEFAULT_USER_AGENT = "adapt1-research-client/1.0"


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_env_file(path: Optional[Union[str, Path]] = None) -> Dict[str, str]:
    """Parse KEY=VALUE pairs from a dotenv file without mutating os.environ."""
    parsed: Dict[str, str] = {}
    if not path:
        return parsed
    p = Path(path)
    if not p.is_file():
        return parsed
    with p.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
                val = val[1:-1]
            if key:
                parsed[key] = val
    return parsed


def _load_default_dotenv(env_file: Optional[Union[str, Path]] = None) -> Dict[str, str]:
    """Load ./.env from repository root and CWD if present, then optional explicit env_file."""
    merged: Dict[str, str] = {}
    repo_dotenv = REPO_ROOT / ".env"
    if repo_dotenv.is_file():
        merged.update(load_env_file(repo_dotenv))
    cwd_dotenv = Path.cwd() / ".env"
    if cwd_dotenv.is_file() and cwd_dotenv.resolve() != repo_dotenv.resolve():
        merged.update(load_env_file(cwd_dotenv))
    if env_file:
        merged.update(load_env_file(env_file))
    return merged


def resolve_api_config(
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    *,
    env_file: Optional[Union[str, Path]] = None,
) -> Tuple[str, str]:
    """Resolve (api_key, api_base) from arguments, environment variables, or ./.env.

    Environment variables:
      - ADAPT1_API_KEY
      - ADAPT1_BASE_URL (default: https://api.reilabs.org)
    """
    env_vals = _load_default_dotenv(env_file)

    key = (
        api_key
        or os.environ.get("ADAPT1_API_KEY")
        or env_vals.get("ADAPT1_API_KEY")
        or ""
    ).strip()

    base = (
        api_base
        or os.environ.get("ADAPT1_BASE_URL")
        or env_vals.get("ADAPT1_BASE_URL")
        or DEFAULT_API_BASE
    )
    return key, str(base).strip().rstrip("/")


def get_cache_dir(subdir: Optional[str] = None) -> Path:
    """Return portable cache directory rooted at ADAPT1_CACHE_DIR (default: <repo>/.cache)."""
    env_vals = _load_default_dotenv()
    raw = os.environ.get("ADAPT1_CACHE_DIR") or env_vals.get("ADAPT1_CACHE_DIR")
    base = Path(raw) if raw else (REPO_ROOT / ".cache")
    return (base / subdir) if subdir else base


def build_runtime_stamp(
    server_version: Optional[Mapping[str, Any]] = None,
    *,
    expected_commit_sha: Optional[str] = None,
    expected_schema_version: str = EXPECTED_SCHEMA_VERSION,
    expected_source_fingerprint: Optional[str] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Stamp build metadata from a live GET /version response or recorded dry-run build.

    On live runs (dry_run=False), commit_sha, schema_version, and source_fingerprint
    are taken directly from `server_version`, while `expected_commit_sha` records
    the reference build separately. On dry runs (dry_run=True), the recorded
    expected values are used.
    """
    ver = dict(server_version or {})
    if dry_run:
        commit_sha = str(expected_commit_sha or "").strip()
        schema_version = str(expected_schema_version or EXPECTED_SCHEMA_VERSION).strip()
        source_fingerprint = str(expected_source_fingerprint or "").strip()
    else:
        commit_sha = str(ver.get("commit_sha") or "").strip()
        schema_version = str(ver.get("schema_version") or "").strip()
        source_fingerprint = str(ver.get("source_fingerprint") or "").strip()

    stamp: Dict[str, Any] = {
        "commit_sha": commit_sha,
        "commit_sha_short": commit_sha[:12] if commit_sha else "",
        "schema_version": schema_version,
    }
    if expected_commit_sha:
        exp_sha = str(expected_commit_sha).strip()
        stamp["expected_commit_sha"] = exp_sha
        stamp["expected_commit_sha_short"] = exp_sha[:12]
    if source_fingerprint:
        stamp["source_fingerprint"] = source_fingerprint
    elif expected_source_fingerprint and not dry_run:
        stamp["expected_source_fingerprint"] = str(expected_source_fingerprint).strip()
    return stamp
