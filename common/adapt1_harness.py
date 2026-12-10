"""Shared experiment harness for Adapt-1 live and --dry-run execution (stdlib only)."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import errno
import hashlib
from http import HTTPStatus
import http.client
import json
import math
from pathlib import Path
import random
import re
import socket
import ssl
import tempfile
import time
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple, Union
import urllib.parse
import uuid

from .adapt1_client import extract_value_model_sha256
from .env import (
    AUTH_SCHEME,
    DEFAULT_API_BASE,
    DEFAULT_USER_AGENT,
    EXPECTED_SCHEMA_VERSION,
    REPO_ROOT,
    get_cache_dir,
    resolve_api_config,
    utc_now_iso,
)

MAX_BATCH_OPS = 50
MAX_BATCH_OPS_RULES = 25
MAX_VALUE_OBSERVE_OPS = 50
MAX_VALUE_PREDICT_OPS = 256
MIN_EVENT_GAP_S = 60.0
RETRY_HTTP_STATUSES: frozenset[int] = frozenset({429, 502, 503, 504})
DEFAULT_MAX_RETRIES = 6

_PREFIX_RE = re.compile(r"^[a-z][a-z0-9\-]{1,23}\Z")
_HEX64_EXACT_RE = re.compile(r"^[0-9a-fA-F]{64}\Z")
_AUTH_HEADER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{8,}", re.IGNORECASE)


class Adapt1HarnessError(RuntimeError):
    """Base error for Adapt-1 harness protocol or lifecycle violations."""


class PartialFailure207Error(Adapt1HarnessError):
    """Raised on HTTP 207 or partial_failure responses."""


class SerialDomainViolationError(Adapt1HarnessError):
    """Raised when more than one temporary domain is active at once."""


class ProtectedDomainError(Adapt1HarnessError):
    """Raised when attempting to create or delete a protected domain."""


class BudgetExceededError(Adapt1HarnessError):
    """Raised before issuing a request that would exceed hard_call_cap."""


class EventContractError(Adapt1HarnessError):
    """Raised on invalid event inputs or accepted=False responses."""


class ValueContractError(Adapt1HarnessError):
    """Raised on invalid /value/* request payloads."""


class TeardownVerificationError(Adapt1HarnessError):
    """Raised when DELETE 200 -> GET 404 teardown verification fails."""


class APIStatusError(Adapt1HarnessError):
    """Raised on unexpected non-2xx HTTP responses."""

    def __init__(self, status: int, op_name: str, detail: str) -> None:
        self.status = int(status)
        self.op_name = str(op_name)
        self.detail = str(detail)
        super().__init__(f"{op_name} failed with HTTP {self.status}: {self.detail}")


def parse_utc_iso(raw: str) -> datetime:
    if not isinstance(raw, str) or not raw.strip():
        raise Adapt1HarnessError("Timestamp must be a non-empty ISO-8601 UTC string.")
    s = raw.strip().replace(" ", "T")
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    elif re.search(r"[+-]\d{2}$", s):
        s = s + ":00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError as exc:
        raise Adapt1HarnessError(f"Invalid ISO-8601 timestamp {raw!r}: {exc}") from exc
    if dt.tzinfo is None:
        raise Adapt1HarnessError(f"Timestamp {raw!r} must include an explicit UTC offset.")
    return dt.astimezone(timezone.utc)


def extract_domain_ids(resp: Any) -> List[str]:
    if isinstance(resp, list):
        out: List[str] = []
        for item in resp:
            if isinstance(item, Mapping):
                val = str(item.get("domain_id") or item.get("id") or "").strip()
            else:
                val = str(item).strip()
            if val:
                out.append(val)
        return sorted(set(out))
    if isinstance(resp, Mapping):
        for k in ("domains", "items", "data", "results"):
            if isinstance(resp.get(k), list):
                return extract_domain_ids(resp[k])
    return []


def round6(val: Any) -> Optional[float]:
    """Round finite numeric values to 6 decimal places."""
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError(f"Expected numeric float for round6, got bool {val!r}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite float encountered in round6: {val!r}")
    out = round(fv, 6)
    return 0.0 if out == 0.0 else out


def prefix_sha256(digest: Optional[str]) -> Optional[str]:
    """Ensure a 64-hex SHA-256 digest carries a 'sha256:' prefix."""
    if digest is None:
        return None
    s = str(digest).strip()
    if not s:
        return s
    if s.lower().startswith("sha256:"):
        rest = s[7:].strip()
        if _HEX64_EXACT_RE.match(rest):
            return f"sha256:{rest.lower()}"
        raise ValueError(f"Malformed sha256:-prefixed digest (len={len(rest)})")
    if _HEX64_EXACT_RE.match(s):
        return f"sha256:{s.lower()}"
    raise ValueError(f"Expected 64-hex SHA-256 digest, got len={len(s)}")


def strip_sha256_prefix(digest: str) -> str:
    """Strip 'sha256:' prefix for wire fields expecting 64-hex."""
    s = str(digest).strip()
    if s.lower().startswith("sha256:"):
        s = s[7:].strip()
    if not _HEX64_EXACT_RE.match(s):
        raise ValueError("Outbound wire SHA-256 must be a valid 64-hex digest.")
    return s.lower()


def _sha256_bytes_prefixed(raw: bytes) -> str:
    return f"sha256:{hashlib.sha256(raw).hexdigest()}"


def _canonical_sha256_prefixed(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return _sha256_bytes_prefixed(raw)


def _reject_non_rfc(token: str) -> None:
    raise ValueError(f"Non-RFC-8259 JSON constant encountered: {token!r}")


def _reject_dup_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def loads_strict_json(raw_text: str) -> Any:
    return json.loads(raw_text, parse_constant=_reject_non_rfc, object_pairs_hook=_reject_dup_keys)


def scrub_str(text: Any, secrets: Sequence[str] = ()) -> str:
    """Redact API keys and Authorization headers from text."""
    s = str(text)
    for sec in secrets:
        if sec and len(sec) >= 6:
            s = s.replace(sec, "<redacted_key>")
            s = s.replace(sec.lower(), "<redacted_key>")
    return _AUTH_HEADER_RE.sub("Bearer <redacted>", s)


def scrub_obj(
    obj: Any,
    secrets: Sequence[str] = (),
    *,
    key_name: str = "",
) -> Any:
    """Normalize JSON-compatible values and redact API keys / Authorization headers."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at key={key_name!r}: {obj!r}")
        return float(obj)
    if isinstance(obj, str):
        sec_low = {str(x).strip().lower() for x in secrets if x}
        if obj.strip().lower() in sec_low:
            return "<redacted_key>"
        return scrub_str(obj, secrets=secrets)
    if isinstance(obj, Mapping):
        return {
            str(k): scrub_obj(v, secrets=secrets, key_name=str(k))
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [scrub_obj(v, secrets=secrets, key_name=key_name) for v in obj]
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return scrub_obj(obj.tolist(), secrets=secrets, key_name=key_name)
    if hasattr(obj, "item") and callable(obj.item):
        return scrub_obj(obj.item(), secrets=secrets, key_name=key_name)
    return scrub_str(obj, secrets=secrets)


def write_strict_json_atomic(
    path: Path,
    obj: Any,
    *,
    secrets: Sequence[str] = (),
    indent: Optional[int] = 2,
) -> bytes:
    """Atomically write strict RFC-8259 UTF-8 JSON with API-key redaction."""
    clean = scrub_obj(obj, secrets=secrets)
    if indent is None:
        text = json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    else:
        text = json.dumps(clean, sort_keys=True, indent=indent, allow_nan=False) + "\n"
    raw = text.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        tmp.write_bytes(raw)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return raw


def _append_strict_jsonl(
    path: Path,
    record: Mapping[str, Any],
    *,
    secrets: Sequence[str] = (),
) -> str:
    clean = scrub_obj(dict(record), secrets=secrets)
    line = json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
        fh.flush()
    return line


def _assert_lowercase_tokens(tokens: Iterable[str], label: str = "tokens") -> None:
    for tok in tokens:
        if not isinstance(tok, str) or not tok.strip() or tok != tok.lower():
            raise Adapt1HarnessError(
                f"Expected non-empty lowercase token ({label}), got {tok!r}"
            )


class MonotonicUTCClock:
    """Generator producing strictly monotonic ISO-8601 UTC timestamps spaced >= 60s apart."""

    def __init__(self, start_iso: str = "2026-06-01T00:00:00Z", step_s: int = 120) -> None:
        if isinstance(step_s, bool) or int(step_s) < 60:
            raise Adapt1HarnessError(f"Timestamp step_s must be >= 60s, got {step_s!r}")
        self._cur = parse_utc_iso(start_iso)
        self._step = timedelta(seconds=int(step_s))
        self._last: Optional[datetime] = None

    def next_iso(self) -> str:
        ts = self._cur
        if self._last is not None and (ts - self._last).total_seconds() < MIN_EVENT_GAP_S - 1e-6:
            raise Adapt1HarnessError("Event timestamp gap must be >= 60s.")
        self._last = ts
        self._cur = ts + self._step
        return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


class AtomicResumeCache:
    """Per-cell JSON cache with strict RFC-8259 serialization and SHA-256 verification."""

    def __init__(self, cache_dir: Path, *, secrets: Sequence[str] = ()) -> None:
        self.cache_dir = Path(cache_dir)
        self._secrets = tuple(secrets)

    def _key_path(self, cell_key: str) -> Path:
        clean = re.sub(r"[^a-zA-Z0-9._\-]+", "_", str(cell_key).strip()).strip("._")
        if not clean or ".." in clean or len(clean) > 160:
            raise Adapt1HarnessError(f"Invalid cache cell_key: {cell_key!r}")
        return self.cache_dir / f"{clean}.json"

    def has(self, cell_key: str) -> bool:
        return self._key_path(cell_key).is_file()

    def save(self, cell_key: str, payload: Mapping[str, Any]) -> Dict[str, Any]:
        clean_payload = scrub_obj(dict(payload), secrets=self._secrets)
        digest = _canonical_sha256_prefixed(clean_payload)
        envelope = {
            "cell_key": str(cell_key),
            "payload": clean_payload,
            "payload_sha256": digest,
            "saved_utc": utc_now_iso(),
        }
        p = self._key_path(cell_key)
        raw = write_strict_json_atomic(p, envelope, secrets=self._secrets, indent=2)
        return {"cell_key": str(cell_key), "bytes": len(raw), "payload_sha256": digest}

    def load(self, cell_key: str, *, verify_sha: bool = True) -> Optional[Dict[str, Any]]:
        p = self._key_path(cell_key)
        if not p.is_file():
            return None
        env = loads_strict_json(p.read_text(encoding="utf-8"))
        if not isinstance(env, dict) or "payload" not in env or "payload_sha256" not in env:
            raise Adapt1HarnessError(f"Corrupt cache envelope for cell_key={cell_key!r}")
        payload = env["payload"]
        if verify_sha:
            expected = str(env["payload_sha256"])
            actual = _canonical_sha256_prefixed(payload)
            if expected != actual:
                raise Adapt1HarnessError(
                    f"Cache checksum mismatch for {cell_key!r}: expected {expected}, got {actual}"
                )
        return payload

    def list_keys(self) -> List[str]:
        if not self.cache_dir.is_dir():
            return []
        return sorted(p.stem for p in self.cache_dir.glob("*.json") if not p.name.startswith("."))


def _prefill_event_values(
    values: Mapping[str, Any],
    required_input_keys: Sequence[str],
    fill_values: Optional[Mapping[str, Any]] = None,
    *,
    target_keys: Sequence[str] = (),
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    fills = dict(fill_values or {})
    for k, v in values.items():
        if v is None:
            continue
        if isinstance(v, float) and not math.isfinite(v):
            continue
        out[str(k)] = v

    for raw_k in required_input_keys:
        k = raw_k[7:] if str(raw_k).startswith("values.") else str(raw_k)
        if k not in out:
            if k in fills and fills[k] is not None and not (isinstance(fills[k], float) and not math.isfinite(fills[k])):
                out[k] = fills[k]
            else:
                raise EventContractError(
                    f"Required input key {k!r} missing or non-finite with no fill value."
                )

    for raw_t in target_keys:
        tk = raw_t[7:] if str(raw_t).startswith("values.") else str(raw_t)
        if tk not in out:
            raise EventContractError(f"Target key {tk!r} missing or non-finite.")
    return out


def _assert_event_accepted(resp: Any, *, label: str = "POST /events") -> None:
    if isinstance(resp, Mapping) and resp.get("accepted") is False:
        raise EventContractError(f"Event rejected on {label}: accepted=false.")


def omit_missing_query_values(
    values: Mapping[str, Any],
    *,
    drop_keys: Iterable[str] = (),
) -> Dict[str, Any]:
    """Build query context.values omitting missing, dropped, None, or non-finite keys."""
    drops = {k[7:] if str(k).startswith("values.") else str(k) for k in drop_keys}
    clean: Dict[str, Any] = {}
    for raw_k, v in values.items():
        k = str(raw_k)
        if k in drops or v is None:
            continue
        if isinstance(v, float) and not math.isfinite(v):
            continue
        clean[k] = v
    return {"values": clean}


def validate_value_train_options(
    options: Mapping[str, Any],
    *,
    install: bool = False,
) -> None:
    """Validate ValueTrainOptions against the API contract."""
    mt = str(options.get("model_type", "mlp_v2"))
    if mt not in ("linear", "mlp_v2", "object_value"):
        raise ValueContractError(f"Invalid model_type {mt!r}; allowed: linear|mlp_v2|object_value.")
    loss_fn = str(options.get("loss_function", "squared"))
    if loss_fn not in ("squared", "log_loss"):
        raise ValueContractError(f"loss_function must be squared|log_loss, got {loss_fn!r}.")
    sel_obj = str(options.get("selection_objective", "prediction"))
    if sel_obj not in ("prediction", "comparison_regret", "adaptation_prediction"):
        raise ValueContractError(f"Invalid selection_objective: {sel_obj!r}")
    refit_full = bool(options.get("refit_full_after_selection", False))

    if refit_full and install:
        raise ValueContractError("Invalid option combination: refit_full_after_selection=True with install=True.")

    if "dense_hidden_dimensions" in options and options["dense_hidden_dimensions"] is not None:
        dhd = options["dense_hidden_dimensions"]
        if isinstance(dhd, bool) or not isinstance(dhd, int) or dhd < 8 or dhd > 256:
            raise ValueContractError(
                f"dense_hidden_dimensions must be scalar int in [8, 256], got {dhd!r}"
            )

    if mt == "object_value" and options.get("dense_inputs", True) is not False:
        raise ValueContractError("Invalid option combination: model_type='object_value' with dense_inputs=True.")


def _validate_value_observations(observations: Sequence[Mapping[str, Any]]) -> None:
    for idx, obs in enumerate(observations):
        for req in ("record_id", "episode_id", "step"):
            if req not in obs:
                raise ValueContractError(f"observation[{idx}] missing field {req!r}")
        sup_count = sum(1 for k in ("target", "outcome", "continuation") if obs.get(k) is not None)
        if sup_count > 1:
            raise ValueContractError(
                f"observation[{idx}]: target, outcome, and continuation are mutually exclusive."
            )
        if obs.get("target") is not None:
            t = float(obs["target"])
            if not math.isfinite(t) or t < 0.0 or t > 1.0:
                raise ValueContractError(f"observation[{idx}].target must be in [0, 1], got {t!r}")
        for fmap_key in ("policy_features", "context", "conditions"):
            fmap = obs.get(fmap_key)
            if isinstance(fmap, Mapping):
                for fk, fv in fmap.items():
                    if fv is None or isinstance(fv, bool) or not isinstance(fv, (int, float)) or not math.isfinite(float(fv)):
                        raise ValueContractError(
                            f"Invalid value at {fmap_key}.{fk!r} in observation[{idx}]."
                        )


def _validate_value_predict_inputs(inputs: Sequence[Mapping[str, Any]]) -> None:
    for idx, item in enumerate(inputs):
        if "metadata" in item:
            raise ValueContractError(f"ValueInput[{idx}] must not include 'metadata'.")
        for fmap_key in ("policy_features", "context", "conditions"):
            fmap = item.get(fmap_key)
            if isinstance(fmap, Mapping):
                for fk, fv in fmap.items():
                    if fv is None or isinstance(fv, bool) or not isinstance(fv, (int, float)) or not math.isfinite(float(fv)):
                        raise ValueContractError(
                            f"ValueInput[{idx}].{fmap_key}.{fk!r} must be a finite float."
                        )


def _extract_errno(exc: BaseException) -> Optional[int]:
    cur: Optional[BaseException] = exc
    seen: Set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        en = getattr(cur, "errno", None)
        if isinstance(en, int):
            return en
        reason = getattr(cur, "reason", None)
        if isinstance(reason, BaseException):
            cur = reason
            continue
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
    return None


ConnectionFactory = Callable[[str, int, float, ssl.SSLContext], Any]


class Adapt1LiveHarness:
    """Experiment runner with serial 1-domain lifecycle, resume cache, and --dry-run metering."""

    def __init__(
        self,
        *,
        domain_prefix: str = "exp-",
        hard_call_cap: int = 5000,
        output_dir: Union[str, Path, None] = None,
        dry_run: bool = False,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        timeout_s: float = 60.0,
        max_retries: int = DEFAULT_MAX_RETRIES,
        seed: int = 20261207,
        protected_domains: Iterable[str] = (),
        connection_factory: Optional[ConnectionFactory] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        quiet: bool = False,
    ) -> None:
        pref = str(domain_prefix).strip().lower()
        if not pref.endswith("-"):
            pref = f"{pref}-"
        if not _PREFIX_RE.match(pref):
            raise Adapt1HarnessError(
                f"Invalid domain_prefix {domain_prefix!r}; expected lowercase alphanumeric + hyphen."
            )
        self.domain_prefix = pref

        if isinstance(hard_call_cap, bool) or int(hard_call_cap) < 1:
            raise ValueError(f"hard_call_cap must be positive int, got {hard_call_cap!r}")
        self.hard_call_cap = int(hard_call_cap)

        self.output_dir = Path(output_dir) if output_dir is not None else get_cache_dir("runs")
        self.teardown_log_path = self.output_dir / "teardown.jsonl"
        self.dry_run = bool(dry_run)
        self._timeout_s = float(timeout_s)
        self._max_retries = max(1, int(max_retries))
        self._rng = random.Random(int(seed))
        self._sleep = sleep_fn
        self._quiet = bool(quiet)
        self._connection_factory = connection_factory
        self.protected_domains: frozenset[str] = frozenset(str(d) for d in protected_domains)

        if self.dry_run:
            self._secret = ""
            self._host = "dry-run.invalid"
            self._port = 443
            self._api_prefix = "/api/v1"
        else:
            key, raw_base = resolve_api_config(api_key=api_key, api_base=api_base)
            if not key:
                raise Adapt1HarnessError(
                    "ADAPT1_API_KEY is not set. Export ADAPT1_API_KEY, add ./.env, or pass --dry-run."
                )
            self._secret = key
            origin = raw_base[: -len("/api/v1")] if raw_base.endswith("/api/v1") else raw_base
            self._api_prefix = "/api/v1"
            parsed = urllib.parse.urlparse(origin)
            if parsed.scheme != "https" or not parsed.hostname:
                raise Adapt1HarnessError("Configured API base URL must use https with a valid hostname.")
            self._host = parsed.hostname
            self._port = parsed.port or 443

        self._ssl_ctx = ssl.create_default_context()
        self._conn: Optional[Any] = None
        self.cache = AtomicResumeCache(
            self.output_dir / "cache",
            secrets=(self._secret,) if self._secret else (),
        )

        self.total_calls: int = 0
        self.calls_by_op: Dict[str, int] = {}
        self.http_207_count: int = 0
        self.retries: Dict[str, int] = {
            "total": 0,
            "http_429": 0,
            "http_5xx": 0,
            "http_conflict_lock": 0,
            "net_reset": 0,
        }
        self.schema_version: str = EXPECTED_SCHEMA_VERSION if self.dry_run else ""
        self.server_version: str = "dry-run" if self.dry_run else ""
        self.commit_sha: str = ""
        self.source_fingerprint: str = ""
        self.version_payload: Dict[str, Any] = {}
        self.pre_domains: List[str] = []
        self.post_domains: List[str] = []
        self.active_domain: Optional[str] = None
        self.domains_created: List[str] = []
        self.cleanup_entries: List[Dict[str, Any]] = []
        self._event_last_ts: Dict[str, datetime] = {}
        self._dry_run_counter: int = 0
        self._dry_run_last_cand_sha: Dict[str, str] = {}
        self._dry_run_installed_sha: Dict[str, str] = {}
        self._dry_run_frozen: Dict[str, bool] = {}

    def __enter__(self) -> "Adapt1LiveHarness":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _secrets(self) -> Tuple[str, ...]:
        return (self._secret,) if self._secret else ()

    def log(self, msg: str) -> None:
        if self._quiet:
            return
        mode = "DRY" if self.dry_run else "LIVE"
        print(f"[{utc_now_iso()}][{mode}] {scrub_str(msg, self._secrets())}", flush=True)

    def _ensure_conn(self) -> Any:
        if self._conn is None:
            if self._connection_factory is not None:
                self._conn = self._connection_factory(self._host, self._port, self._timeout_s, self._ssl_ctx)
            else:
                self._conn = http.client.HTTPSConnection(
                    self._host,
                    self._port,
                    timeout=self._timeout_s,
                    context=self._ssl_ctx,
                )
        return self._conn

    def _check_budget(self, reserve: int = 1, *, is_teardown: bool = False) -> None:
        safety = 0 if is_teardown else (3 if self.active_domain is not None else 1)
        if self.total_calls + reserve + safety > self.hard_call_cap:
            raise BudgetExceededError(
                f"Call budget cap hit: total={self.total_calls}, "
                f"reserve={reserve}, reserved_teardown={safety}, cap={self.hard_call_cap}"
            )

    def _bump(self, op_name: str) -> None:
        self.total_calls += 1
        self.calls_by_op[op_name] = self.calls_by_op.get(op_name, 0) + 1

    def _dry_run_response(
        self,
        method: str,
        full_path: str,
        payload: Optional[Mapping[str, Any]],
        op_name: str,
    ) -> Tuple[int, Any, bytes, float]:
        self._check_budget(
            reserve=1,
            is_teardown=(op_name in ("delete_domain", "verify_404", "postflight_domains")),
        )
        self._bump(op_name)
        self._dry_run_counter += 1
        m = method.upper()
        p = urllib.parse.urlsplit(full_path).path
        if m == "GET" and p.endswith("/version"):
            body: Any = {"schema_version": EXPECTED_SCHEMA_VERSION, "version": "dry-run"}
            st = 200
        elif m == "GET" and p.endswith("/domains"):
            body = {"domains": []}
            st = 200
        elif m == "POST" and p.endswith("/domains"):
            body = {"domain_id": (payload or {}).get("domain_id"), "status": "created"}
            st = 201
        elif m == "DELETE" and "/domains/" in p:
            body = {"status": "deleted"}
            st = 200
        elif m == "GET" and "/domains/" in p:
            body = {"detail": "not found"}
            st = 404
        elif m == "POST" and p.endswith("/query"):
            did = p.split("/domains/", 1)[1].split("/", 1)[0]
            body = {
                "decision_id": f"dry-dec-{self._dry_run_counter:06d}",
                "domain_id": did,
                "transition_prediction": {
                    "futures": {"omitted_probability": 0.0, "marginals": {}, "branches": []}
                },
            }
            st = 200
        elif m == "POST" and (p.endswith("/batch") or p.endswith("/feedback") or p.endswith("/events")):
            body = {"status": "ok", "accepted": True}
            st = 201
        elif m == "POST" and p.endswith("/explain"):
            body = {"learning_state": {"subsystems": {}}, "policy_scores": []}
            st = 200
        elif m == "POST" and p.endswith("/value/configure"):
            body = {"status": "configured"}
            st = 200
        elif m == "POST" and p.endswith("/value/observe"):
            did = p.split("/domains/", 1)[1].split("/", 1)[0]
            if self._dry_run_frozen.get(did):
                body = {"detail": "value learner is frozen"}
                st = int(HTTPStatus.CONFLICT)
            else:
                body = {"status": "ok", "accepted": len((payload or {}).get("observations") or [])}
                st = 200
        elif m == "POST" and p.endswith("/value/train"):
            did = p.split("/domains/", 1)[1].split("/", 1)[0]
            csha = hashlib.sha256(f"dry-model-{did}-{self._dry_run_counter}".encode("ascii")).hexdigest()
            self._dry_run_last_cand_sha[did] = csha
            body = {"status": "accepted", "job_id": f"dry-job-{self._dry_run_counter}"}
            st = 202
        elif m == "POST" and p.endswith("/value/state"):
            did = p.split("/domains/", 1)[1].split("/", 1)[0]
            csha = self._dry_run_last_cand_sha.get(did)
            isha = self._dry_run_installed_sha.get(did)
            body = {
                "training": {"status": "candidate" if csha else "idle"},
                "candidate": {"model_sha256": csha} if csha else None,
                "model": {"model_sha256": isha} if isha else None,
                "frozen": bool(self._dry_run_frozen.get(did, False)),
            }
            st = 200
        elif m == "POST" and p.endswith("/value/predict"):
            n_in = len((payload or {}).get("inputs") or [])
            body = {"predictions": [{"prediction": 0.5} for _ in range(n_in)]}
            st = 200
        elif m == "POST" and p.endswith("/value/promote"):
            did = p.split("/domains/", 1)[1].split("/", 1)[0]
            self._dry_run_installed_sha[did] = str((payload or {}).get("expected_model_sha256") or "")
            body = {"status": "promoted"}
            st = 200
        elif m == "POST" and p.endswith("/value/reset"):
            did = p.split("/domains/", 1)[1].split("/", 1)[0]
            self._dry_run_frozen[did] = False
            self._dry_run_installed_sha.pop(did, None)
            self._dry_run_last_cand_sha.pop(did, None)
            body = {"status": "reset"}
            st = 200
        else:
            body = {"status": "ok"}
            st = 200
        raw = json.dumps(body, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return st, body, raw, 0.0

    def raw_request(
        self,
        method: str,
        full_path: str,
        payload: Optional[Mapping[str, Any]] = None,
        *,
        op_name: str,
        is_teardown: bool = False,
        allow_error_statuses: Tuple[int, ...] = (),
        retry_conflict_lock: bool = True,
    ) -> Tuple[int, Any, bytes, float]:
        body_bytes: Optional[bytes] = None
        if payload is not None:
            body_bytes = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")

        if self.dry_run:
            return self._dry_run_response(method, full_path, payload, op_name)

        headers = {
            "Authorization": f"{AUTH_SCHEME} {self._secret}",
            "Accept": "application/json",
            "User-Agent": DEFAULT_USER_AGENT,
            "Connection": "keep-alive",
        }
        if body_bytes is not None:
            headers["Content-Type"] = "application/json"

        for attempt in range(self._max_retries):
            self._check_budget(reserve=1, is_teardown=is_teardown)
            t0 = time.perf_counter()
            try:
                conn = self._ensure_conn()
                conn.request(method.upper(), full_path, body=body_bytes, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                status = int(resp.status)
                self._bump(op_name)
            except (http.client.HTTPException, OSError, socket.timeout, TimeoutError) as exc:
                self.close()
                en = _extract_errno(exc)
                if en in (errno.EPERM, errno.EACCES, errno.ENETUNREACH) or isinstance(exc, socket.gaierror):
                    raise
                if attempt + 1 < self._max_retries:
                    self.retries["total"] += 1
                    self.retries["net_reset"] += 1
                    delay = min(10.0, 0.35 * (2**attempt) + self._rng.uniform(0.05, 0.25))
                    self._sleep(delay)
                    continue
                raise

            if status == 207:
                self.http_207_count += 1
                snippet = scrub_str(raw[:300].decode("utf-8", errors="replace"), self._secrets())
                raise PartialFailure207Error(f"HTTP 207 on {op_name}: {snippet}")

            body_text = raw.decode("utf-8", errors="replace") if raw else ""
            parsed_body: Any = None
            if raw:
                try:
                    parsed_body = loads_strict_json(body_text)
                except ValueError:
                    parsed_body = body_text

            if (
                isinstance(parsed_body, Mapping)
                and str(parsed_body.get("status", "")).strip().lower() == "partial_failure"
            ):
                self.http_207_count += 1
                snippet = scrub_str(body_text[:300], self._secrets())
                raise PartialFailure207Error(f"partial_failure on {op_name}: {snippet}")

            conflict_retry = retry_conflict_lock and status == int(HTTPStatus.CONFLICT)
            if (status in RETRY_HTTP_STATUSES or conflict_retry) and status not in allow_error_statuses:
                if attempt + 1 < self._max_retries:
                    self.retries["total"] += 1
                    if status == 429:
                        self.retries["http_429"] += 1
                    elif conflict_retry:
                        self.retries["http_conflict_lock"] += 1
                    else:
                        self.retries["http_5xx"] += 1
                    delay = min(15.0, 0.5 * (2**attempt) + self._rng.uniform(0.05, 0.35))
                    self._sleep(delay)
                    continue

            if status >= 400 and status not in allow_error_statuses:
                raise APIStatusError(status, op_name, scrub_str(body_text[:320], self._secrets()))

            return status, parsed_body, raw, dt_ms

        raise Adapt1HarnessError(f"Exhausted retries on {op_name}")

    def api(
        self,
        method: str,
        rel_path: str,
        payload: Optional[Mapping[str, Any]] = None,
        *,
        op_name: str,
        is_teardown: bool = False,
        allow_error_statuses: Tuple[int, ...] = (),
        retry_conflict_lock: bool = True,
        max_batch_ops: int = MAX_BATCH_OPS,
    ) -> Tuple[int, Any, float]:
        rp = rel_path if rel_path.startswith("/") else f"/{rel_path}"
        if (
            method.upper() == "POST"
            and urllib.parse.urlsplit(rp).path.endswith("/batch")
            and isinstance(payload, Mapping)
        ):
            ops = payload.get("operations") or []
            if not isinstance(ops, list) or len(ops) == 0:
                raise Adapt1HarnessError("POST /batch expects a non-empty operations list.")
            if len(ops) > max_batch_ops:
                raise Adapt1HarnessError(f"Batch size {len(ops)} exceeds limit {max_batch_ops}.")
        st, body, _, dt_ms = self.raw_request(
            method,
            f"{self._api_prefix}{rp}",
            payload,
            op_name=op_name,
            is_teardown=is_teardown,
            allow_error_statuses=allow_error_statuses,
            retry_conflict_lock=retry_conflict_lock,
        )
        return st, body, dt_ms

    def verify_version(self, *, strict_schema: bool = False) -> Dict[str, Any]:
        st, ver, _, dt_ms = self.raw_request("GET", "/version", op_name="get_version", allow_error_statuses=(404,))
        if st == 404:
            st, ver, _, dt_ms = self.raw_request("GET", f"{self._api_prefix}/version", op_name="get_version")
        if st != 200 or not isinstance(ver, dict):
            raise APIStatusError(st, "get_version", "invalid version payload")
        sv = str(ver.get("schema_version") or "").strip()
        srv = str(ver.get("version") or "").strip()
        sha = str(ver.get("commit_sha") or "").strip()
        sfp = str(ver.get("source_fingerprint") or "").strip()
        self.schema_version = sv
        self.server_version = srv
        self.commit_sha = sha
        self.source_fingerprint = sfp
        vp: Dict[str, Any] = {"schema_version": sv, "version": srv, "commit_sha": sha}
        if sfp:
            vp["source_fingerprint"] = sfp
        self.version_payload = dict(vp)
        if strict_schema and sv != EXPECTED_SCHEMA_VERSION:
            raise Adapt1HarnessError(
                f"Schema version mismatch: got {sv!r}, expected {EXPECTED_SCHEMA_VERSION!r}"
            )
        vp["rtt_ms"] = dt_ms
        return vp

    def list_domains(self, *, op_name: str = "list_domains", is_teardown: bool = False) -> Tuple[List[str], float]:
        _, body, dt_ms = self.api("GET", "/domains", op_name=op_name, is_teardown=is_teardown)
        return extract_domain_ids(body), dt_ms

    def preflight(self, *, strict_schema: bool = False, require_zero_temp: bool = False) -> Dict[str, Any]:
        ver_info = self.verify_version(strict_schema=strict_schema)
        doms, dt_d = self.list_domains(op_name="preflight_domains")
        self.pre_domains = list(doms)
        temp_doms = [d for d in doms if d.startswith(self.domain_prefix) and d not in self.protected_domains]
        if require_zero_temp and temp_doms:
            raise Adapt1HarnessError(
                f"Pre-flight aborted: found {len(temp_doms)} active temp domain(s) matching {self.domain_prefix!r}: {temp_doms}"
            )
        return {
            "version": ver_info,
            "pre_domains_all": list(doms),
            "pre_temp_domains": temp_doms,
            "pre_temp_count": len(temp_doms),
            "domains_rtt_ms": dt_d,
        }

    def postflight(self, *, require_zero_leaked: bool = True) -> Dict[str, Any]:
        doms, dt_d = self.list_domains(op_name="postflight_domains", is_teardown=True)
        self.post_domains = list(doms)
        temp_doms = [d for d in doms if d.startswith(self.domain_prefix) and d not in self.protected_domains]
        new_leaked = sorted(set(doms) - set(self.pre_domains))
        out = {
            "post_domains_all": list(doms),
            "post_temp_domains": temp_doms,
            "post_temp_count": len(temp_doms),
            "new_leaked_domains": new_leaked,
            "pre_equals_post": bool(sorted(self.pre_domains) == sorted(doms)),
            "domains_rtt_ms": dt_d,
        }
        if require_zero_leaked and new_leaked:
            raise TeardownVerificationError(f"Post-flight leak check failed: new_leaked={new_leaked}")
        return out

    def make_domain_id(self, tag: str) -> str:
        clean = re.sub(r"[^a-z0-9]+", "-", str(tag).lower()).strip("-")[:18] or "tmp"
        suffix = f"dry{self._dry_run_counter:03d}" if self.dry_run else uuid.uuid4().hex[:6]
        return f"{self.domain_prefix}{clean}-{suffix}"

    def _teardown_domain(self, did: str, sess: str, tag: str) -> Dict[str, Any]:
        if did in self.protected_domains or did in self.pre_domains:
            raise ProtectedDomainError(f"Refusing to delete protected domain {did!r}")
        if not did.startswith(self.domain_prefix):
            raise ProtectedDomainError(f"Refusing to delete domain outside prefix {self.domain_prefix!r}: {did!r}")

        q = urllib.parse.urlencode({"session_id": sess})
        quoted = urllib.parse.quote(did, safe="")
        st_del, _, dt_del = self.api(
            "DELETE",
            f"/domains/{quoted}?{q}",
            op_name="delete_domain",
            is_teardown=True,
            allow_error_statuses=(404,),
        )
        st_get, _, dt_get = self.api(
            "GET",
            f"/domains/{quoted}?{q}",
            op_name="verify_404",
            is_teardown=True,
            allow_error_statuses=(404,),
        )
        if st_get != 404 and not self.dry_run:
            self._sleep(0.5)
            st_get, _, dt_get = self.api(
                "GET",
                f"/domains/{quoted}?{q}",
                op_name="verify_404",
                is_teardown=True,
                allow_error_statuses=(404,),
            )

        entry = {
            "delete_status": int(st_del),
            "domain_id": did,
            "dry_run": self.dry_run,
            "rtt_delete_ms": dt_del,
            "rtt_verify_ms": dt_get,
            "tag": str(tag),
            "ts_utc": utc_now_iso(),
            "verified_404": bool(st_del == 200 and st_get == 404),
            "verify_get_status": int(st_get),
        }
        self.cleanup_entries.append(entry)
        _append_strict_jsonl(self.teardown_log_path, entry, secrets=self._secrets())
        self._event_last_ts.pop(did, None)
        if not entry["verified_404"]:
            raise TeardownVerificationError(
                f"Teardown DELETE 200 -> GET 404 failed for {did!r}: DELETE={st_del}, GET={st_get}"
            )
        return entry

    @contextmanager
    def temp_domain(self, tag: str, spec: Mapping[str, Any]) -> Iterator[Tuple[str, str, Dict[str, Any]]]:
        """Serial 1-domain context manager guaranteeing DELETE 200 -> GET 404 cleanup."""
        if self.active_domain is not None:
            raise SerialDomainViolationError(f"Domain {self.active_domain!r} is still active.")
        did = self.make_domain_id(tag)
        if did in self.protected_domains or did in self.pre_domains:
            raise ProtectedDomainError(f"Generated domain_id collides with protected domain {did!r}")
        for hyp in spec.get("hypotheses") or []:
            if isinstance(hyp, Mapping):
                for tok_k in ("policy", "relation"):
                    if hyp.get(tok_k) is not None:
                        _assert_lowercase_tokens([str(hyp[tok_k])], f"hypothesis.{tok_k}")
        for rel in (spec.get("schema") or {}).get("relations") or []:
            _assert_lowercase_tokens([str(rel)], "schema.relations")

        sess = f"s-{did}"
        payload = dict(spec)
        payload["domain_id"] = did
        payload["session_id"] = sess
        self._check_budget(reserve=3, is_teardown=False)
        st, body, dt_ms = self.api("POST", "/domains", payload, op_name="create_domain")
        if st not in (200, 201):
            raise APIStatusError(st, "create_domain", f"unexpected status {st}")
        self.active_domain = did
        self.domains_created.append(did)
        try:
            yield did, sess, {"status": st, "rtt_ms": dt_ms, "body": body}
        finally:
            try:
                self._teardown_domain(did, sess, tag)
            finally:
                self.active_domain = None

    def _validate_event_ts(self, did: str, ts_iso: str) -> None:
        dt = parse_utc_iso(ts_iso)
        prev = self._event_last_ts.get(did)
        if prev is not None:
            gap = (dt - prev).total_seconds()
            if gap < MIN_EVENT_GAP_S - 1e-6:
                raise Adapt1HarnessError(
                    f"Timestamp spacing violation on {did!r}: gap {gap:.2f}s < 60s ({ts_iso})"
                )
        self._event_last_ts[did] = dt

    def post_events_batch_safe(
        self,
        did: str,
        sess: str,
        events: Sequence[Mapping[str, Any]],
        *,
        event_type: str,
        required_input_keys: Sequence[str],
        fill_values: Optional[Mapping[str, Any]] = None,
        target_keys: Sequence[str] = (),
        chunk_size: int = MAX_BATCH_OPS,
        rules_mode: bool = False,
    ) -> List[Tuple[int, float]]:
        """Auto-chunked POST /batch for events."""
        cap = MAX_BATCH_OPS_RULES if rules_mode else MAX_BATCH_OPS
        if chunk_size < 1 or chunk_size > cap:
            raise Adapt1HarnessError(f"Batch chunk_size {chunk_size} exceeds cap {cap}.")
        ops: List[Dict[str, Any]] = []
        for idx, ev in enumerate(events):
            ts = str(ev["timestamp"])
            self._validate_event_ts(did, ts)
            clean_vals = _prefill_event_values(ev["values"], required_input_keys, fill_values, target_keys=target_keys)
            op: Dict[str, Any] = {
                "operation": "event",
                "ref": str(ev.get("ref") or f"ev_{idx:05d}"),
                "event_type": str(ev.get("event_type") or event_type),
                "timestamp": ts,
                "values": clean_vals,
            }
            if ev.get("metadata") is not None:
                op["metadata"] = dict(ev["metadata"])
            ops.append(op)
        results: List[Tuple[int, float]] = []
        for s in range(0, len(ops), chunk_size):
            st, body, dt_ms = self.api(
                "POST",
                f"/domains/{did}/batch",
                {"session_id": sess, "operations": ops[s : s + chunk_size]},
                op_name="post_batch_events",
                max_batch_ops=cap,
            )
            if isinstance(body, Mapping):
                for res_item in body.get("results") or []:
                    _assert_event_accepted(res_item, label=f"batch_event:{res_item.get('ref')}")
            results.append((st, dt_ms))
        return results

    def value_configure(
        self,
        did: str,
        sess: str,
        *,
        relation: str = "scores",
        policy: str = "risk_ranker",
        representation: str = "projected",
        max_samples: int = 2000,
        promotion_mode: str = "prediction",
        minimum_cases: int = 16,
        required_improvement: float = 0.0,
        maximum_prediction_regression: float = 0.05,
    ) -> Tuple[int, Any, float]:
        _assert_lowercase_tokens([relation, policy], "value_configure")
        if representation not in ("projected", "object_graph"):
            raise ValueContractError(f"Invalid representation: {representation!r}")
        if promotion_mode not in ("prediction", "application"):
            raise ValueContractError(f"Invalid promotion mode: {promotion_mode!r}")
        return self.api(
            "POST",
            f"/domains/{did}/value/configure",
            {
                "session_id": sess,
                "config": {
                    "relation": relation,
                    "policy": policy,
                    "representation": representation,
                    "max_samples": int(max_samples),
                    "promotion": {
                        "mode": promotion_mode,
                        "minimum_cases": int(minimum_cases),
                        "required_improvement": float(required_improvement),
                        "maximum_prediction_regression": float(maximum_prediction_regression),
                    },
                },
            },
            op_name="value_configure",
        )

    def value_observe_chunked(
        self,
        did: str,
        sess: str,
        observations: Sequence[Mapping[str, Any]],
        *,
        chunk_size: int = MAX_VALUE_OBSERVE_OPS,
    ) -> List[int]:
        if chunk_size < 1 or chunk_size > MAX_VALUE_OBSERVE_OPS:
            raise ValueContractError(f"value/observe chunk_size must be in [1, {MAX_VALUE_OBSERVE_OPS}]")
        _validate_value_observations(observations)
        statuses: List[int] = []
        for s in range(0, len(observations), chunk_size):
            sub = [dict(o) for o in observations[s : s + chunk_size]]
            st, _, _ = self.api(
                "POST",
                f"/domains/{did}/value/observe",
                {"session_id": sess, "observations": sub},
                op_name="value_observe",
            )
            statuses.append(st)
        return statuses

    def value_train_and_poll(
        self,
        did: str,
        sess: str,
        *,
        request_id: str,
        options: Mapping[str, Any],
        install: bool = False,
        observation_ids: Optional[Sequence[str]] = None,
        warm_start_source: Optional[str] = None,
        expected_initial_model_sha256: Optional[str] = None,
        initial_wait_s: float = 2.0,
        poll_interval_s: float = 2.0,
        timeout_s: float = 120.0,
    ) -> Dict[str, Any]:
        validate_value_train_options(options, install=install)
        payload: Dict[str, Any] = {
            "session_id": sess,
            "request_id": str(request_id),
            "install": bool(install),
            "options": dict(options),
        }
        if observation_ids is not None:
            if len(observation_ids) < 4:
                raise ValueContractError("observation_ids expects at least 4 items.")
            payload["observation_ids"] = [str(x) for x in observation_ids]
        if warm_start_source is not None:
            payload["warm_start_source"] = str(warm_start_source)
        if expected_initial_model_sha256 is not None:
            payload["expected_initial_model_sha256"] = strip_sha256_prefix(expected_initial_model_sha256)

        st_t, _, dt_t = self.api("POST", f"/domains/{did}/value/train", payload, op_name="value_train")
        terminal = {
            "trained",
            "candidate",
            "installed",
            "idle",
            "completed",
            "ready",
            "failed",
            "training_failed",
            "rejected",
            "retained",
        }
        t0 = time.perf_counter()
        if not self.dry_run and initial_wait_s > 0:
            self._sleep(initial_wait_s)
        polls = 0
        last_status = ""
        last_state: Dict[str, Any] = {}
        while True:
            _, state, _ = self.api("POST", f"/domains/{did}/value/state", {"session_id": sess}, op_name="value_state")
            polls += 1
            last_state = state if isinstance(state, dict) else {}
            tr = last_state.get("training") if isinstance(last_state.get("training"), Mapping) else {}
            raw_st = (tr.get("status") if isinstance(tr, Mapping) else None) or last_state.get("training_status") or ""
            last_status = str(raw_st).strip().lower()
            if last_status in terminal:
                break
            if (time.perf_counter() - t0) >= timeout_s:
                raise TimeoutError(f"Timed out polling /value/state for {did!r} (polls={polls}, last={last_status!r})")
            if not self.dry_run and poll_interval_s > 0:
                self._sleep(poll_interval_s)

        cand_raw = extract_value_model_sha256(last_state, source="candidate")
        inst_raw = extract_value_model_sha256(last_state, source="installed")
        return {
            "train_submit_http": st_t,
            "train_submit_rtt_ms": dt_t,
            "terminal_status": last_status,
            "polls": polls,
            "wall_s": round6(time.perf_counter() - t0),
            "candidate_sha256": prefix_sha256(cand_raw) if cand_raw else None,
            "installed_sha256": prefix_sha256(inst_raw) if inst_raw else None,
            "refit_full_after_selection": bool(options.get("refit_full_after_selection", False)),
            "selection_objective": str(options.get("selection_objective", "prediction")),
            "loss_function": str(options.get("loss_function", "squared")),
            "training_ok": last_status in ("candidate", "installed", "trained", "completed", "ready"),
        }

    def value_predict_chunked(
        self,
        did: str,
        sess: str,
        inputs: Sequence[Mapping[str, Any]],
        *,
        model_source: str = "candidate",
        expected_model_sha256: Optional[str] = None,
        chunk_size: int = MAX_VALUE_PREDICT_OPS,
    ) -> List[float]:
        if chunk_size < 1 or chunk_size > MAX_VALUE_PREDICT_OPS:
            raise ValueContractError(f"value/predict chunk_size must be in [1, {MAX_VALUE_PREDICT_OPS}]")
        if model_source not in ("installed", "candidate"):
            raise ValueContractError(f"Invalid model_source: {model_source!r}")
        _validate_value_predict_inputs(inputs)
        preds: List[float] = []
        for s in range(0, len(inputs), chunk_size):
            req: Dict[str, Any] = {
                "session_id": sess,
                "inputs": [dict(x) for x in inputs[s : s + chunk_size]],
                "model_source": model_source,
            }
            if expected_model_sha256 is not None:
                req["expected_model_sha256"] = strip_sha256_prefix(expected_model_sha256)
            _, pb, _ = self.api("POST", f"/domains/{did}/value/predict", req, op_name="value_predict")
            for item in (pb or {}).get("predictions") or []:
                if isinstance(item, Mapping):
                    val = next(
                        (
                            item[k]
                            for k in ("prediction", "predicted_value", "value", "score", "mean")
                            if isinstance(item.get(k), (int, float)) and not isinstance(item.get(k), bool)
                        ),
                        None,
                    )
                    if val is None:
                        raise ValueContractError(f"Unrecognized prediction item keys: {sorted(item.keys())}")
                    preds.append(float(val))
                else:
                    preds.append(float(item))
        return preds

    def value_promote_with_canary(
        self,
        did: str,
        sess: str,
        *,
        expected_model_sha256: str,
        canary_cases: Optional[Sequence[Mapping[str, Any]]] = None,
        minimum_cases: int = 16,
        required_improvement: float = 0.0,
        expected_current_model_sha256: Optional[str] = None,
        refit_full_model: bool = True,
        allow_bare_refit_promote: bool = False,
        allow_409: bool = False,
    ) -> Tuple[int, Any, float]:
        """Promote candidate via inline canary cases."""
        if refit_full_model and canary_cases is None and not allow_bare_refit_promote:
            raise ValueContractError("refit_full candidate expects inline canary_cases.")
        req: Dict[str, Any] = {
            "session_id": sess,
            "expected_model_sha256": strip_sha256_prefix(expected_model_sha256),
        }
        if expected_current_model_sha256 is not None:
            req["expected_current_model_sha256"] = strip_sha256_prefix(expected_current_model_sha256)
        if canary_cases is not None:
            if len(canary_cases) < 2:
                raise ValueContractError("canary_cases expects at least 2 cases.")
            clean_cases: List[Dict[str, Any]] = []
            for idx, cc in enumerate(canary_cases):
                iu = float(cc["incumbent_utility"])
                cu = float(cc["candidate_utility"])
                if not (0.0 <= iu <= 1.0 and 0.0 <= cu <= 1.0):
                    raise ValueContractError(f"canary_cases[{idx}] utilities must be in [0, 1].")
                clean_cases.append(
                    {
                        "case_id": str(cc["case_id"]),
                        "incumbent_utility": round(iu, 6),
                        "candidate_utility": round(cu, 6),
                    }
                )
            req["canary"] = {
                "cases": clean_cases,
                "minimum_cases": int(minimum_cases),
                "required_improvement": float(required_improvement),
            }
        return self.api(
            "POST",
            f"/domains/{did}/value/promote",
            req,
            op_name="value_promote",
            allow_error_statuses=(int(HTTPStatus.CONFLICT),) if allow_409 else (),
            retry_conflict_lock=False,
        )

    def value_reset(self, did: str, sess: str) -> Tuple[int, Any, float]:
        return self.api("POST", f"/domains/{did}/value/reset", {"session_id": sess}, op_name="value_reset")

    def run_summary(self) -> Dict[str, Any]:
        n_created = len(self.domains_created)
        n_verified = sum(1 for e in self.cleanup_entries if e.get("verified_404"))
        return {
            "calls_by_op": dict(sorted(self.calls_by_op.items())),
            "domains_created_count": n_created,
            "domains_verified_404_count": n_verified,
            "all_teardowns_verified_404": bool(n_created == n_verified),
            "dry_run": self.dry_run,
            "hard_call_cap": self.hard_call_cap,
            "headroom_calls": self.hard_call_cap - self.total_calls,
            "http_207_count": self.http_207_count,
            "retries": dict(sorted(self.retries.items())),
            "schema_version": self.schema_version or EXPECTED_SCHEMA_VERSION,
            "serial_max_active_domains": 1,
            "total_http_calls": self.total_calls,
            "within_budget": bool(self.total_calls <= self.hard_call_cap),
        }


def _run_cli_dry_run(args: argparse.Namespace) -> int:
    def _execute(out_dir: Path) -> int:
        with Adapt1LiveHarness(
            domain_prefix=args.domain_prefix,
            hard_call_cap=args.hard_call_cap,
            output_dir=out_dir,
            dry_run=True,
            quiet=True,
        ) as h:
            h.preflight(strict_schema=True, require_zero_temp=True)
            clk = MonotonicUTCClock("2026-06-01T00:00:00Z", 120)
            spec = {
                "schema": {"relations": ["dynamics"]},
                "hypotheses": [{"policy": "default", "relation": "dynamics"}],
            }
            for d_idx in range(args.n_domains):
                with h.temp_domain(f"d{d_idx:03d}", spec) as (did, sess, _):
                    evs = [
                        {"timestamp": clk.next_iso(), "values": {"x": float(i), "y": float(i + 1)}}
                        for i in range(args.events_per_domain)
                    ]
                    h.post_events_batch_safe(
                        did,
                        sess,
                        evs,
                        event_type="step",
                        required_input_keys=["x"],
                        target_keys=["y"],
                    )
            h.postflight(require_zero_leaked=True)
            summary = h.run_summary()
            print(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False))
            return 0 if summary["all_teardowns_verified_404"] and summary["within_budget"] else 1

    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        return _execute(out_dir)
    with tempfile.TemporaryDirectory(prefix="adapt1_harness_dry_") as td:
        return _execute(Path(td))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Adapt-1 shared harness --dry-run lifecycle meter.")
    parser.add_argument("--dry-run", action="store_true", required=True, help="Run zero-network lifecycle dry-run.")
    parser.add_argument("--domain-prefix", default="dry-")
    parser.add_argument("--hard-call-cap", type=int, default=5000)
    parser.add_argument("--output-dir", default=None, help="Optional output directory (defaults to temporary dir).")
    parser.add_argument("--n-domains", type=int, default=2)
    parser.add_argument("--events-per-domain", type=int, default=10)
    args = parser.parse_args(argv)
    return _run_cli_dry_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
