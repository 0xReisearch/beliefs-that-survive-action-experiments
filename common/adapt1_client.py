"""Minimal stdlib REST client for the Adapt-1 HTTP API (Python 3.10+)."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import errno
import http.client
import json
import math
import os
import random
import re
import socket
import ssl
import threading
import time
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple
import urllib.error
import urllib.parse

from .env import (
    AUTH_SCHEME,
    DEFAULT_API_BASE,
    DEFAULT_USER_AGENT,
    resolve_api_config,
    utc_now_iso,
)

DEFAULT_TIMEOUT_SECONDS = 90.0
READ_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
WRITE_RETRY_STATUSES = frozenset({429, 502, 503, 504})

MAX_BATCH_OPS = 50
MAX_VALUE_OBSERVE_ITEMS = 50
MAX_VALUE_PREDICT_ITEMS = 256
MAX_SUPPORT_CAP = 1024
MAX_BRANCHES_CAP = 1024
DEFAULT_MAX_WINDOW = 4608
DEFAULT_MAX_PENDING_FUTURES = 64
VALID_NUMERIC_SCALING = frozenset({"minmax", "iqr", "mad"})
DNS_RETRY_BACKOFFS: Tuple[float, ...] = (5.0, 15.0, 30.0)

_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}\Z")


def _extract_errno(exc: BaseException) -> Optional[int]:
    """Return POSIX errno from exc or wrapped URLError.reason, ignoring gaierror."""
    for candidate in (exc, getattr(exc, "reason", None)):
        if candidate is None or isinstance(candidate, socket.gaierror):
            continue
        code = getattr(candidate, "errno", None)
        if isinstance(code, int):
            return code
    return None


class Adapt1GuardError(ValueError):
    """Raised when a client-side request validation check fails."""


class Adapt1APIError(RuntimeError):
    """Raised when the Adapt-1 API returns a non-success HTTP status."""

    def __init__(self, status: int, method: str, path: str, body: str) -> None:
        self.status = int(status)
        self.method = method
        self.path = path
        self.body = body
        snippet = body[:400].replace("\n", " ")
        super().__init__(f"HTTP {status} on {method} {path}: {snippet}")


def _reject_non_rfc_constant(token: str) -> None:
    raise ValueError(f"Non-RFC-8259 JSON constant in response: {token}")


def sanitize_json(obj: Any, *, strict_finite: bool = True) -> Any:
    """Recursively convert values into strict RFC-8259 JSON-safe primitives."""
    if obj is None:
        return None
    if isinstance(obj, bool):
        return obj
    if hasattr(obj, "item") and callable(obj.item):
        return sanitize_json(obj.item(), strict_finite=strict_finite)
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            if strict_finite:
                raise Adapt1GuardError(f"Non-finite float in outbound JSON payload: {obj!r}")
            return None
        return obj
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v, strict_finite=strict_finite) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v, strict_finite=strict_finite) for v in obj]
    raise TypeError(f"Unsupported JSON payload type: {type(obj).__name__}")


def encode_json(payload: Dict[str, Any], *, strict_finite: bool = True) -> bytes:
    """Encode payload dictionary as compact RFC-8259 UTF-8 JSON."""
    cleaned = sanitize_json(payload, strict_finite=strict_finite)
    return json.dumps(cleaned, allow_nan=False, separators=(",", ":")).encode("utf-8")


def parse_utc_iso(ts: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp."""
    if not isinstance(ts, str) or not ts.strip():
        raise Adapt1GuardError("Event timestamp must be a non-empty ISO-8601 UTC string.")
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise Adapt1GuardError(f"Invalid ISO-8601 timestamp {ts!r}: {exc}") from exc
    if dt.tzinfo is None:
        raise Adapt1GuardError(f"Timestamp {ts!r} must include a timezone or UTC offset.")
    return dt.astimezone(timezone.utc)


def extract_value_model_sha256(
    state: Mapping[str, Any],
    *,
    source: str = "candidate",
) -> Optional[str]:
    """Read model_sha256 for 'candidate' or 'installed' from a /value/state payload."""
    if source == "candidate":
        for container_k in ("candidate", "training"):
            sub = state.get(container_k)
            if isinstance(sub, Mapping):
                for fk in ("model_sha256", "candidate_model_sha256", "sha256"):
                    v = sub.get(fk)
                    if isinstance(v, str) and v.strip():
                        s = v.strip()
                        return s.lower() if _HEX64_RE.match(s) else s
        v = state.get("candidate_sha256")
        if isinstance(v, str) and v.strip():
            s = v.strip()
            return s.lower() if _HEX64_RE.match(s) else s
        return None
    if source == "installed":
        for container_k in ("model", "installed"):
            sub = state.get(container_k)
            if isinstance(sub, Mapping):
                for fk in ("model_sha256", "sha256"):
                    v = sub.get(fk)
                    if isinstance(v, str) and v.strip():
                        s = v.strip()
                        return s.lower() if _HEX64_RE.match(s) else s
        v = state.get("model_sha256")
        if isinstance(v, str) and v.strip():
            s = v.strip()
            return s.lower() if _HEX64_RE.match(s) else s
        return None
    raise ValueError(f"Unsupported value model source: {source!r}")


def assert_complete_finite_values(values: Dict[str, Any]) -> None:
    """Validate that event values contain no None or non-finite floats."""
    if not isinstance(values, dict) or not values:
        raise Adapt1GuardError("Event values must be a non-empty dict.")
    for key, val in values.items():
        if val is None:
            raise Adapt1GuardError(f"Event value for {key!r} is None.")
        if isinstance(val, bool):
            continue
        if isinstance(val, float) and not math.isfinite(val):
            raise Adapt1GuardError(f"Event value for {key!r} is non-finite: {val}.")


def assert_lowercase_actions(actions: Iterable[str]) -> None:
    """Validate that action and policy names are non-empty lowercase strings."""
    for act in actions:
        if not isinstance(act, str) or not act:
            raise Adapt1GuardError(f"Invalid empty or non-string action token: {act!r}")
        if act != act.lower():
            raise Adapt1GuardError(f"Action token {act!r} must be lowercase.")


def validate_domain_declaration(
    declaration: Dict[str, Any],
    *,
    max_window: int = DEFAULT_MAX_WINDOW,
    allow_plasticity: bool = False,
) -> None:
    """Validate a POST /domains declaration against the API contract."""
    if not isinstance(declaration, dict) or not declaration.get("domain_id"):
        raise Adapt1GuardError("Domain declaration must include a non-empty domain_id.")

    action_names: List[str] = []
    actions_field = declaration.get("actions")
    if isinstance(actions_field, list):
        action_names.extend(
            a["name"] if isinstance(a, dict) and "name" in a else str(a) for a in actions_field
        )
    hypotheses_field = declaration.get("hypotheses")
    if isinstance(hypotheses_field, list):
        for h in hypotheses_field:
            if isinstance(h, dict) and h.get("policy") is not None:
                action_names.append(str(h["policy"]))
    learning = declaration.get("learning") or {}
    if isinstance(learning, dict):
        tr = learning.get("transition")
        pl = tr.get("planning") if isinstance(tr, dict) else None
        if isinstance(pl, dict) and isinstance(pl.get("actions"), list):
            for a in pl["actions"]:
                action_names.append(a["name"] if isinstance(a, dict) and "name" in a else str(a))
    if action_names:
        assert_lowercase_actions(action_names)

    if isinstance(learning, dict):
        posterior = learning.get("posterior") or {}
        plasticity = posterior.get("plasticity") or {}
        if plasticity.get("enabled") is True and not allow_plasticity:
            raise Adapt1GuardError("learning.posterior.plasticity.enabled is disabled unless opted in.")

        transition = learning.get("transition") or {}
        if isinstance(transition, dict) and transition:
            max_samples = transition.get("max_samples")
            if max_samples is not None and int(max_samples) > int(max_window):
                raise Adapt1GuardError(
                    f"max_samples={max_samples} exceeds configured limit {max_window}."
                )
            trans_max_dist = transition.get("max_distance")
            if trans_max_dist is not None and float(trans_max_dist) > 1.0:
                raise Adapt1GuardError(
                    f"learning.transition.max_distance={trans_max_dist} exceeds upper bound 1.0."
                )
            input_paths = transition.get("input_paths") or []
            if transition.get("numeric_model") == "linear" and len(input_paths) > 6:
                raise Adapt1GuardError(
                    f"Linear transition model accepts at most 6 input paths (got {len(input_paths)})."
                )
            futures = transition.get("futures") or {}
            if isinstance(futures, dict) and futures:
                max_support = futures.get("max_support")
                max_branches = futures.get("max_branches")
                max_distance = futures.get("max_distance")
                numeric_scaling = futures.get("numeric_scaling")
                if max_distance is not None and float(max_distance) > 1.0:
                    raise Adapt1GuardError(f"max_distance={max_distance} exceeds upper bound 1.0.")
                if numeric_scaling is not None and (
                    not isinstance(numeric_scaling, str) or numeric_scaling not in VALID_NUMERIC_SCALING
                ):
                    raise Adapt1GuardError(
                        f"numeric_scaling must be one of {sorted(VALID_NUMERIC_SCALING)}, got {numeric_scaling!r}."
                    )
                if max_branches is not None and int(max_branches) > MAX_BRANCHES_CAP:
                    raise Adapt1GuardError(
                        f"max_branches={max_branches} exceeds upper bound {MAX_BRANCHES_CAP}."
                    )
                if max_samples is not None and max_support is not None:
                    req_support = min(int(max_samples), MAX_SUPPORT_CAP)
                    if int(max_support) < req_support:
                        raise Adapt1GuardError(
                            f"max_support={max_support} is below minimum {req_support}."
                        )


def validate_value_train_payload(
    payload: Dict[str, Any],
    *,
    bellman_fvi: bool = False,
    allow_install_true: bool = False,
) -> None:
    """Validate /value/train request fields against the API contract."""
    if not isinstance(payload, dict):
        raise Adapt1GuardError("/value/train payload must be a dict.")
    opts = payload.get("options") if isinstance(payload.get("options"), dict) else {}
    refit_full = opts.get("refit_full_after_selection", payload.get("refit_full_after_selection"))
    install_flag = opts.get("install", payload.get("install"))
    warm_start = opts.get("warm_start", payload.get("warm_start"))
    warm_start_source = opts.get("warm_start_source", payload.get("warm_start_source"))

    if bellman_fvi and refit_full is True:
        raise Adapt1GuardError("Invalid option combination: bellman_fvi and refit_full_after_selection=True.")
    if install_flag is True and not allow_install_true:
        raise Adapt1GuardError("Deferred promotion expected: install is False by default; promote via POST /value/promote.")
    if warm_start is False and warm_start_source is not None:
        raise Adapt1GuardError("Invalid option combination: warm_start=False and warm_start_source.")


def chunked(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    """Yield slices of length `size` from `items`."""
    if size <= 0:
        raise ValueError("Chunk size must be positive.")
    for idx in range(0, len(items), size):
        yield items[idx : idx + size]


class Adapt1Client:
    """Stdlib HTTP/1.1 keep-alive REST client for the Adapt-1 API."""

    def __init__(
        self,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        *,
        env_file: Optional[str] = None,
        user_agent: str = DEFAULT_USER_AGENT,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = 4,
        teardown_log_path: Optional[str] = None,
        min_request_interval_s: Optional[float] = None,
        keep_alive: bool = True,
        protected_domains: Iterable[str] = (),
        dns_retry_backoffs: Sequence[float] = DNS_RETRY_BACKOFFS,
    ) -> None:
        key, raw_base = resolve_api_config(
            api_key=api_key,
            api_base=api_base,
            env_file=env_file,
        )
        if not key:
            raise Adapt1GuardError(
                "API key not configured. Set ADAPT1_API_KEY in the environment, .env, or pass api_key=..."
            )

        cleaned_base = (raw_base or DEFAULT_API_BASE).rstrip("/")
        if cleaned_base.endswith("/api/v1"):
            self.api_base = cleaned_base
            self.origin_base = cleaned_base[: -len("/api/v1")]
        else:
            self.origin_base = cleaned_base
            self.api_base = f"{cleaned_base}/api/v1"
        self._api_key = key
        self.user_agent = user_agent
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.protected_domains: frozenset[str] = frozenset(str(d) for d in protected_domains)
        self.dns_retry_backoffs: Tuple[float, ...] = tuple(float(x) for x in dns_retry_backoffs)
        self.teardown_log_path = teardown_log_path
        _env_min_iv = str(os.environ.get("ADAPT1_MIN_INTERVAL_S") or "").strip()
        self.min_request_interval_s = (
            float(min_request_interval_s)
            if min_request_interval_s is not None
            else (float(_env_min_iv) if _env_min_iv else 0.0)
        )

        self._serial_lock = threading.Lock()
        self._last_req_monotonic = 0.0
        self.keep_alive = bool(keep_alive)
        parsed_origin = urllib.parse.urlparse(self.origin_base)
        self._scheme = (parsed_origin.scheme or "https").lower()
        self._host = parsed_origin.hostname or ""
        self._port = parsed_origin.port
        self._origin_path_prefix = parsed_origin.path.rstrip("/")
        parsed_api = urllib.parse.urlparse(self.api_base)
        self._api_path_prefix = parsed_api.path.rstrip("/")
        self._ssl_context: Optional[ssl.SSLContext] = (
            ssl.create_default_context() if self._scheme == "https" else None
        )
        self._conn: Optional[http.client.HTTPConnection] = None
        self.keep_alive_reuses = 0
        self.keep_alive_reconnects = 0

        self.server_version: Optional[Dict[str, Any]] = None
        self._last_event_ts: Dict[str, datetime] = {}
        self._pending_futures: Dict[str, Dict[str, int]] = {}
        self._batch_op_seq: int = 0
        self.total_requests = 0

    def __repr__(self) -> str:
        sv = (self.server_version or {}).get("schema_version", "unverified")
        return f"Adapt1Client(schema_version={sv!r}, total_requests={self.total_requests})"

    def __enter__(self) -> "Adapt1Client":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the persistent HTTP/1.1 connection."""
        with self._serial_lock:
            self._close_conn_unlocked()

    def _close_conn_unlocked(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _new_connection(self, timeout: float) -> http.client.HTTPConnection:
        if self._scheme == "https":
            return http.client.HTTPSConnection(
                self._host,
                self._port,
                timeout=timeout,
                context=self._ssl_context,
            )
        return http.client.HTTPConnection(self._host, self._port, timeout=timeout)

    def _get_or_open_conn_unlocked(self, timeout: float) -> Tuple[http.client.HTTPConnection, bool]:
        if self.keep_alive and self._conn is not None and getattr(self._conn, "sock", None) is not None:
            self._conn.timeout = timeout
            try:
                self._conn.sock.settimeout(timeout)
            except Exception:
                pass
            return self._conn, True
        self._close_conn_unlocked()
        conn = self._new_connection(timeout)
        if self.keep_alive:
            self._conn = conn
        return conn, False

    @property
    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"{AUTH_SCHEME} {self._api_key}",
            "User-Agent": self.user_agent,
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Connection": "keep-alive" if self.keep_alive else "close",
        }

    def _send_http_unlocked(
        self,
        method_up: str,
        target_path: str,
        body_bytes: Optional[bytes],
        timeout: float,
    ) -> Tuple[int, str]:
        headers = self._headers
        stale_errors = (
            http.client.RemoteDisconnected,
            http.client.CannotSendRequest,
            http.client.ResponseNotReady,
            http.client.BadStatusLine,
            BrokenPipeError,
            ConnectionResetError,
        )
        for send_try in range(2):
            conn, was_reused = self._get_or_open_conn_unlocked(timeout)
            try:
                conn.request(method_up, target_path, body=body_bytes, headers=headers)
                resp = conn.getresponse()
                raw_bytes = resp.read()
                status = int(resp.status)
                conn_hdr = (resp.getheader("Connection") or "").lower()
                will_close = (
                    bool(getattr(resp, "will_close", False))
                    or ("close" in conn_hdr)
                    or not self.keep_alive
                )
                if was_reused:
                    self.keep_alive_reuses += 1
                if will_close:
                    if conn is self._conn:
                        self._close_conn_unlocked()
                    else:
                        try:
                            conn.close()
                        except Exception:
                            pass
                return status, raw_bytes.decode("utf-8", errors="replace")
            except stale_errors:
                if conn is self._conn:
                    self._close_conn_unlocked()
                else:
                    try:
                        conn.close()
                    except Exception:
                        pass
                if was_reused and send_try == 0:
                    self.keep_alive_reconnects += 1
                    continue
                raise
            except Exception:
                if conn is self._conn:
                    self._close_conn_unlocked()
                else:
                    try:
                        conn.close()
                    except Exception:
                        pass
                raise
        raise RuntimeError("Keep-alive request loop terminated unexpectedly.")

    def request(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        *,
        params: Optional[Dict[str, str]] = None,
        idempotent: Optional[bool] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        """Execute a serialized HTTP request with retry backoff."""
        method_up = method.upper()
        is_idempotent = (method_up in {"GET", "HEAD", "DELETE"}) if idempotent is None else bool(idempotent)
        retry_statuses = READ_RETRY_STATUSES if is_idempotent else WRITE_RETRY_STATUSES

        target_path = f"{self._api_path_prefix}{path}"
        if params:
            qstr = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
            if qstr:
                target_path = f"{target_path}?{qstr}"

        body_bytes = encode_json(payload) if payload is not None else None
        req_timeout = self.timeout if timeout is None else float(timeout)

        with self._serial_lock:
            last_exc: Optional[Exception] = None
            attempt = 0
            dns_attempt = 0
            while True:
                if self.min_request_interval_s > 0.0:
                    elapsed = time.monotonic() - self._last_req_monotonic
                    if elapsed < self.min_request_interval_s:
                        time.sleep(self.min_request_interval_s - elapsed)
                self._last_req_monotonic = time.monotonic()
                self.total_requests += 1

                try:
                    status, raw = self._send_http_unlocked(method_up, target_path, body_bytes, req_timeout)
                    if status == 207:
                        raise Adapt1APIError(status, method_up, path, raw)
                    if 200 <= status < 300:
                        if not raw.strip():
                            return {}
                        return json.loads(raw, parse_constant=_reject_non_rfc_constant)
                    if status in retry_statuses and attempt < self.max_retries:
                        delay = min(16.0, (0.5 * (2**attempt)) + random.uniform(0.0, 0.35))
                        time.sleep(delay)
                        last_exc = Adapt1APIError(status, method_up, path, raw)
                        attempt += 1
                        continue
                    raise Adapt1APIError(status, method_up, path, raw)
                except (
                    http.client.HTTPException,
                    urllib.error.URLError,
                    OSError,
                    socket.timeout,
                    TimeoutError,
                ) as exc:
                    if _extract_errno(exc) == errno.EPERM:
                        raise
                    reason = getattr(exc, "reason", exc)
                    is_dns = isinstance(reason, socket.gaierror) or isinstance(exc, socket.gaierror)
                    if is_dns and dns_attempt < len(self.dns_retry_backoffs):
                        self._close_conn_unlocked()
                        delay = self.dns_retry_backoffs[dns_attempt]
                        if delay > 0.0:
                            time.sleep(delay)
                        last_exc = exc
                        dns_attempt += 1
                        continue
                    if is_idempotent and not is_dns and attempt < self.max_retries:
                        delay = min(16.0, (0.5 * (2**attempt)) + random.uniform(0.0, 0.35))
                        time.sleep(delay)
                        last_exc = exc
                        attempt += 1
                        continue
                    raise
            assert last_exc is not None  # pragma: no cover
            raise last_exc

    def get_version(self) -> Dict[str, Any]:
        """Fetch server version metadata via GET /version."""
        ver: Any = None
        version_path = f"{self._origin_path_prefix}/version"
        with self._serial_lock:
            dns_attempt = 0
            while True:
                self.total_requests += 1
                try:
                    status, raw = self._send_http_unlocked("GET", version_path, None, self.timeout)
                    break
                except (urllib.error.URLError, OSError) as exc:
                    if _extract_errno(exc) == errno.EPERM:
                        raise
                    reason = getattr(exc, "reason", exc)
                    is_dns = isinstance(reason, socket.gaierror) or isinstance(exc, socket.gaierror)
                    if is_dns and dns_attempt < len(self.dns_retry_backoffs):
                        self._close_conn_unlocked()
                        delay = self.dns_retry_backoffs[dns_attempt]
                        if delay > 0.0:
                            time.sleep(delay)
                        dns_attempt += 1
                        continue
                    raise
            if 200 <= status < 300:
                ver = json.loads(raw, parse_constant=_reject_non_rfc_constant)
            elif status != 404:
                raise Adapt1APIError(status, "GET", "/version", raw)
        if ver is None:
            ver = self.request("GET", "/version", idempotent=True)
        if not isinstance(ver, dict):
            raise Adapt1GuardError(f"Unexpected /version response: {type(ver).__name__}")
        parsed_ver: Dict[str, Any] = {
            "commit_sha": str(ver.get("commit_sha", "")),
            "schema_version": str(ver.get("schema_version", "")),
            "version": str(ver.get("version", "")),
        }
        if ver.get("source_fingerprint"):
            parsed_ver["source_fingerprint"] = str(ver["source_fingerprint"])
        self.server_version = parsed_ver
        return dict(parsed_ver)

    def list_domains(self, session_id: Optional[str] = None) -> Any:
        params = {"session_id": session_id} if session_id else None
        return self.request("GET", "/domains", params=params, idempotent=True)

    def create_domain(
        self,
        declaration: Dict[str, Any],
        *,
        allow_plasticity: bool = False,
    ) -> Any:
        raw_did = str((declaration or {}).get("domain_id") or "")
        if raw_did in self.protected_domains:
            raise Adapt1GuardError(f"Refusing to modify protected domain {raw_did!r}.")
        validate_domain_declaration(declaration, allow_plasticity=allow_plasticity)
        res = self.request("POST", "/domains", payload=declaration, idempotent=False)
        dom_id = str((res or {}).get("domain_id") or declaration["domain_id"])
        self._pending_futures.setdefault(dom_id, {})
        return res

    def get_domain(self, domain_id: str, session_id: Optional[str] = None) -> Any:
        params = {"session_id": session_id} if session_id else None
        return self.request("GET", f"/domains/{domain_id}", params=params, idempotent=True)

    def _record_teardown(self, entry: Dict[str, Any]) -> None:
        if not self.teardown_log_path:
            return
        parent = os.path.dirname(self.teardown_log_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.teardown_log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(sanitize_json(entry, strict_finite=False), allow_nan=False) + "\n")

    def delete_domain(
        self,
        domain_id: str,
        session_id: Optional[str] = None,
        verify_404: bool = True,
    ) -> Dict[str, Any]:
        """Delete a domain and verify removal via GET returning HTTP 404."""
        if str(domain_id) in self.protected_domains:
            raise Adapt1GuardError(f"Refusing to delete protected domain {domain_id!r}.")
        params = {"session_id": session_id} if session_id else None
        last_del_status = 200
        del_attempts = 0
        for attempt in range(4):
            del_attempts += 1
            try:
                self.request("DELETE", f"/domains/{domain_id}", params=params, idempotent=True)
                last_del_status = 200
                break
            except Adapt1APIError as exc:
                last_del_status = exc.status
                if exc.status == 404:
                    break
                if exc.status in {500, 502, 503, 504}:
                    if attempt < 3:
                        time.sleep(0.5 * (2**attempt))
                        continue
                    if verify_404:
                        break
                raise

        verified_404 = False
        last_get_status: Optional[int] = None
        if verify_404:
            for attempt in range(5):
                try:
                    self.get_domain(domain_id, session_id=session_id)
                    last_get_status = 200
                except Adapt1APIError as exc:
                    last_get_status = exc.status
                    if exc.status == 404:
                        verified_404 = True
                        break
                    raise
                time.sleep(0.25 * (attempt + 1))

        self._last_event_ts.pop(domain_id, None)
        self._pending_futures.pop(domain_id, None)

        entry = {
            "domain_id": domain_id,
            "verified_404": verified_404 if verify_404 else None,
            "delete_attempts": del_attempts,
            "last_delete_status": last_del_status,
            "last_get_status": last_get_status,
            "timestamp_utc": utc_now_iso(),
        }
        self._record_teardown(entry)
        if verify_404 and not verified_404:
            raise RuntimeError(f"Domain {domain_id!r} returned HTTP {last_get_status} after DELETE.")
        return entry

    @contextmanager
    def domain_session(
        self,
        declaration: Dict[str, Any],
        *,
        allow_plasticity: bool = False,
    ) -> Iterator[Dict[str, Any]]:
        """Create a domain and guarantee DELETE -> GET 404 cleanup on exit."""
        created = self.create_domain(declaration, allow_plasticity=allow_plasticity)
        domain_id = str((created or {}).get("domain_id") or declaration["domain_id"])
        session_id = declaration.get("session_id")
        try:
            yield created
        finally:
            self.delete_domain(domain_id, session_id=session_id, verify_404=True)

    def _validate_event_hygiene(
        self,
        domain_id: str,
        event_payload: Dict[str, Any],
        *,
        prev_ts: Optional[datetime] = None,
    ) -> Tuple[datetime, Optional[str]]:
        if "values" in event_payload and isinstance(event_payload["values"], dict):
            assert_complete_finite_values(event_payload["values"])
        ts_raw = event_payload.get("timestamp")
        dt = parse_utc_iso(ts_raw)
        baseline = prev_ts if prev_ts is not None else self._last_event_ts.get(domain_id)
        if baseline is not None and dt <= baseline:
            raise Adapt1GuardError(
                f"Non-monotonic timestamp on {domain_id!r}: {ts_raw!r} <= {baseline.isoformat()}."
            )
        meta = event_payload.get("metadata") or {}
        fid = meta.get("future_id") if isinstance(meta, dict) else None
        return dt, (str(fid) if fid else None)

    def _commit_event_hygiene(self, domain_id: str, dt: datetime, fid: Optional[str]) -> None:
        self._last_event_ts[domain_id] = dt
        if fid and domain_id in self._pending_futures:
            counts = self._pending_futures[domain_id]
            cur = counts.get(fid, 0)
            if cur <= 1:
                counts.pop(fid, None)
            else:
                counts[fid] = cur - 1

    def _validate_query_future_id(self, domain_id: str, payload: Dict[str, Any]) -> Optional[str]:
        fid = payload.get("future_id")
        if not fid:
            meta = payload.get("metadata") or {}
            if isinstance(meta, dict):
                fid = meta.get("future_id")
        if not fid:
            ctx = payload.get("context") or {}
            if isinstance(ctx, dict):
                ctx_meta = ctx.get("metadata") or {}
                if isinstance(ctx_meta, dict):
                    fid = ctx_meta.get("future_id")
        if not fid:
            return None
        fid_s = str(fid)
        total_open = sum(self._pending_futures.get(domain_id, {}).values())
        if total_open >= DEFAULT_MAX_PENDING_FUTURES:
            raise Adapt1GuardError(
                f"Pending future_id count exceeded on {domain_id!r}: {total_open + 1} > {DEFAULT_MAX_PENDING_FUTURES}."
            )
        return fid_s

    def _commit_query_future_id(self, domain_id: str, fid: Optional[str]) -> None:
        if fid:
            counts = self._pending_futures.setdefault(domain_id, {})
            counts[fid] = counts.get(fid, 0) + 1

    def query(self, domain_id: str, payload: Dict[str, Any]) -> Any:
        fid = self._validate_query_future_id(domain_id, payload)
        resp = self.request("POST", f"/domains/{domain_id}/query", payload=payload, idempotent=False)
        self._commit_query_future_id(domain_id, fid)
        return resp

    def post_batch(
        self,
        domain_id: str,
        session_id: str,
        operations: Sequence[Dict[str, Any]],
        chunk_size: int = MAX_BATCH_OPS,
    ) -> List[Any]:
        """Submit event or feedback operations in chunks of at most 50 operations."""
        if chunk_size > MAX_BATCH_OPS:
            raise Adapt1GuardError(f"POST /batch accepts at most {MAX_BATCH_OPS} operations per request.")
        responses: List[Any] = []
        for batch in chunked(operations, chunk_size):
            pending_commits: List[Tuple[datetime, Optional[str]]] = []
            sim_prev_ts = self._last_event_ts.get(domain_id)
            norm_ops: List[Dict[str, Any]] = []
            for op in batch:
                op_c = dict(op)
                op_c.pop("session_id", None)
                op_name = op_c.get("operation")
                if op_name not in ("event", "feedback"):
                    raise Adapt1GuardError(
                        f"Unsupported POST /batch operation {op_name!r}; expected 'event' or 'feedback'."
                    )
                if not op_c.get("ref"):
                    self._batch_op_seq += 1
                    op_c["ref"] = f"{op_name}_{self._batch_op_seq:06d}"
                if op_name == "event":
                    if not op_c.get("event_type"):
                        op_c["event_type"] = "observation"
                    dt, fid = self._validate_event_hygiene(domain_id, op_c, prev_ts=sim_prev_ts)
                    sim_prev_ts = dt
                    pending_commits.append((dt, fid))
                elif op_name == "feedback":
                    for key in ("policy", "action"):
                        val = op_c.get(key)
                        if val is not None:
                            assert_lowercase_actions([str(val)])
                norm_ops.append(op_c)
            resp = self.request(
                "POST",
                f"/domains/{domain_id}/batch",
                payload={"session_id": session_id, "operations": norm_ops},
                idempotent=False,
                timeout=max(self.timeout, 120.0),
            )
            if isinstance(resp, dict) and str(resp.get("status", "")).lower() == "partial_failure":
                raise Adapt1APIError(207, "POST", f"/domains/{domain_id}/batch", str(resp)[:400])
            for dt, fid in pending_commits:
                self._commit_event_hygiene(domain_id, dt, fid)
            responses.append(resp)
        return responses

    def value_call(self, domain_id: str, endpoint: str, payload: Dict[str, Any]) -> Any:
        allowed = {"configure", "observe", "train", "predict", "promote", "freeze", "reset", "state"}
        if endpoint not in allowed:
            raise Adapt1GuardError(f"Unknown /value endpoint {endpoint!r}; expected {sorted(allowed)}.")
        is_idempotent = endpoint in {"state", "predict"}
        return self.request(
            "POST",
            f"/domains/{domain_id}/value/{endpoint}",
            payload=payload,
            idempotent=is_idempotent,
        )


def _run_self_test() -> int:
    sample = {
        "flag_true": True,
        "count": 42,
        "nan_val": float("nan"),
        "inf_val": float("inf"),
    }
    try:
        encode_json(sample)
        raise AssertionError("Expected Adapt1GuardError for non-finite payload under strict_finite=True")
    except Adapt1GuardError:
        pass
    parsed = json.loads(
        encode_json(sample, strict_finite=False).decode("utf-8"),
        parse_constant=_reject_non_rfc_constant,
    )
    assert parsed["flag_true"] is True and parsed["nan_val"] is None

    def _expect_guard(fn: Any, *args: Any, **kwargs: Any) -> None:
        try:
            fn(*args, **kwargs)
        except Adapt1GuardError:
            return
        raise AssertionError(f"Expected Adapt1GuardError from {fn.__name__}")

    _expect_guard(validate_domain_declaration, {"domain_id": "d1", "hypotheses": [{"policy": "Buy_Now"}]})
    _expect_guard(
        validate_domain_declaration,
        {"domain_id": "d2", "learning": {"transition": {"max_samples": 5000}}},
    )
    _expect_guard(
        validate_value_train_payload,
        {"options": {"refit_full_after_selection": True, "install": False}},
        bellman_fvi=True,
    )

    class _StubSock:
        def settimeout(self, t: float) -> None:
            self.t = t

    class _StubResp:
        def __init__(self, status: int, body: bytes, will_close: bool = False) -> None:
            self.status = status
            self._body = body
            self.will_close = will_close

        def read(self) -> bytes:
            return self._body

        def getheader(self, name: str, default: Optional[str] = None) -> Optional[str]:
            return "close" if (self.will_close and name.lower() == "connection") else default

    conns_opened: List[Any] = []

    class _StubConn:
        def __init__(self, fail_on_call: Optional[int] = None, will_close: bool = False) -> None:
            self.sock: Optional[_StubSock] = _StubSock()
            self.timeout = 30.0
            self.calls = 0
            self._fail_on_call = fail_on_call
            self._will_close = will_close

        def request(self, method: str, path: str, body: Any = None, headers: Any = None) -> None:
            self.calls += 1
            if self._fail_on_call == self.calls:
                raise http.client.RemoteDisconnected("peer closed idle keep-alive socket")

        def getresponse(self) -> _StubResp:
            return _StubResp(200, b'{"ok":true}', will_close=self._will_close)

        def close(self) -> None:
            self.sock = None

    c_ka = Adapt1Client(api_base="https://example.invalid/api/v1", api_key="test-placeholder")
    script = [_StubConn(fail_on_call=3), _StubConn(will_close=True)]

    def _fake_new_conn(timeout: float) -> Any:
        conn = script.pop(0)
        conns_opened.append(conn)
        return conn

    c_ka._new_connection = _fake_new_conn  # type: ignore[method-assign]
    assert c_ka.request("GET", "/domains/d1") == {"ok": True}
    assert c_ka.request("POST", "/domains/d1/events", {"values": {"x": 1.0}}) == {"ok": True}
    assert len(conns_opened) == 1 and c_ka.keep_alive_reuses == 1
    assert c_ka.request("POST", "/domains/d1/events", {"values": {"x": 2.0}}) == {"ok": True}
    assert len(conns_opened) == 2 and c_ka.keep_alive_reconnects == 1
    assert c_ka._conn is None
    c_ka.close()

    print("OK: common.adapt1_client self-test passed.")
    return 0


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Adapt-1 REST client CLI")
    parser.add_argument("--self-test", action="store_true", help="Run offline client self-test.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.self_test:
        return _run_self_test()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
