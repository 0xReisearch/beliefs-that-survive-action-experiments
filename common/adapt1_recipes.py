"""Minimal stdlib Adapt-1 domain and /value/* lifecycle helpers."""

from __future__ import annotations

from contextlib import contextmanager
from http import HTTPStatus
import json
import math
import random
import time
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

from . import adapt1_client as _ac

MAX_VALUE_OBSERVE = _ac.MAX_VALUE_OBSERVE_ITEMS
MAX_VALUE_PREDICT = _ac.MAX_VALUE_PREDICT_ITEMS

VALID_VALUE_TERMINAL_STATUSES: frozenset[str] = frozenset(
    {"trained", "candidate", "installed", "idle", "completed", "ready", "failed", "rejected", "retained"}
)

VALUE_TRAIN_REQUEST_KEYS: frozenset[str] = frozenset(
    {
        "application_cases",
        "expected_initial_model_sha256",
        "install",
        "observation_ids",
        "options",
        "request_id",
        "session_id",
        "warm_start_source",
    }
)

VALUE_TRAIN_OPTIONS_KEYS: frozenset[str] = frozenset(
    {
        "comparison_loss",
        "comparison_weight",
        "dense_hidden_dimensions",
        "dense_inputs",
        "dimensions",
        "epochs",
        "function_retention_weight",
        "interaction_selection",
        "learning_rate",
        "loss_function",
        "min_epochs",
        "model_type",
        "object_hidden_dimensions",
        "pair_geometry",
        "peak_pooling",
        "preserve_binary_inputs",
        "primary_validation_episode_ids",
        "quadratic_pairs",
        "reanchor_output_bias",
        "refit_full_after_selection",
        "selection_objective",
        "supervision_scope",
        "trainable_layers",
        "validation_episode_ids",
        "validation_mode",
        "warm_start",
    }
)


class RecipeValidationError(_ac.Adapt1GuardError):
    """Raised when a request payload fails client-side schema validation."""


def _assert_finite_number(val: Any, label: str = "value") -> float:
    if isinstance(val, bool) or val is None:
        raise RecipeValidationError(f"{label} must be a finite real number, got {val!r}.")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise RecipeValidationError(f"{label} must be numeric, got {val!r}.") from exc
    if not math.isfinite(out):
        raise RecipeValidationError(f"{label} must be finite, got {val!r}.")
    return out


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _coerce_dense_hidden_dimensions(value: Any) -> int:
    """Validate options.dense_hidden_dimensions as a positive scalar int."""
    if _is_strict_int(value):
        iv = int(value)
        if iv < 1:
            raise RecipeValidationError(f"dense_hidden_dimensions must be >= 1, got {value!r}.")
        return iv
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        items = list(value)
        if len(items) == 1 and _is_strict_int(items[0]) and int(items[0]) >= 1:
            return int(items[0])
    raise RecipeValidationError(
        f"options.dense_hidden_dimensions must be a positive scalar int, got {value!r}."
    )


def assert_no_http_207(status: int, body: Any = None, *, method: str = "POST", path: str = "") -> None:
    """Raise Adapt1APIError on HTTP 207 or partial_failure status."""
    if int(status) == 207:
        snippet = (
            json.dumps(_ac.sanitize_json(body, strict_finite=False), allow_nan=False)[:300]
            if not isinstance(body, str)
            else body[:300]
        )
        raise _ac.Adapt1APIError(207, method.upper(), path, snippet)
    if isinstance(body, Mapping) and str(body.get("status", "")).strip().lower() == "partial_failure":
        snippet = json.dumps(_ac.sanitize_json(body, strict_finite=False), allow_nan=False)[:300]
        raise _ac.Adapt1APIError(207, method.upper(), path, snippet)


@contextmanager
def managed_temp_domain(
    client: Any,
    declaration: Mapping[str, Any],
    *,
    protected_domains: Optional[Iterable[str]] = None,
    allow_plasticity: bool = False,
) -> Iterator[Tuple[str, str, Any]]:
    """Create a temporary domain and guarantee DELETE -> GET 404 teardown."""
    did = str(declaration.get("domain_id") or "").strip()
    if not did:
        raise RecipeValidationError("declaration must include a non-empty domain_id.")
    protected = set(str(d) for d in (protected_domains or ()))
    if did in protected:
        raise RecipeValidationError(f"Refusing to modify protected domain {did!r}.")
    decl = dict(declaration)
    sess = str(decl.get("session_id") or f"sess-{did}")
    decl["session_id"] = sess
    created = client.create_domain(decl, allow_plasticity=allow_plasticity)
    active_id = str((created or {}).get("domain_id") or did)
    try:
        yield active_id, sess, created
    finally:
        client.delete_domain(active_id, session_id=sess, verify_404=True)


def validate_value_train_combo_rules(
    payload: Mapping[str, Any],
    *,
    bellman_fvi: bool = False,
    allow_install_true: bool = False,
    strict_openapi_keys: bool = True,
) -> None:
    """Validate /value/train request structure and option combinations."""
    if not isinstance(payload, Mapping):
        raise RecipeValidationError("/value/train payload must be a mapping.")

    opts = payload.get("options") if isinstance(payload.get("options"), Mapping) else {}
    if strict_openapi_keys:
        unknown_top = sorted(set(payload.keys()) - VALUE_TRAIN_REQUEST_KEYS)
        if unknown_top:
            raise RecipeValidationError(f"Unknown ValueTrainRequest key(s): {unknown_top}.")
        if "loss" in opts and "loss_function" not in opts:
            raise RecipeValidationError("ValueTrainOptions expects 'loss_function', not 'loss'.")
        unknown_opts = sorted(set(opts.keys()) - VALUE_TRAIN_OPTIONS_KEYS)
        if unknown_opts:
            raise RecipeValidationError(f"Unknown ValueTrainOptions key(s): {unknown_opts}.")

    refit_full = opts.get("refit_full_after_selection", payload.get("refit_full_after_selection"))
    install_flag = payload.get("install", opts.get("install"))
    app_cases = payload.get("application_cases")
    sel_obj = opts.get("selection_objective")
    loss_fn = opts.get("loss_function", opts.get("loss"))
    val_eps = opts.get("validation_episode_ids")
    prim_val_eps = opts.get("primary_validation_episode_ids")
    warm_start = opts.get("warm_start")
    reanchor = opts.get("reanchor_output_bias")
    frw = opts.get("function_retention_weight")
    trainable_layers = opts.get("trainable_layers")
    min_epochs = opts.get("min_epochs")
    model_type = opts.get("model_type")

    if refit_full is True and install_flag is not False:
        if install_flag is True or not app_cases:
            raise RecipeValidationError(
                "Invalid option combination: refit_full_after_selection=True with install=True."
            )

    _ac.validate_value_train_payload(
        dict(payload),
        bellman_fvi=bellman_fvi,
        allow_install_true=allow_install_true,
    )

    if sel_obj == "adaptation_prediction":
        if loss_fn != "squared":
            raise RecipeValidationError(
                f"Invalid option combination: selection_objective='adaptation_prediction' with loss_function={loss_fn!r}."
            )
        if refit_full is True:
            raise RecipeValidationError(
                "Invalid option combination: selection_objective='adaptation_prediction' with refit_full_after_selection=True."
            )
        if not isinstance(val_eps, Sequence) or isinstance(val_eps, (str, bytes)) or len(val_eps) == 0:
            raise RecipeValidationError(
                "selection_objective='adaptation_prediction' expects non-empty validation_episode_ids."
            )
        if (
            not isinstance(prim_val_eps, Sequence)
            or isinstance(prim_val_eps, (str, bytes))
            or len(prim_val_eps) == 0
        ):
            raise RecipeValidationError(
                "selection_objective='adaptation_prediction' expects non-empty primary_validation_episode_ids."
            )

    if reanchor is True:
        if warm_start is not True:
            raise RecipeValidationError(
                "Invalid option combination: reanchor_output_bias=True without warm_start=True."
            )
        if loss_fn != "log_loss":
            raise RecipeValidationError(
                f"Invalid option combination: reanchor_output_bias=True with loss_function={loss_fn!r}."
            )
        if frw is not None and _assert_finite_number(frw, "function_retention_weight") > 0.0:
            raise RecipeValidationError(
                f"Invalid option combination: reanchor_output_bias=True with function_retention_weight={frw!r} > 0."
            )

    if trainable_layers == "new_inputs":
        if refit_full is True:
            raise RecipeValidationError(
                "Invalid option combination: trainable_layers='new_inputs' with refit_full_after_selection=True."
            )
        if min_epochs is not None:
            raise RecipeValidationError(
                f"Invalid option combination: trainable_layers='new_inputs' with min_epochs={min_epochs!r}."
            )
        if reanchor is True:
            raise RecipeValidationError(
                "Invalid option combination: trainable_layers='new_inputs' with reanchor_output_bias=True."
            )

    if warm_start is False:
        if "warm_start_source" in payload or "expected_initial_model_sha256" in payload:
            raise RecipeValidationError(
                "Invalid option combination: warm_start=False with warm_start_source or expected_initial_model_sha256."
            )
        if frw is not None and _assert_finite_number(frw, "function_retention_weight") > 0.0:
            raise RecipeValidationError(
                "Invalid option combination: function_retention_weight > 0 with warm_start=False."
            )
    if payload.get("warm_start_source") == "candidate" and not payload.get("expected_initial_model_sha256"):
        raise RecipeValidationError(
            "warm_start_source='candidate' expects expected_initial_model_sha256."
        )
    if model_type in {"mlp_v2", "linear"} and opts.get("dense_inputs") is False:
        raise RecipeValidationError(
            f"Invalid option combination: model_type={model_type!r} with dense_inputs=False."
        )
    if model_type == "linear" and opts.get("interaction_selection") is not None:
        raise RecipeValidationError(
            "Invalid option combination: model_type='linear' with interaction_selection."
        )
    if (opts.get("pair_geometry") is True or opts.get("quadratic_pairs") is True) and (
        model_type != "object_value"
    ):
        raise RecipeValidationError(
            "pair_geometry and quadratic_pairs apply only to model_type='object_value'."
        )
    if opts.get("dense_hidden_dimensions") is not None:
        dhd = opts["dense_hidden_dimensions"]
        if not _is_strict_int(dhd) or int(dhd) < 1:
            raise RecipeValidationError(
                f"options.dense_hidden_dimensions must be a positive scalar int, got {dhd!r}."
            )


def validate_value_predict_payload(payload: Mapping[str, Any]) -> None:
    """Validate /value/predict inputs list length (1..256)."""
    if not isinstance(payload, Mapping):
        raise RecipeValidationError("/value/predict payload must be a mapping.")
    inputs = payload.get("inputs")
    if not isinstance(inputs, Sequence) or isinstance(inputs, (str, bytes)):
        raise RecipeValidationError("/value/predict expects an 'inputs' list.")
    if len(inputs) == 0:
        raise RecipeValidationError("/value/predict 'inputs' cannot be empty.")
    if len(inputs) > MAX_VALUE_PREDICT:
        raise RecipeValidationError(
            f"/value/predict accepts at most {MAX_VALUE_PREDICT} items per request (got {len(inputs)})."
        )


class ValueCanaryTrainer:
    """Wrapper over Adapt1Client for /value/* configure, observe, train, predict, promote, and freeze."""

    def __init__(
        self,
        client: Any,
        *,
        max_lock_retries: int = 8,
        base_backoff_s: float = 0.75,
        max_backoff_s: float = 20.0,
        jitter_range_s: Tuple[float, float] = (0.1, 0.6),
        seed: int = 20261206,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client = client
        self.max_lock_retries = int(max_lock_retries)
        self.base_backoff_s = float(base_backoff_s)
        self.max_backoff_s = float(max_backoff_s)
        self.jitter_range_s = (float(jitter_range_s[0]), float(jitter_range_s[1]))
        self._rng = random.Random(seed)
        self._sleep = sleep_fn
        self.lock_retries_used: int = 0
        self.backoff_history_s: List[float] = []

    def build_configure_payload(
        self,
        *,
        relation: str,
        policy: str,
        representation: str = "projected",
        max_samples: int = 20000,
        promotion: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build a POST /value/configure request payload."""
        _ac.assert_lowercase_actions([policy])
        cfg: Dict[str, Any] = {
            "relation": str(relation),
            "policy": str(policy),
            "representation": str(representation),
            "max_samples": int(max_samples),
        }
        if promotion is not None:
            cfg["promotion"] = dict(promotion)
        payload: Dict[str, Any] = {"config": cfg}
        if session_id is not None:
            payload["session_id"] = str(session_id)
        return payload

    def build_train_payload(
        self,
        *,
        request_id: str,
        session_id: Optional[str] = None,
        install: bool = False,
        model_type: str = "mlp_v2",
        loss_function: str = "log_loss",
        validation_mode: str = "episode_hash",
        selection_objective: str = "prediction",
        refit_full_after_selection: bool = True,
        warm_start: bool = False,
        warm_start_source: Optional[str] = None,
        expected_initial_model_sha256: Optional[str] = None,
        epochs: Optional[int] = None,
        min_epochs: Optional[int] = None,
        dense_hidden_dimensions: Optional[Union[int, Sequence[int]]] = None,
        learning_rate: Optional[float] = None,
        reanchor_output_bias: Optional[bool] = None,
        function_retention_weight: Optional[float] = None,
        trainable_layers: Optional[str] = None,
        validation_episode_ids: Optional[Sequence[str]] = None,
        primary_validation_episode_ids: Optional[Sequence[str]] = None,
        comparison_weight: Optional[float] = None,
        comparison_loss: Optional[str] = None,
        extra_options: Optional[Mapping[str, Any]] = None,
        application_cases: Optional[Sequence[Dict[str, Any]]] = None,
        observation_ids: Optional[Sequence[str]] = None,
        bellman_fvi: bool = False,
        allow_install_true: bool = False,
    ) -> Dict[str, Any]:
        """Build and validate a POST /value/train request payload."""
        if not str(request_id or "").strip():
            raise RecipeValidationError("request_id must be a non-empty string.")
        opts: Dict[str, Any] = {
            "model_type": model_type,
            "loss_function": loss_function,
            "validation_mode": validation_mode,
            "selection_objective": selection_objective,
            "refit_full_after_selection": bool(refit_full_after_selection),
            "warm_start": bool(warm_start),
        }
        if epochs is not None:
            opts["epochs"] = int(epochs)
        if min_epochs is not None:
            opts["min_epochs"] = int(min_epochs)
        if dense_hidden_dimensions is not None:
            opts["dense_hidden_dimensions"] = _coerce_dense_hidden_dimensions(dense_hidden_dimensions)
        if learning_rate is not None:
            opts["learning_rate"] = _assert_finite_number(learning_rate, "learning_rate")
        if reanchor_output_bias is not None:
            opts["reanchor_output_bias"] = bool(reanchor_output_bias)
        if function_retention_weight is not None:
            opts["function_retention_weight"] = _assert_finite_number(
                function_retention_weight, "function_retention_weight"
            )
        if trainable_layers is not None:
            opts["trainable_layers"] = str(trainable_layers)
        if validation_episode_ids is not None:
            opts["validation_episode_ids"] = list(validation_episode_ids)
        if primary_validation_episode_ids is not None:
            opts["primary_validation_episode_ids"] = list(primary_validation_episode_ids)
        if comparison_weight is not None:
            opts["comparison_weight"] = _assert_finite_number(comparison_weight, "comparison_weight")
        if comparison_loss is not None:
            opts["comparison_loss"] = str(comparison_loss)
        if extra_options:
            opts.update(dict(extra_options))

        payload: Dict[str, Any] = {
            "request_id": str(request_id),
            "install": bool(install),
            "options": opts,
        }
        if session_id is not None:
            payload["session_id"] = str(session_id)
        if warm_start_source is not None:
            payload["warm_start_source"] = str(warm_start_source)
        if expected_initial_model_sha256 is not None:
            payload["expected_initial_model_sha256"] = str(expected_initial_model_sha256)
        if application_cases is not None:
            payload["application_cases"] = list(application_cases)
        if observation_ids is not None:
            payload["observation_ids"] = list(observation_ids)

        validate_value_train_combo_rules(
            payload,
            bellman_fvi=bellman_fvi,
            allow_install_true=allow_install_true,
        )
        return payload

    def observe_chunked(
        self,
        domain_id: str,
        observations: Sequence[Dict[str, Any]],
        *,
        session_id: Optional[str] = None,
        chunk_size: int = MAX_VALUE_OBSERVE,
    ) -> List[Any]:
        """Submit /value/observe batches in chunks of at most 50 observations."""
        if not (1 <= int(chunk_size) <= MAX_VALUE_OBSERVE):
            raise RecipeValidationError(
                f"/value/observe chunk_size must be in 1..{MAX_VALUE_OBSERVE}, got {chunk_size!r}."
            )
        out: List[Any] = []
        for batch in _ac.chunked(observations, int(chunk_size)):
            body: Dict[str, Any] = {"observations": list(batch)}
            if session_id is not None:
                body["session_id"] = str(session_id)
            resp = self.client.value_call(domain_id, "observe", body)
            out.append(resp)
        return out

    def submit_train(
        self,
        domain_id: str,
        payload: Mapping[str, Any],
        *,
        bellman_fvi: bool = False,
        allow_install_true: bool = False,
        strict_openapi_keys: bool = True,
        retry_on_conflict: bool = True,
    ) -> Any:
        """Validate payload and submit POST /value/train with Conflict retry backoff."""
        validate_value_train_combo_rules(
            payload,
            bellman_fvi=bellman_fvi,
            allow_install_true=allow_install_true,
            strict_openapi_keys=strict_openapi_keys,
        )
        body_dict = dict(payload)
        max_attempts = (self.max_lock_retries + 1) if retry_on_conflict else 1
        for attempt in range(max_attempts):
            try:
                return self.client.value_call(domain_id, "train", body_dict)
            except _ac.Adapt1APIError as exc:
                if exc.status == 207:
                    raise
                if (
                    retry_on_conflict
                    and exc.status == int(HTTPStatus.CONFLICT)
                    and attempt + 1 < max_attempts
                ):
                    self.lock_retries_used += 1
                    jitter = self._rng.uniform(self.jitter_range_s[0], self.jitter_range_s[1])
                    delay = min(
                        self.max_backoff_s,
                        self.base_backoff_s * (1.7**attempt) + jitter,
                    )
                    self.backoff_history_s.append(float(delay))
                    self._sleep(delay)
                    continue
                raise
        raise _ac.Adapt1APIError(
            int(HTTPStatus.CONFLICT),
            "POST",
            f"/domains/{domain_id}/value/train",
            "Exhausted conflict retries",
        )

    def poll_train(
        self,
        domain_id: str,
        *,
        session_id: Optional[str] = None,
        request_id: Optional[str] = None,
        timeout_s: float = 180.0,
        poll_interval_s: float = 0.85,
    ) -> Dict[str, Any]:
        """Poll POST /value/state until training reaches a terminal status."""
        deadline = time.monotonic() + float(timeout_s)
        last_status = ""
        req_body: Dict[str, Any] = {"session_id": str(session_id)} if session_id is not None else {}
        while True:
            state = self.client.value_call(domain_id, "state", req_body)
            tr = state.get("training") if isinstance(state, Mapping) else None
            tr_req = tr.get("request_id") if isinstance(tr, Mapping) else None
            raw_st = (
                (tr.get("status") if isinstance(tr, Mapping) else None)
                or (state.get("training_status") if isinstance(state, Mapping) else None)
                or ""
            )
            st = str(raw_st).lower()
            last_status = st
            req_ok = (request_id is None) or (tr_req is None) or (str(tr_req) == str(request_id))
            if req_ok and st in VALID_VALUE_TERMINAL_STATUSES:
                return dict(state)
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out polling /value/state on {domain_id!r} (last_status={last_status!r})."
                )
            self._sleep(float(poll_interval_s))

    @staticmethod
    def extract_model_sha256(state: Mapping[str, Any], *, source: str = "candidate") -> Optional[str]:
        """Extract model_sha256 for 'candidate' or 'installed' from /value/state."""
        return _ac.extract_value_model_sha256(state, source=source)

    @staticmethod
    def _extract_pred_floats(resp: Mapping[str, Any]) -> List[float]:
        raw = resp.get("predictions")
        if raw is None:
            raw = resp.get("values")
        if not isinstance(raw, list):
            raise RecipeValidationError("Missing 'predictions' list in /value/predict response.")
        vals: List[float] = []
        for i, item in enumerate(raw):
            if isinstance(item, (int, float)) and not isinstance(item, bool):
                vals.append(_assert_finite_number(item, f"pred[{i}]"))
            elif isinstance(item, Mapping):
                v = item.get("value")
                if v is None:
                    v = item.get("prediction")
                if v is None:
                    v = item.get("score")
                vals.append(_assert_finite_number(v, f"pred[{i}]"))
            else:
                raise RecipeValidationError(f"Unsupported prediction entry type at index {i}.")
        return vals

    def predict_chunked(
        self,
        domain_id: str,
        inputs: Sequence[Dict[str, Any]],
        *,
        session_id: Optional[str] = None,
        model_source: str = "installed",
        expected_model_sha256: Optional[str] = None,
        chunk_size: int = MAX_VALUE_PREDICT,
    ) -> List[float]:
        """Query POST /value/predict in chunks of at most 256 items."""
        if not (1 <= int(chunk_size) <= MAX_VALUE_PREDICT):
            raise RecipeValidationError(
                f"/value/predict chunk_size must be in 1..{MAX_VALUE_PREDICT}, got {chunk_size!r}."
            )
        if not inputs:
            return []
        all_preds: List[float] = []
        for batch in _ac.chunked(inputs, int(chunk_size)):
            req: Dict[str, Any] = {
                "model_source": str(model_source),
                "inputs": list(batch),
            }
            if session_id is not None:
                req["session_id"] = str(session_id)
            if expected_model_sha256 is not None:
                req["expected_model_sha256"] = str(expected_model_sha256)
            validate_value_predict_payload(req)
            resp = self.client.value_call(domain_id, "predict", req)
            if not isinstance(resp, Mapping):
                raise RecipeValidationError("Unexpected non-mapping /value/predict response.")
            echoed = resp.get("model_sha256")
            if echoed is None and isinstance(resp.get("evaluator"), Mapping):
                echoed = resp["evaluator"].get("model_sha256")
            if expected_model_sha256 is not None and echoed is not None:
                if str(echoed) != str(expected_model_sha256):
                    raise RecipeValidationError(
                        f"Served model_sha256 mismatch: expected {expected_model_sha256}, got {echoed}."
                    )
            chunk_vals = self._extract_pred_floats(resp)
            if len(chunk_vals) != len(batch):
                raise RecipeValidationError(
                    f"/value/predict length mismatch: got {len(chunk_vals)} vs sent {len(batch)}."
                )
            all_preds.extend(chunk_vals)
        return all_preds

    def promote(
        self,
        domain_id: str,
        *,
        expected_model_sha256: str,
        expected_current_model_sha256: Optional[str] = None,
        canary: Optional[Mapping[str, Any]] = None,
        session_id: Optional[str] = None,
    ) -> Any:
        """Promote a candidate model via POST /value/promote."""
        sha = str(expected_model_sha256 or "").strip()
        if not sha:
            raise RecipeValidationError("POST /value/promote expects non-empty expected_model_sha256.")
        payload: Dict[str, Any] = {"expected_model_sha256": sha}
        if session_id is not None:
            payload["session_id"] = str(session_id)
        if expected_current_model_sha256 is not None:
            cur = str(expected_current_model_sha256).strip()
            if not cur:
                raise RecipeValidationError("expected_current_model_sha256 cannot be blank.")
            payload["expected_current_model_sha256"] = cur
        if canary is not None:
            payload["canary"] = dict(canary)
        return self.client.value_call(domain_id, "promote", payload)

    def emergency_freeze(
        self,
        domain_id: str,
        *,
        expected_model_sha256: str,
        session_id: Optional[str] = None,
    ) -> Any:
        """Freeze the installed value model via POST /value/freeze."""
        sha = str(expected_model_sha256 or "").strip()
        if not sha:
            raise RecipeValidationError("POST /value/freeze expects non-empty expected_model_sha256.")
        payload: Dict[str, Any] = {"expected_model_sha256": sha}
        if session_id is not None:
            payload["session_id"] = str(session_id)
        return self.client.value_call(domain_id, "freeze", payload)
