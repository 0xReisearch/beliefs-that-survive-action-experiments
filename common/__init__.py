"""Shared Adapt-1 REST client, lifecycle helpers, harness, environment, and statistics utilities.

Submodules are loaded lazily via PEP 562 __getattr__ so invoking
`python3 -m common.adapt1_client` or `python3 -m common.adapt1_harness`
produces no eager-import RuntimeWarning.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

_EXPORTS: Dict[str, Tuple[str, str]] = {
    # common.env
    "AUTH_SCHEME": (".env", "AUTH_SCHEME"),
    "DEFAULT_API_BASE": (".env", "DEFAULT_API_BASE"),
    "DEFAULT_USER_AGENT": (".env", "DEFAULT_USER_AGENT"),
    "EXPECTED_SCHEMA_VERSION": (".env", "EXPECTED_SCHEMA_VERSION"),
    "REPO_ROOT": (".env", "REPO_ROOT"),
    "build_runtime_stamp": (".env", "build_runtime_stamp"),
    "get_cache_dir": (".env", "get_cache_dir"),
    "load_env_file": (".env", "load_env_file"),
    "resolve_api_config": (".env", "resolve_api_config"),
    "utc_now_iso": (".env", "utc_now_iso"),
    # common.adapt1_client
    "Adapt1APIError": (".adapt1_client", "Adapt1APIError"),
    "Adapt1Client": (".adapt1_client", "Adapt1Client"),
    "Adapt1GuardError": (".adapt1_client", "Adapt1GuardError"),
    "assert_complete_finite_values": (".adapt1_client", "assert_complete_finite_values"),
    "assert_lowercase_actions": (".adapt1_client", "assert_lowercase_actions"),
    "chunked": (".adapt1_client", "chunked"),
    "encode_json": (".adapt1_client", "encode_json"),
    "extract_value_model_sha256": (".adapt1_client", "extract_value_model_sha256"),
    "sanitize_json": (".adapt1_client", "sanitize_json"),
    "validate_domain_declaration": (".adapt1_client", "validate_domain_declaration"),
    "validate_value_train_payload": (".adapt1_client", "validate_value_train_payload"),
    # common.adapt1_recipes
    "RecipeValidationError": (".adapt1_recipes", "RecipeValidationError"),
    "ValueCanaryTrainer": (".adapt1_recipes", "ValueCanaryTrainer"),
    "assert_no_http_207": (".adapt1_recipes", "assert_no_http_207"),
    "managed_temp_domain": (".adapt1_recipes", "managed_temp_domain"),
    "validate_value_predict_payload": (".adapt1_recipes", "validate_value_predict_payload"),
    "validate_value_train_combo_rules": (".adapt1_recipes", "validate_value_train_combo_rules"),
    # common.adapt1_harness
    "APIStatusError": (".adapt1_harness", "APIStatusError"),
    "Adapt1HarnessError": (".adapt1_harness", "Adapt1HarnessError"),
    "Adapt1LiveHarness": (".adapt1_harness", "Adapt1LiveHarness"),
    "AtomicResumeCache": (".adapt1_harness", "AtomicResumeCache"),
    "BudgetExceededError": (".adapt1_harness", "BudgetExceededError"),
    "EventContractError": (".adapt1_harness", "EventContractError"),
    "MonotonicUTCClock": (".adapt1_harness", "MonotonicUTCClock"),
    "PartialFailure207Error": (".adapt1_harness", "PartialFailure207Error"),
    "ProtectedDomainError": (".adapt1_harness", "ProtectedDomainError"),
    "SerialDomainViolationError": (".adapt1_harness", "SerialDomainViolationError"),
    "TeardownVerificationError": (".adapt1_harness", "TeardownVerificationError"),
    "ValueContractError": (".adapt1_harness", "ValueContractError"),
    "loads_strict_json": (".adapt1_harness", "loads_strict_json"),
    "omit_missing_query_values": (".adapt1_harness", "omit_missing_query_values"),
    "prefix_sha256": (".adapt1_harness", "prefix_sha256"),
    "round6": (".adapt1_harness", "round6"),
    "strip_sha256_prefix": (".adapt1_harness", "strip_sha256_prefix"),
    "validate_value_train_options": (".adapt1_harness", "validate_value_train_options"),
    "write_strict_json_atomic": (".adapt1_harness", "write_strict_json_atomic"),
    # common.stats
    "assert_finite": (".stats", "assert_finite"),
    "holm_bonferroni": (".stats", "holm_bonferroni"),
    "mean_sd": (".stats", "mean_sd"),
    "model_confidence_set": (".stats", "model_confidence_set"),
    "paired_bootstrap_ci": (".stats", "paired_bootstrap_ci"),
    "round_finite": (".stats", "round_finite"),
    "tail_cvar": (".stats", "tail_cvar"),
    "wilcoxon_signed_rank_pvalue": (".stats", "wilcoxon_signed_rank_pvalue"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    mod = importlib.import_module(mod_name, __name__)
    return getattr(mod, attr_name)


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
