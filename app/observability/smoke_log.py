from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel

from app.core.errors import (
    LlmValidationError,
    PlatformBridgeError,
    ProviderUnavailableError,
)

logger = logging.getLogger(__name__)

DEFAULT_SMOKE_LOG_DIR = Path(__file__).resolve().parents[2] / "logs" / "smoke-runs"

SENSITIVE_KEY_PARTS = {
    "api_key",
    "apikey",
    "authorization",
    "auth_token",
    "bearer",
    "cookie",
    "csrf_token",
    "id_token",
    "internal_secret",
    "password",
    "refresh_token",
    "secret",
    "session_token",
    "service_role",
    "service-role",
}

SENSITIVE_COMPACT_KEYS = {
    "accesstoken",
    "apikey",
    "authtoken",
    "authorization",
    "bearer",
    "cookie",
    "csrftoken",
    "idtoken",
    "internalsecret",
    "refreshtoken",
    "sessiontoken",
    "servicerole",
    "servicerolekey",
}

TOKEN_USAGE_KEYS = {
    "cached_tokens",
    "cachedtokens",
    "completion_tokens",
    "completiontokens",
    "input_tokens",
    "inputtokens",
    "output_tokens",
    "outputtokens",
    "prompt_tokens",
    "prompttokens",
    "total_tokens",
    "totaltokens",
}

SECRET_PATTERNS = [
    (re.compile(r"(?i)\bbearer\s+[a-z0-9._~+/=-]{8,}"), "Bearer [REDACTED]"),
    (re.compile(r"AIza[0-9A-Za-z_-]{20,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"sk-or-v1-[0-9A-Za-z_-]{16,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"sk-[0-9A-Za-z_-]{16,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"gsk_[0-9A-Za-z_-]{16,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)(authorization\s*[:=]\s*)(bearer\s+)?[^\s,;]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(cookie\s*[:=]\s*)[^,\n\r]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(service[_-]?role[_-]?key\s*[:=]\s*)[^\s,;]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(internal[_-]?secret\s*[:=]\s*)[^\s,;]+"), r"\1[REDACTED]"),
]


def capture_completed_turn(
    *,
    final_state: Mapping[str, Any],
    persisted: Mapping[str, Any],
    http_status: int = 200,
    log_path: Path | None = None,
) -> bool:
    return append_smoke_record(
        build_completed_turn_record(
            final_state=final_state,
            persisted=persisted,
            http_status=http_status,
        ),
        log_path=log_path,
    )


def capture_failed_turn(
    *,
    conversation_id: str,
    user_message: str,
    actor: Mapping[str, Any],
    graph_run_id: str | None,
    user_turn_id: str | None,
    failed_node: str,
    error: Exception,
    node_traces: Sequence[Mapping[str, Any]],
    model_calls: Sequence[Mapping[str, Any]],
    state: Mapping[str, Any] | None = None,
    http_status: int | None = None,
    log_path: Path | None = None,
) -> bool:
    return append_smoke_record(
        build_failed_turn_record(
            conversation_id=conversation_id,
            user_message=user_message,
            actor=actor,
            graph_run_id=graph_run_id,
            user_turn_id=user_turn_id,
            failed_node=failed_node,
            error=error,
            node_traces=node_traces,
            model_calls=model_calls,
            state=state,
            http_status=http_status or http_status_for_error(error),
        ),
        log_path=log_path,
    )


def build_completed_turn_record(
    *,
    final_state: Mapping[str, Any],
    persisted: Mapping[str, Any],
    http_status: int = 200,
) -> dict[str, Any]:
    assistant_turn = persisted.get("assistantTurn")
    trace_metadata = final_state.get("trace_metadata") or {}
    return _redacted_record(
        {
            "timestamp": _timestamp(),
            "outcome": "completed",
            "final_http_status": http_status,
            "conversation_id": final_state.get("conversation_id"),
            "graph_run_id": final_state.get("graph_run_id") or persisted.get("graphRunId"),
            "user_turn_id": final_state.get("user_turn_id"),
            "assistant_turn_id": (
                assistant_turn.get("id")
                if isinstance(assistant_turn, Mapping)
                else None
            ),
            "actor_type": _actor_type(final_state.get("actor")),
            "user_message": final_state.get("user_message"),
            "response_blocks": final_state.get("response_blocks", []),
            "provider_model_attempts": _provider_model_attempts(
                final_state.get("model_calls", [])
            ),
            "llm_call_count": len(final_state.get("model_calls", [])),
            "llm_calls": _llm_calls(final_state.get("model_calls", [])),
            "tool_calls": final_state.get("tool_calls", []),
            "node_traces": final_state.get("node_traces", []),
            "conversation_act": final_state.get("conversation_act"),
            "active_flow": final_state.get("active_flow"),
            "turn_policy": final_state.get("turn_policy", {}),
            "signal_updates": final_state.get("signal_updates", []),
            "memory_updates_count": len(final_state.get("memory_updates", [])),
            "selected_candidate_score_breakdowns": _selected_candidate_score_breakdowns(
                final_state
            ),
            "recommendation_run_summary": _recommendation_run_summary(
                final_state.get("recommendation_run")
            ),
            "failed_node": None,
            "error_type": None,
            "error_message": None,
            "trace_id": trace_metadata.get("traceId") or final_state.get("trace_id"),
        }
    )


def build_failed_turn_record(
    *,
    conversation_id: str,
    user_message: str,
    actor: Mapping[str, Any],
    graph_run_id: str | None,
    user_turn_id: str | None,
    failed_node: str,
    error: Exception,
    node_traces: Sequence[Mapping[str, Any]],
    model_calls: Sequence[Mapping[str, Any]],
    state: Mapping[str, Any] | None = None,
    http_status: int = 500,
) -> dict[str, Any]:
    state = state or {}
    failed_provider_attempts = getattr(error, "attempts", [])
    failed_provider_attempts = (
        failed_provider_attempts
        if isinstance(failed_provider_attempts, list)
        else []
    )
    return _redacted_record(
        {
            "timestamp": _timestamp(),
            "outcome": "failed",
            "final_http_status": http_status,
            "conversation_id": conversation_id,
            "graph_run_id": graph_run_id,
            "user_turn_id": user_turn_id,
            "assistant_turn_id": None,
            "actor_type": _actor_type(actor),
            "user_message": user_message,
            "response_blocks": state.get("response_blocks", []),
            "provider_model_attempts": [
                *_provider_model_attempts(model_calls),
                *failed_provider_attempts,
            ],
            "llm_call_count": len(model_calls) + len(failed_provider_attempts),
            "llm_calls": _llm_calls(model_calls),
            "tool_calls": state.get("tool_calls", []),
            "node_traces": node_traces,
            "conversation_act": state.get("conversation_act"),
            "active_flow": state.get("active_flow"),
            "turn_policy": state.get("turn_policy", {}),
            "signal_updates": state.get("signal_updates", []),
            "memory_updates_count": len(state.get("memory_updates", [])),
            "selected_candidate_score_breakdowns": _selected_candidate_score_breakdowns(
                state
            ),
            "recommendation_run_summary": _recommendation_run_summary(
                state.get("recommendation_run")
            ),
            "failed_node": failed_node,
            "error_type": type(error).__name__,
            "error_message": sanitize_error_message(str(error)),
            "trace_id": state.get("trace_id"),
        }
    )


def append_smoke_record(
    record: Mapping[str, Any],
    *,
    log_path: Path | None = None,
) -> bool:
    redacted = redact_secrets(record)
    target_dir = _smoke_log_dir(log_path)
    target = target_dir / _smoke_record_filename(redacted, prefix=_smoke_log_prefix(log_path))
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(redacted, handle, ensure_ascii=True, default=str, indent=2)
            handle.write("\n")
        return True
    except FileExistsError:
        retry_target = target_dir / _smoke_record_filename(
            redacted,
            prefix=_smoke_log_prefix(log_path),
            uniqueness=uuid4().hex[:8],
        )
        try:
            with retry_target.open("x", encoding="utf-8", newline="\n") as handle:
                json.dump(redacted, handle, ensure_ascii=True, default=str, indent=2)
                handle.write("\n")
            return True
        except Exception as exc:
            logger.warning("Failed to write Infinity AI smoke log: %s", exc)
            return False
    except Exception as exc:
        logger.warning("Failed to write Infinity AI smoke log: %s", exc)
        return False


def _smoke_log_dir(log_path: Path | None) -> Path:
    if log_path is None:
        return DEFAULT_SMOKE_LOG_DIR
    if log_path.suffix:
        return log_path.parent
    return log_path


def _smoke_log_prefix(log_path: Path | None) -> str:
    if log_path is not None and log_path.suffix:
        return _safe_filename_part(log_path.stem)
    return "smoke-run"


def _safe_filename_part(value: Any, *, default: str = "unknown") -> str:
    text = str(value or "").strip().lower()
    cleaned = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return cleaned[:80] or default


def _smoke_record_filename(
    record: Mapping[str, Any],
    *,
    prefix: str,
    uniqueness: str | None = None,
) -> str:
    timestamp = _safe_filename_part(record.get("timestamp"), default=_safe_filename_part(_timestamp()))
    outcome = _safe_filename_part(record.get("outcome"), default="turn")
    identifier = (
        record.get("trace_id")
        or record.get("graph_run_id")
        or record.get("conversation_id")
        or uuid4().hex
    )
    unique = _safe_filename_part(uniqueness or identifier, default=uuid4().hex[:8])
    return f"{prefix}-{timestamp}-{outcome}-{unique}.json"


def http_status_for_error(error: Exception) -> int:
    if isinstance(error, ProviderUnavailableError):
        return 503
    if isinstance(error, (LlmValidationError, PlatformBridgeError)):
        return 502
    return 500


def sanitize_error_message(value: str) -> str:
    redacted = redact_secrets(value)
    return str(redacted)[:1000]


def redact_secrets(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return redact_secrets(value.model_dump(mode="json"))
    if isinstance(value, Mapping):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if _is_sensitive_key(key_str):
                redacted[key_str] = "[REDACTED]"
            else:
                redacted[key_str] = redact_secrets(item)
        return redacted
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [redact_secrets(item) for item in value]
    if isinstance(value, str):
        redacted = value
        for pattern, replacement in SECRET_PATTERNS:
            redacted = pattern.sub(replacement, redacted)
        return redacted
    return value


def _redacted_record(record: Mapping[str, Any]) -> dict[str, Any]:
    return _safe_json(redact_secrets(record))


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _actor_type(actor: Any) -> str:
    if isinstance(actor, Mapping) and actor.get("authenticated"):
        return "authenticated"
    return "guest"


def _provider_model_attempts(model_calls: Any) -> list[dict[str, Any]]:
    attempts: list[dict[str, Any]] = []
    for call in model_calls if isinstance(model_calls, Sequence) else []:
        if not isinstance(call, Mapping):
            continue
        usage = call.get("usage") if isinstance(call.get("usage"), Mapping) else {}
        router = usage.get("_infinity_ai_router") if isinstance(usage, Mapping) else None
        router_attempts = (
            router.get("attemptedProviderModels")
            if isinstance(router, Mapping)
            else None
        )
        if isinstance(router_attempts, list) and router_attempts:
            for attempt in router_attempts:
                if isinstance(attempt, Mapping):
                    attempts.append(
                        {
                            "prompt_id": call.get("promptId"),
                            "provider": attempt.get("provider"),
                            "model": attempt.get("model"),
                            "attempt": attempt.get("attempt"),
                            "status": attempt.get("status"),
                            "error_type": attempt.get("errorType"),
                        }
                    )
            continue
        attempts.append(
            {
                "prompt_id": call.get("promptId"),
                "provider": call.get("provider"),
                "model": call.get("model"),
                "attempt": call.get("retryCount", 0),
                "status": "completed",
            }
        )
    return attempts


def _llm_calls(model_calls: Any) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for call in model_calls if isinstance(model_calls, Sequence) else []:
        if not isinstance(call, Mapping):
            continue
        calls.append(
            {
                "prompt_id": call.get("promptId"),
                "prompt_version": call.get("promptVersion"),
                "provider": call.get("provider"),
                "model": call.get("model"),
                "schema_name": call.get("schemaName"),
                "response_id": call.get("responseId"),
                "finish_reason": call.get("finishReason"),
                "input_tokens": call.get("inputTokens"),
                "output_tokens": call.get("outputTokens"),
                "total_tokens": call.get("totalTokens"),
                "cached_tokens": call.get("cachedTokens"),
                "latency_ms": call.get("latencyMs"),
                "retry_count": call.get("retryCount"),
                "usage": call.get("usage", {}),
                "context_pack": call.get("contextPack"),
            }
        )
    return calls


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _model_dump(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return dict(value)
    return value


def _candidate_score_breakdown(value: Any, *, candidate_type: str) -> dict[str, Any] | None:
    candidate = _field(value, "candidate")
    if candidate is None:
        return None

    if candidate_type == "expert":
        metrics = _model_dump(_field(candidate, "metrics", {}))
        active_boost_rules = _field(candidate, "activeBoostRules", []) or []
        return {
            "candidateType": "expert",
            "mentorProfileId": _field(candidate, "mentorProfileId"),
            "mentorUserId": _field(candidate, "mentorUserId"),
            "name": _field(candidate, "name"),
            "title": _field(candidate, "title"),
            "industry": _field(candidate, "industry"),
            "headline": _field(candidate, "headline"),
            "expertise": (_field(candidate, "expertise", []) or [])[:8],
            "slotType": _field(value, "slot_type"),
            "selected": _field(value, "selected"),
            "finalScore": _field(value, "final_score"),
            "rawScores": {
                "intentMatchScore": _field(value, "intent_match_score"),
                "outcomeMatchScore": _field(value, "outcome_match_score"),
                "personaMatchScore": _field(value, "persona_match_score"),
                "expertiseRelevanceScore": _field(value, "expertise_relevance_score"),
                "conversionProbabilityScore": _field(value, "conversion_probability_score"),
                "adminPriorityScore": _field(value, "admin_priority_score"),
                "exposureBalancingScore": _field(value, "exposure_balancing_score"),
            },
            "candidateSignals": {
                "isExpert": _field(candidate, "isExpert"),
                "metadataQualityStatus": _field(candidate, "metadataQualityStatus"),
                "metrics": metrics,
                "retrievalMetadata": _field(candidate, "retrievalMetadata", {}),
                "activeBoostRuleCount": len(active_boost_rules),
                "activeBoostRules": [_model_dump(rule) for rule in active_boost_rules[:3]],
            },
            "scoreExplanation": _field(value, "score_explanation", {}),
        }

    return {
        "candidateType": "resource",
        "resourceId": _field(candidate, "resourceId"),
        "resourceType": _field(candidate, "resourceType"),
        "title": _field(candidate, "title"),
        "href": _field(candidate, "href"),
        "slotType": _field(value, "slot_type"),
        "selected": _field(value, "selected"),
        "finalScore": _field(value, "final_score"),
        "rawScores": {
            "intentMatchScore": _field(value, "intent_match_score"),
            "outcomeMatchScore": _field(value, "outcome_match_score"),
            "contextRelevanceScore": _field(value, "context_relevance_score"),
            "qualityScore": _field(value, "quality_score"),
            "accessibilityScore": _field(value, "accessibility_score"),
        },
        "candidateSignals": {
            "source": _field(candidate, "source"),
            "visibility": _field(candidate, "visibility"),
            "providerName": _field(candidate, "providerName"),
            "category": _field(candidate, "category"),
            "difficulty": _field(candidate, "difficulty"),
            "durationMinutes": _field(candidate, "durationMinutes"),
            "price": _field(candidate, "price"),
            "currency": _field(candidate, "currency"),
            "tags": (_field(candidate, "tags", []) or [])[:8],
            "learningOutcomes": (_field(candidate, "learningOutcomes", []) or [])[:5],
            "avgRating": _field(candidate, "avgRating"),
            "reviewCount": _field(candidate, "reviewCount"),
            "enrollmentCount": _field(candidate, "enrollmentCount"),
        },
        "scoreExplanation": _field(value, "score_explanation", {}),
    }


def _selected_candidate_score_breakdowns(state: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    experts: list[dict[str, Any]] = []
    resources: list[dict[str, Any]] = []
    for item in state.get("selected_candidates", []) or []:
        breakdown = _candidate_score_breakdown(item, candidate_type="expert")
        if breakdown:
            experts.append(breakdown)
    for item in state.get("selected_resource_candidates", []) or []:
        breakdown = _candidate_score_breakdown(item, candidate_type="resource")
        if breakdown:
            resources.append(breakdown)
    return {"experts": experts, "resources": resources}


def _recommendation_run_summary(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    candidates = value.get("candidates")
    candidate_summaries: list[dict[str, Any]] = []
    if isinstance(candidates, Sequence) and not isinstance(candidates, (str, bytes)):
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                continue
            candidate_summaries.append(
                {
                    "mentorProfileId": candidate.get("mentorProfileId"),
                    "mentorUserId": candidate.get("mentorUserId"),
                    "finalScore": candidate.get("finalScore"),
                    "slotType": candidate.get("slotType"),
                    "selected": candidate.get("selected"),
                    "scoreExplanation": candidate.get("scoreExplanation"),
                }
            )
    return {
        "algorithmVersion": value.get("algorithmVersion"),
        "candidateCount": value.get("candidateCount"),
        "selectedCount": value.get("selectedCount"),
        "candidates": candidate_summaries,
    }


def _safe_json(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return _safe_json(value.model_dump(mode="json"))
    if isinstance(value, Mapping):
        return {str(key): _safe_json(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_safe_json(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _is_sensitive_key(key: str) -> bool:
    normalized = key.replace("-", "_").lower()
    compact = re.sub(r"[^a-z0-9]+", "", key.lower())
    if normalized in TOKEN_USAGE_KEYS or compact in TOKEN_USAGE_KEYS:
        return False
    return any(part in normalized for part in SENSITIVE_KEY_PARTS) or any(
        part in compact for part in SENSITIVE_COMPACT_KEYS
    )
