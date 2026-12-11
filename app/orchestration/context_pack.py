from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.llm.schemas import (
    MAX_CONTEXT_FACT_LENGTH,
    PendingInteraction,
    RESERVED_CONTEXT_KEYS,
)


CHARS_PER_TOKEN = 4
AGENT_COMMAND_TOKEN_BUDGET = 2_200
SPECIALIZED_PLAN_TOKEN_BUDGET = 1_400
RESPONSE_COMPOSER_TOKEN_BUDGET = 2_200
CONVERSATION_SUMMARY_KEY = "conversation_summary"
CONVERSATION_THREADS_KEY = "conversation_threads"
CONVERSATION_THREAD_ID_KEY = "conversation_thread_id"
CONVERSATION_DISPOSITION_KEY = "conversation_disposition"
CONVERSATION_PROGRESS_KEY = "conversation_progress"
PENDING_INTERACTION_KEY = "pending_interaction"
RECENT_SESSION_REFERENCES_KEY = "recent_session_references"
MAX_PERSISTENT_CONVERSATION_THREADS = 3
MAX_CONVERSATION_THREADS = MAX_PERSISTENT_CONVERSATION_THREADS + 1
LEGACY_SIGNAL_KEYS = frozenset(
    {
        "goal_workspace_v2",
        CONVERSATION_DISPOSITION_KEY,
        CONVERSATION_PROGRESS_KEY,
    }
)


class ContextBudgetError(ValueError):
    pass


class ContextPackTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    contextPackName: str
    packedCharCount: int
    approximateTokenBudget: int
    approximateTokenCount: int
    rawContextOmitted: bool = True
    compactedTurnCount: int = 0
    memoryItemCountBefore: int = 0
    memoryItemCountAfter: int = 0
    activeGoalIncluded: bool = False
    conversationSummaryIncluded: bool = False
    omittedSections: list[str] = Field(default_factory=list)


class PackedContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    payload: dict[str, Any]
    trace: ContextPackTrace


def _json_size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=True, sort_keys=True, default=str))


def _clip_text(value: Any, *, limit: int = 700) -> str:
    text = str(value or "").strip()
    if len(text) <= limit:
        return text
    return f"{text[:limit].rstrip()}..."


def _non_empty_payload(value: dict[str, Any]) -> dict[str, Any]:
    return {
        key: item
        for key, item in value.items()
        if item not in (None, "", [], {})
    }


def _ensure_budget(*, name: str, payload: dict[str, Any], token_budget: int) -> ContextPackTrace:
    char_count = _json_size(payload)
    token_count = max(1, (char_count + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN)
    if char_count > token_budget * CHARS_PER_TOKEN:
        raise ContextBudgetError(
            f"{name} packed context exceeded budget: {char_count} chars "
            f"for ~{token_budget} tokens"
        )
    return ContextPackTrace(
        contextPackName=name,
        packedCharCount=char_count,
        approximateTokenBudget=token_budget,
        approximateTokenCount=token_count,
    )


def _pack(
    *,
    name: str,
    payload: dict[str, Any],
    token_budget: int,
    compacted_turn_count: int,
    memory_item_count_before: int,
    memory_item_count_after: int,
    active_goal_included: bool,
) -> PackedContext:
    trace = _ensure_budget(name=name, payload=payload, token_budget=token_budget)
    trace = trace.model_copy(
        update={
            "compactedTurnCount": compacted_turn_count,
            "memoryItemCountBefore": memory_item_count_before,
            "memoryItemCountAfter": memory_item_count_after,
            "activeGoalIncluded": active_goal_included,
        }
    )
    return PackedContext(name=name, payload=payload, trace=trace)


def compact_turns(turns: list[dict[str, Any]], *, limit: int = 3) -> list[dict[str, Any]]:
    compact: list[dict[str, Any]] = []
    for turn in turns[-limit:]:
        item: dict[str, Any] = {
            "actor": turn.get("actor") or turn.get("role"),
        }
        for source_key, target_key in (
            ("inputText", "inputText"),
            ("content", "content"),
            ("message", "message"),
        ):
            if turn.get(source_key):
                item[target_key] = _clip_text(turn.get(source_key), limit=500)
                break
        response_blocks = turn.get("responseBlocks")
        if isinstance(response_blocks, list):
            visible_parts: list[str] = []
            displayed_experts: list[dict[str, Any]] = []
            displayed_resources: list[dict[str, Any]] = []
            for block_index, block in enumerate(response_blocks):
                if not isinstance(block, dict):
                    continue
                if block_index < 2:
                    for key in ("content", "question", "title", "suggestedReply"):
                        if block.get(key):
                            visible_parts.append(_clip_text(block[key], limit=220))
                            break
                if block.get("type") == "expert_cards":
                    experts = block.get("experts")
                    if isinstance(experts, list):
                        displayed_experts.extend(
                            _non_empty_payload(
                                {
                                    "resultId": _clip_text(
                                        expert.get("mentorProfileId"), limit=255
                                    ),
                                    "mentorUserId": _clip_text(
                                        expert.get("mentorUserId"), limit=255
                                    ),
                                    "mentorProfileId": _clip_text(
                                        expert.get("mentorProfileId"), limit=255
                                    ),
                                    "name": _clip_text(expert.get("name"), limit=120),
                                    "title": _clip_text(expert.get("title"), limit=120),
                                }
                            )
                            for expert in experts[:3]
                            if isinstance(expert, dict)
                        )
                if block.get("type") == "resource_cards":
                    resources = block.get("resources")
                    if isinstance(resources, list):
                        displayed_resources.extend(
                            _non_empty_payload(
                                {
                                    "resultId": _clip_text(
                                        resource.get("resourceId"), limit=255
                                    ),
                                    "resourceId": _clip_text(
                                        resource.get("resourceId"), limit=255
                                    ),
                                    "resourceType": _clip_text(
                                        resource.get("resourceType"), limit=80
                                    ),
                                    "title": _clip_text(resource.get("title"), limit=160),
                                }
                            )
                            for resource in resources[:3]
                            if isinstance(resource, dict)
                        )
            if visible_parts:
                item["assistantVisibleSummary"] = " | ".join(visible_parts)
            if displayed_experts:
                item["displayedExperts"] = displayed_experts[:3]
            if displayed_resources:
                item["displayedResources"] = displayed_resources[:3]
        compact.append(_non_empty_payload(item))
    return compact


def compact_memory_items(
    memory_items: list[dict[str, Any]],
    *,
    limit: int = 2,
) -> list[dict[str, Any]]:
    compact: list[dict[str, Any]] = []
    for item in memory_items[:limit]:
        compact.append(
            _non_empty_payload(
                {
                    "memoryType": item.get("memoryType") or item.get("memory_type"),
                    "content": _clip_text(item.get("content"), limit=420),
                    "confidence": item.get("confidence"),
                }
            )
        )
    return compact


def _clip_context_value(value: Any) -> Any:
    if isinstance(value, str):
        if len(value) > MAX_CONTEXT_FACT_LENGTH:
            return None
        return _clip_text(value, limit=420)
    if isinstance(value, (int, float, bool)):
        return value
    if isinstance(value, list):
        return [
            compact
            for item in value[:8]
            if (compact := _clip_context_value(item)) not in (None, "", [], {})
        ]
    return None


def compact_session_references(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    raw_items = value.get("items")
    items = raw_items if isinstance(raw_items, list) else []
    compact_items = [
        _non_empty_payload(
            {
                "position": item.get("position"),
                "session_id": _clip_text(item.get("session_id"), limit=64),
                "mentor_user_id": _clip_text(
                    item.get("mentor_user_id"), limit=255
                ),
                "mentor_name": _clip_text(item.get("mentor_name"), limit=120),
                "title": _clip_text(item.get("title"), limit=240),
                "status": _clip_text(item.get("status"), limit=40),
                "scheduled_at": _clip_text(item.get("scheduled_at"), limit=64),
            }
        )
        for item in items[:5]
        if isinstance(item, dict) and item.get("session_id")
    ]
    compact = _non_empty_payload(
        {
            "query_mode": _clip_text(value.get("query_mode"), limit=32),
            "captured_at": _clip_text(value.get("captured_at"), limit=64),
            "items": compact_items,
        }
    )
    return compact or None


def compact_signal_snapshot(
    signal_snapshot: dict[str, Any],
    *,
    limit: int = 24,
) -> dict[str, Any]:
    facts: list[tuple[str, Any]] = []
    for raw_key, raw_value in signal_snapshot.items():
        key = str(raw_key or "").strip()
        if not key or key in RESERVED_CONTEXT_KEYS or key in LEGACY_SIGNAL_KEYS:
            continue
        value = _clip_context_value(raw_value)
        if value in (None, "", [], {}):
            continue
        facts.append((key[:120], value))
    compact = dict(facts[-max(0, limit) :]) if limit else {}
    session_references = compact_session_references(
        signal_snapshot.get(RECENT_SESSION_REFERENCES_KEY)
    )
    if session_references:
        compact[RECENT_SESSION_REFERENCES_KEY] = session_references
    return compact


def compact_pending_interaction(pending_interaction: PendingInteraction) -> dict[str, Any]:
    return _non_empty_payload(
        {
            "target_flow": pending_interaction.target_flow,
            "resolution_mode": pending_interaction.resolution_mode,
            "authorized_capability": pending_interaction.authorized_capability,
            "original_question_text": _clip_text(
                pending_interaction.original_question_text,
                limit=500,
            ),
            "requested_information": [
                item.model_dump(mode="json")
                for item in pending_interaction.requested_information
            ],
            "turns_elapsed": pending_interaction.turns_elapsed,
            "expires_after_turns": pending_interaction.expires_after_turns,
        }
    )


def compact_conversation_threads(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    persistent: list[dict[str, str]] = []
    recent_side: dict[str, str] | None = None
    for item in value:
        if not isinstance(item, dict):
            continue
        thread_id = _clip_text(item.get("id"), limit=64)
        summary = _clip_text(item.get("summary"), limit=600)
        if thread_id and summary:
            compact = {"id": thread_id, "summary": summary}
            if item.get("transient") is True:
                recent_side = {**compact, "kind": "recent_side"}
            else:
                persistent.append(compact)
    return [
        *persistent[-MAX_PERSISTENT_CONVERSATION_THREADS:],
        *([recent_side] if recent_side is not None else []),
    ]


def pack_agent_command_context(
    *,
    user_message: str,
    current_turn_id: str | None,
    phase: str,
    turns: list[dict[str, Any]],
    signal_snapshot: dict[str, Any],
    pending_interaction: PendingInteraction | None,
    memory_items: list[dict[str, Any]],
    conversation_progress: dict[str, Any] | None = None,
) -> PackedContext:
    prior_turns = [
        turn for turn in turns if str(turn.get("id") or "") != current_turn_id
    ]
    recent_turns = compact_turns(prior_turns, limit=3)
    compact_memory = compact_memory_items(memory_items, limit=2)
    compact_signal = compact_signal_snapshot(signal_snapshot)
    suspended_threads = compact_conversation_threads(
        signal_snapshot.get(CONVERSATION_THREADS_KEY)
    )
    conversation_summary = _clip_text(
        signal_snapshot.get(CONVERSATION_SUMMARY_KEY),
        limit=1_200,
    )
    compact_pending = (
        compact_pending_interaction(pending_interaction)
        if pending_interaction is not None
        else None
    )
    prior_assistant_response_count = sum(
        1
        for turn in prior_turns
        if isinstance(turn, dict)
        and isinstance(turn.get("responseBlocks"), list)
        and bool(turn["responseBlocks"])
    )
    omitted_sections: list[str] = []

    def payload() -> dict[str, Any]:
        return _non_empty_payload(
            {
                "user_message": _clip_text(user_message, limit=2_000),
                "current_phase": phase,
                "conversation_summary": conversation_summary,
                "suspended_threads": suspended_threads,
                "signal_snapshot": compact_signal,
                "pending_interaction": compact_pending,
                "recent_turns": recent_turns,
                "prior_turn_count": len(prior_turns),
                "runtime_context": {
                    "prior_assistant_response_count": prior_assistant_response_count,
                    "ui_choices_available": bool(
                        prior_assistant_response_count
                        and not (conversation_progress or {}).get(
                            "choicesPreviouslyPresented"
                        )
                    ),
                },
                "memory_items": compact_memory,
                "memory_item_count": len(memory_items),
                "conversation_progress": conversation_progress,
            }
        )

    budget_chars = AGENT_COMMAND_TOKEN_BUDGET * CHARS_PER_TOKEN
    while _json_size(payload()) > budget_chars:
        if len(recent_turns) > 2:
            recent_turns = recent_turns[-2:]
            omitted_sections.append("older_recent_turns")
            continue
        if len(compact_memory) > 1:
            compact_memory = compact_memory[:1]
            omitted_sections.append("additional_memory_items")
            continue
        if compact_memory:
            compact_memory = []
            omitted_sections.append("memory_items")
            continue
        if suspended_threads:
            suspended_threads = suspended_threads[1:]
            if "older_conversation_thread" not in omitted_sections:
                omitted_sections.append("older_conversation_thread")
            continue
        if len(recent_turns) > 1:
            recent_turns = recent_turns[-1:]
            omitted_sections.append("additional_recent_turn")
            continue
        active_fact_keys = [
            key for key in compact_signal if key != RECENT_SESSION_REFERENCES_KEY
        ]
        if active_fact_keys:
            compact_signal.pop(active_fact_keys[0], None)
            if "additional_active_facts" not in omitted_sections:
                omitted_sections.append("additional_active_facts")
            continue
        if RECENT_SESSION_REFERENCES_KEY in compact_signal:
            compact_signal.pop(RECENT_SESSION_REFERENCES_KEY, None)
            omitted_sections.append("recent_session_references")
            continue
        raise ContextBudgetError(
            "agent_command minimum grounded context exceeded its token budget"
        )

    packed = _pack(
        name="agent_command",
        payload=payload(),
        token_budget=AGENT_COMMAND_TOKEN_BUDGET,
        compacted_turn_count=len(recent_turns),
        memory_item_count_before=len(memory_items),
        memory_item_count_after=len(compact_memory),
        active_goal_included=False,
    )
    return packed.model_copy(
        update={
            "trace": packed.trace.model_copy(
                update={
                    "conversationSummaryIncluded": bool(conversation_summary),
                    "omittedSections": omitted_sections,
                }
            )
        }
    )


def pack_response_composer_context(
    *,
    user_message: str,
    current_turn_id: str | None,
    turns: list[dict[str, Any]],
    signal_snapshot: dict[str, Any],
    selected_move: str,
    tool_results: list[dict[str, Any]],
    safety_assessment: dict[str, Any],
    choices_allowed: bool,
) -> PackedContext:
    prior_turns = [
        turn for turn in turns if str(turn.get("id") or "") != current_turn_id
    ]
    recent_turns = compact_turns(prior_turns, limit=2)
    compact_signal = compact_signal_snapshot(signal_snapshot, limit=16)
    omitted_sections: list[str] = []

    def payload() -> dict[str, Any]:
        return _non_empty_payload(
            {
                "user_message": _clip_text(user_message, limit=2_000),
                "selected_move": selected_move,
                "active_thread": _clip_text(
                    signal_snapshot.get(CONVERSATION_SUMMARY_KEY),
                    limit=600,
                ),
                "grounded_facts": compact_signal,
                "recent_turns": recent_turns,
                "tool_results": tool_results,
                "safety_assessment": safety_assessment,
                "choices_allowed": choices_allowed,
            }
        )

    budget_chars = RESPONSE_COMPOSER_TOKEN_BUDGET * CHARS_PER_TOKEN
    while _json_size(payload()) > budget_chars:
        if len(recent_turns) > 1:
            recent_turns = recent_turns[-1:]
            omitted_sections.append("additional_recent_turn")
            continue
        if recent_turns:
            recent_turns = []
            omitted_sections.append("recent_turns")
            continue
        active_fact_keys = [
            key for key in compact_signal if key != RECENT_SESSION_REFERENCES_KEY
        ]
        if active_fact_keys:
            compact_signal.pop(active_fact_keys[0], None)
            if "additional_active_facts" not in omitted_sections:
                omitted_sections.append("additional_active_facts")
            continue
        raise ContextBudgetError(
            "response_composer minimum grounded context exceeded its token budget"
        )

    packed = _pack(
        name="response_composer",
        payload=payload(),
        token_budget=RESPONSE_COMPOSER_TOKEN_BUDGET,
        compacted_turn_count=len(recent_turns),
        memory_item_count_before=0,
        memory_item_count_after=0,
        active_goal_included=False,
    )
    return packed.model_copy(
        update={
            "trace": packed.trace.model_copy(
                update={
                    "conversationSummaryIncluded": bool(
                        signal_snapshot.get(CONVERSATION_SUMMARY_KEY)
                    ),
                    "omittedSections": omitted_sections,
                }
            )
        }
    )


def pack_specialized_plan_context(
    *,
    name: str,
    user_message: str,
    current_turn_id: str | None,
    turns: list[dict[str, Any]],
    signal_snapshot: dict[str, Any],
    context_relation: str,
    support_family: str | None = None,
) -> PackedContext:
    prior_turns = [
        turn for turn in turns if str(turn.get("id") or "") != current_turn_id
    ]
    recent_turns = compact_turns(prior_turns, limit=2)
    compact_signal = compact_signal_snapshot(signal_snapshot, limit=12)
    omitted_sections: list[str] = []

    def payload() -> dict[str, Any]:
        return _non_empty_payload(
            {
                "user_message": _clip_text(user_message, limit=2_000),
                "context_relation": context_relation,
                "active_thread": _clip_text(
                    signal_snapshot.get(CONVERSATION_SUMMARY_KEY),
                    limit=600,
                ),
                "grounded_facts": compact_signal,
                "recent_turns": recent_turns,
                "support_family": support_family,
            }
        )

    budget_chars = SPECIALIZED_PLAN_TOKEN_BUDGET * CHARS_PER_TOKEN
    while _json_size(payload()) > budget_chars:
        if len(recent_turns) > 1:
            recent_turns = recent_turns[-1:]
            omitted_sections.append("additional_recent_turn")
            continue
        if recent_turns:
            recent_turns = []
            omitted_sections.append("recent_turns")
            continue
        if compact_signal:
            compact_signal.pop(next(iter(compact_signal)))
            if "additional_active_facts" not in omitted_sections:
                omitted_sections.append("additional_active_facts")
            continue
        raise ContextBudgetError(
            f"{name} minimum grounded context exceeded its token budget"
        )

    packed = _pack(
        name=name,
        payload=payload(),
        token_budget=SPECIALIZED_PLAN_TOKEN_BUDGET,
        compacted_turn_count=len(recent_turns),
        memory_item_count_before=0,
        memory_item_count_after=0,
        active_goal_included=False,
    )
    return packed.model_copy(
        update={
            "trace": packed.trace.model_copy(
                update={
                    "conversationSummaryIncluded": bool(
                        signal_snapshot.get(CONVERSATION_SUMMARY_KEY)
                    ),
                    "omittedSections": omitted_sections,
                }
            )
        }
    )
