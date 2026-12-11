from __future__ import annotations

import asyncio
from dataclasses import replace
from time import perf_counter
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, TypedDict
from uuid import NAMESPACE_URL, uuid4, uuid5

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from app.adapters.platform_client import PlatformClient
from app.adapters.platform_contracts import PlatformSessionQueryResult
from app.core.errors import PlatformBridgeError
from app.llm.prompts import (
    PROMPTS,
    build_agent_command_prompt,
    build_agent_frame_gate_prompt,
    build_agent_move_gate_prompt,
    build_response_composer_prompt,
    build_session_query_plan_prompt,
    build_simple_goal_memory_prompt,
    build_support_search_plan_prompt,
)
from app.llm.commands import (
    AGENT_MOVES,
    AdvancingReply,
    AgentContextPatch,
    AgentFrameDecision,
    AgentMove,
    AgentPlatformCapability,
    AgentRouteDecision,
    AskActionWithoutChoices,
    AskCommand,
    ContentBroadeningReply,
    ContentBroadeningReplyWithoutChoices,
    ContentSearchPlan,
    DialogueCommand,
    FindSupportCommand,
    NaturalReply,
    MentorBroadeningReply,
    MentorBroadeningReplyWithoutChoices,
    MentorDiscoveryAskAction,
    MentorDiscoveryAskActionWithoutChoices,
    MentorDiscoveryPendingAskAction,
    MentorDiscoveryPendingAskActionWithoutChoices,
    PauseCommand,
    PendingAskAction,
    PendingAskActionWithoutChoices,
    QuestionReply,
    QuerySessionsCommand,
    RespondCommand,
    SessionQueryPlan,
    StatementReply,
    SupportSearchPlan,
    SupportiveReply,
    agent_route_tools,
    agent_tools_for_move,
    bind_agent_action,
    bind_agent_route,
    command_move,
)
from app.llm.provider import LlmCallResult, LlmProvider
from app.llm.schemas import (
    ExpertSearchBrief,
    PendingInformationRequest,
    PendingInteraction,
    SessionQueryRequest,
    SimpleGoalMemoryDecision,
    SimpleGoalMemoryProposal,
    SimpleSafetyAssessment,
    SimpleToolRoute,
    SimpleTurnAction,
    SimpleTurnPlan,
    ContextValueEntry,
    RESERVED_CONTEXT_KEYS,
    simple_action_contract,
)
from app.matching.allocation import select_slots
from app.matching.config import MatchingConfig, matching_config_from_policy_snapshot
from app.matching.models import (
    PlatformCandidate,
    PlatformRecommendationOffer,
    PlatformResourceCandidate,
)
from app.matching.resource_scoring import score_resource_candidate, select_resource_slots
from app.matching.scoring import score_candidate
from app.observability.smoke_log import (
    capture_completed_turn,
    capture_failed_turn,
    http_status_for_error,
)
from app.orchestration.context_pack import (
    CONVERSATION_DISPOSITION_KEY,
    CONVERSATION_PROGRESS_KEY,
    CONVERSATION_SUMMARY_KEY,
    CONVERSATION_THREAD_ID_KEY,
    CONVERSATION_THREADS_KEY,
    LEGACY_SIGNAL_KEYS,
    MAX_CONVERSATION_THREADS,
    MAX_PERSISTENT_CONVERSATION_THREADS,
    PENDING_INTERACTION_KEY,
    RECENT_SESSION_REFERENCES_KEY,
    compact_signal_snapshot,
    compact_turns,
    pack_agent_command_context,
    pack_response_composer_context,
    pack_specialized_plan_context,
)
GRAPH_VERSION = "infinity-dialogue-runtime-v54"
IDEMPOTENCY_WAIT_SECONDS = 120
MIN_DURABLE_GOAL_MEMORY_CONFIDENCE = 0.9
MAX_CONSECUTIVE_CLARIFICATIONS = 9
VALID_PHASES = {
    "discovery",
    "clarifying",
    "mini_clarity",
    "framework",
    "expert_recommendation",
    "session_readiness",
    "continuity",
}


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _elapsed_ms(started_at: float) -> int:
    return int((perf_counter() - started_at) * 1000)


def _safe_json(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_safe_json(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _safe_json(item) for key, item in value.items()}
    return value


def _dialogue_command_trace(value: Any) -> Any:
    if not isinstance(value, DialogueCommand):
        return _safe_json(value)
    return {
        "move": command_move(value),
        **value.model_dump(mode="json"),
    }


def _simple_turn_plan_trace(plan: SimpleTurnPlan | None) -> dict[str, Any] | None:
    if plan is None:
        return None
    return {
        "conversation_act": plan.conversation_act,
        "engagement_state": plan.decision.engagement_state,
        "user_feedback": plan.decision.user_feedback,
        "active_flow": plan.active_flow,
        "action": plan.action,
        "phase": plan.phase,
        "governance": plan.governance.model_dump(mode="json"),
        "action_payload": plan.action_payload.model_dump(mode="json"),
        "response_blocks": [
            block.model_dump(mode="json") for block in plan.response_blocks
        ],
        "context_continuity": {
            **plan.context_continuity.model_dump(mode="json"),
            "carry_prior_context": plan.context_continuity.carry_prior_context,
        },
        "conversation_summary": plan.conversation_summary,
        "context_updates": [
            entry.model_dump(mode="json") for entry in plan.context_updates
        ],
        "pending_resolution": plan.pending_resolution.model_dump(mode="json"),
        "expert_search_brief": plan.expert_search_brief.model_dump(mode="json"),
        "resource_search_brief": plan.resource_search_brief.model_dump(mode="json"),
        "expert_selection_intent": plan.expert_selection_intent,
        "max_experts": plan.max_experts,
        "allowed_resource_types": list(plan.allowed_resource_types),
        "excluded_resource_types": list(plan.excluded_resource_types),
    }


def _llm_call_trace(result: LlmCallResult[Any]) -> dict[str, Any]:
    usage = result.usage or {}
    return {
        "prompt_id": result.prompt_id,
        "prompt_version": result.prompt_version,
        "prompt_hash": result.prompt_hash,
        "provider": result.provider,
        "model": result.model,
        "schema_name": result.schema_name,
        "response_id": result.response_id,
        "finish_reason": result.finish_reason,
        "input_tokens": usage.get("input_tokens") or usage.get("prompt_tokens"),
        "output_tokens": usage.get("output_tokens") or usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "cached_tokens": usage.get("cached_tokens"),
        "latency_ms": result.latency_ms,
        "retry_count": result.retry_count,
        "tool_calls": result.tool_calls or [],
        "usage": _safe_json(usage),
        "context_pack": (result.metadata or {}).get("contextPack"),
    }


class CompiledTurnPolicy(TypedDict):
    action: SimpleTurnAction
    required_tools: list[SimpleToolRoute]
    authorized_tools: list[SimpleToolRoute]
    denied_tools: list[SimpleToolRoute]
    is_recommendation: bool
    question_required: bool
    memory_evaluation_requested: bool
    memory_evaluation_authorized: bool
    user_class: str
    depth_mode: str
    safety_action: str
    exit_mode: str


class SimplePipelineState(TypedDict, total=False):
    trace_id: str
    graph_version: str
    conversation_id: str
    user_message: str
    actor: dict[str, Any]
    platform_base_url: str
    platform_client: PlatformClient
    provider: LlmProvider
    graph_run_id: str
    user_turn_id: str
    policy_context: dict[str, Any]
    signal_snapshot: dict[str, Any]
    pending_interaction: PendingInteraction | None
    pending_resolution: dict[str, Any]
    expert_signal_snapshot: dict[str, Any]
    phase_before: str
    phase_after: str
    conversation_act: str
    active_flow: str
    simple_turn_plan: SimpleTurnPlan
    trajectory_validation: dict[str, Any]
    response_validation: dict[str, Any]
    memory_proposals: list[SimpleGoalMemoryProposal]
    turn_policy: CompiledTurnPolicy
    response_blocks: list[dict[str, Any]]
    recommendation_run: dict[str, Any] | None
    memory_updates: list[dict[str, Any]]
    trace_metadata: dict[str, Any]
    persisted: dict[str, Any]
    node_traces: list[dict[str, Any]]
    model_calls: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]
    expert_candidates: list[Any]
    scored_candidates: list[Any]
    selected_candidates: list[Any]
    selected_expert_ids: list[str]
    recommendation_offer_ids: list[str]
    expert_matching_config: MatchingConfig
    expert_matching_policy: dict[str, Any]
    resource_candidates: list[Any]
    scored_resource_candidates: list[Any]
    selected_resource_candidates: list[Any]
    selected_resource_ids: list[str]
    resource_matching_config: MatchingConfig
    resource_matching_policy: dict[str, Any]
    session_query_result: dict[str, Any]
    session_query_request: SessionQueryRequest | None
    failed_node: str
    agent_command: dict[str, Any]
    agent_route: AgentRouteDecision
    controller_command: DialogueCommand
    support_search_plan: SupportSearchPlan | None
    offered_support_search_plan: SupportSearchPlan | None
    session_query_plan: SessionQueryPlan | None
    agent_command_history: list[dict[str, Any]]
    agent_step_count: int
    turn_goal: str
    safety_assessment: SimpleSafetyAssessment
    conversation_progress: dict[str, Any]


class SimplePipelineNodeError(Exception):
    def __init__(
        self,
        *,
        node_name: str,
        state: SimplePipelineState,
        original: Exception,
    ) -> None:
        super().__init__(str(original))
        self.node_name = node_name
        self.state = state
        self.original = original


NodeFn = Callable[[SimplePipelineState], Awaitable[dict[str, Any]]]


async def _record_failed_run(
    state: SimplePipelineState,
    *,
    node_name: str,
    error: Exception,
) -> None:
    failed_payload = {
        "conversationId": state["conversation_id"],
        "actor": state["actor"],
        "graphRunId": state.get("graph_run_id"),
        "userTurnId": state.get("user_turn_id"),
        "phaseBefore": state.get("phase_before"),
        "phaseAfter": state.get("phase_after"),
        "stateAfter": {
            "phase": state.get("phase_after"),
            "conversationAct": state.get("conversation_act"),
            "activeFlow": state.get("active_flow"),
        },
        "nodeTraces": state.get("node_traces", []),
        "modelCalls": state.get("model_calls", []),
        "selectedExpertIds": state.get("selected_expert_ids", []),
        "error": {
            "node": node_name,
            "type": type(error).__name__,
            "message": str(error)[:1000],
            "routerAttempts": _safe_json(getattr(error, "attempts", [])),
        },
    }
    capture_failed_turn(
        conversation_id=state["conversation_id"],
        user_message=state["user_message"],
        actor=state["actor"],
        graph_run_id=state.get("graph_run_id"),
        user_turn_id=state.get("user_turn_id"),
        failed_node=node_name,
        error=error,
        node_traces=state.get("node_traces", []),
        model_calls=state.get("model_calls", []),
        state=state,
        http_status=http_status_for_error(error),
    )
    if not state.get("graph_run_id"):
        return
    try:
        await state["platform_client"].mark_graph_run_failed(failed_payload)
    except PlatformBridgeError:
        return


def _trace_node(node_name: str, fn: NodeFn) -> NodeFn:
    async def wrapped(state: SimplePipelineState) -> dict[str, Any]:
        started_at = _iso_now()
        started_perf = perf_counter()
        try:
            update = dict(await fn(state))
            summary = _safe_json(update.pop("_summary", {}))
            trace = {
                "node": node_name,
                "startedAt": started_at,
                "completedAt": _iso_now(),
                "latencyMs": _elapsed_ms(started_perf),
                "status": "completed",
                "summary": summary,
            }
            return {
                **update,
                "node_traces": [*state.get("node_traces", []), trace],
            }
        except Exception as exc:
            trace = {
                "node": node_name,
                "startedAt": started_at,
                "completedAt": _iso_now(),
                "latencyMs": _elapsed_ms(started_perf),
                "status": "failed",
                "summary": {
                    "errorType": type(exc).__name__,
                    "error": str(exc)[:500],
                    "routerAttempts": _safe_json(getattr(exc, "attempts", [])),
                },
            }
            failed_state: SimplePipelineState = {
                **state,
                "node_traces": [*state.get("node_traces", []), trace],
                "failed_node": node_name,
            }
            await _record_failed_run(
                failed_state,
                node_name=node_name,
                error=exc,
            )
            raise SimplePipelineNodeError(
                node_name=node_name,
                state=failed_state,
                original=exc,
            ) from exc

    return wrapped


def _memory_items(policy_context: dict[str, Any]) -> list[dict[str, Any]]:
    items = policy_context.get("memoryItems") or []
    return items if isinstance(items, list) else []


def _cross_chat_memory_enabled(state: dict[str, Any]) -> bool:
    policy = state.get("policy_context", {}).get("policy", {})
    feature_flags = policy.get("featureFlags") if isinstance(policy, dict) else {}
    return bool(
        isinstance(feature_flags, dict)
        and feature_flags.get("crossChatMemoryEnabled")
        and state.get("actor", {}).get("authenticated")
    )


def _goal_memory_updates_from_proposals(state: dict[str, Any]) -> list[dict[str, Any]]:
    if not _cross_chat_memory_enabled(state):
        return []

    updates: list[dict[str, Any]] = []
    for proposal in state.get("memory_proposals", []):
        if not isinstance(proposal, SimpleGoalMemoryProposal):
            continue
        if proposal.confidence < MIN_DURABLE_GOAL_MEMORY_CONFIDENCE:
            continue
        content = proposal.content.strip()
        if not content:
            continue
        evidence = [
            {"source": "user", "excerpt": item}
            for item in proposal.evidence
            if item.strip()
        ]
        if not evidence:
            evidence = [{"source": "user", "excerpt": state.get("user_message", "")[:500]}]
        updates.append(
            {
                "memoryType": "goal",
                "content": content,
                "confidence": proposal.confidence,
                "provenance": {
                    "source": "simple_goal_memory",
                    "memoryKind": "cross_chat_goal_v1",
                    "canonicalGoalKey": proposal.canonical_goal_key,
                    "status": proposal.status,
                    "domains": proposal.domains,
                    "evidence": evidence,
                    "conversationId": state.get("conversation_id"),
                    "userTurnId": state.get("user_turn_id"),
                    "traceId": state.get("trace_id"),
                    "phase": state.get("phase_after"),
                },
            }
        )
    return updates


def _merge_list(existing: Any, incoming: list[Any]) -> list[Any]:
    values: list[Any] = []
    for value in existing if isinstance(existing, list) else [existing]:
        normalized = value.strip() if isinstance(value, str) else value
        if normalized not in (None, "") and not any(
            type(item) is type(normalized) and item == normalized for item in values
        ):
            values.append(normalized)
    for value in incoming:
        normalized = value.strip() if isinstance(value, str) else value
        if normalized not in (None, "") and not any(
            type(item) is type(normalized) and item == normalized for item in values
        ):
            values.append(normalized)
    return values


def _merge_context_entries(
    signal_snapshot: dict[str, Any],
    entries: list[ContextValueEntry],
) -> dict[str, Any]:
    snapshot = dict(signal_snapshot or {})
    for entry in entries:
        key = entry.key.strip()
        value = entry.value
        if isinstance(value, list):
            snapshot[key] = _merge_list(
                snapshot.get(key),
                [item for item in value if item is not None],
            )
        elif value not in (None, "", [], {}):
            if isinstance(snapshot.get(key), list):
                snapshot[key] = _merge_list(snapshot.get(key), [value])
            else:
                snapshot[key] = value
    return snapshot


_THREAD_FRAME_KEYS = frozenset(
    {
        "id",
        "summary",
        "facts",
        "transient",
        PENDING_INTERACTION_KEY,
        RECENT_SESSION_REFERENCES_KEY,
    }
)


def _legacy_thread_id(summary: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"infinity-ai-thread:{summary}"))


def _validated_thread_frame(raw_frame: Any) -> dict[str, Any]:
    if isinstance(raw_frame, str):
        summary = raw_frame.strip()
        if not summary or len(summary) > 1_200:
            raise ValueError("conversation thread history is malformed")
        return {"id": _legacy_thread_id(summary), "summary": summary, "facts": {}}
    if not isinstance(raw_frame, dict) or set(raw_frame) - _THREAD_FRAME_KEYS:
        raise ValueError("conversation thread history is malformed")
    thread_id = str(raw_frame.get("id") or "").strip()
    summary = str(raw_frame.get("summary") or "").strip()
    facts = raw_frame.get("facts") or {}
    transient = raw_frame.get("transient", False)
    if (
        not thread_id
        or len(thread_id) > 64
        or not summary
        or len(summary) > 1_200
        or not isinstance(facts, dict)
        or len(facts) > 24
        or not isinstance(transient, bool)
    ):
        raise ValueError("conversation thread history is malformed")
    for key, value in facts.items():
        if key in RESERVED_CONTEXT_KEYS:
            raise ValueError("conversation thread facts contain a reserved key")
        ContextValueEntry.model_validate({"key": key, "value": value})
    frame: dict[str, Any] = {
        "id": thread_id,
        "summary": summary,
        "facts": facts,
    }
    if transient:
        frame["transient"] = True
    pending = raw_frame.get(PENDING_INTERACTION_KEY)
    if pending is not None:
        frame[PENDING_INTERACTION_KEY] = PendingInteraction.model_validate(
            pending
        ).model_dump(mode="json")
    session_references = raw_frame.get(RECENT_SESSION_REFERENCES_KEY)
    if session_references is not None:
        if not isinstance(session_references, dict):
            raise ValueError("conversation thread session references are malformed")
        frame[RECENT_SESSION_REFERENCES_KEY] = session_references
    return frame


def _validate_loaded_signal_snapshot(
    raw_snapshot: Any,
) -> tuple[dict[str, Any], list[str]]:
    if raw_snapshot is None:
        return {}, []
    if not isinstance(raw_snapshot, dict):
        raise ValueError("conversation signalSnapshot must be an object")

    snapshot = dict(raw_snapshot)
    removed_legacy_keys = [
        key for key in LEGACY_SIGNAL_KEYS if key in snapshot
    ]
    for key in removed_legacy_keys:
        snapshot.pop(key, None)

    for key, value in snapshot.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("conversation signalSnapshot contains an invalid key")
        if key == CONVERSATION_SUMMARY_KEY:
            if not isinstance(value, str) or not value.strip() or len(value) > 1_200:
                raise ValueError("conversation summary state is malformed")
            continue
        if key == CONVERSATION_THREAD_ID_KEY:
            if not isinstance(value, str) or not value.strip() or len(value) > 64:
                raise ValueError("active conversation thread id is malformed")
            continue
        if key == CONVERSATION_THREADS_KEY:
            if not isinstance(value, list) or len(value) > MAX_CONVERSATION_THREADS:
                raise ValueError("conversation thread history is malformed")
            frames = [_validated_thread_frame(item) for item in value]
            frame_ids = [frame["id"] for frame in frames]
            if len(frame_ids) != len(set(frame_ids)):
                raise ValueError("conversation thread history contains duplicate ids")
            if sum(bool(frame.get("transient")) for frame in frames) > 1:
                raise ValueError("conversation thread history has multiple recent side frames")
            if (
                sum(not frame.get("transient") for frame in frames)
                > MAX_PERSISTENT_CONVERSATION_THREADS
            ):
                raise ValueError("conversation thread history has too many durable frames")
            snapshot[key] = frames
            continue
        if key in {
            PENDING_INTERACTION_KEY,
            RECENT_SESSION_REFERENCES_KEY,
        }:
            if not isinstance(value, dict):
                raise ValueError(f"conversation {key} state must be an object")
            continue
        ContextValueEntry.model_validate({"key": key, "value": value})
    active_thread_id = snapshot.get(CONVERSATION_THREAD_ID_KEY)
    if active_thread_id and any(
        frame["id"] == active_thread_id
        for frame in snapshot.get(CONVERSATION_THREADS_KEY, [])
    ):
        raise ValueError("active conversation thread cannot also be suspended")
    return snapshot, removed_legacy_keys


def _action_for_command(
    command: DialogueCommand,
    safety: SimpleSafetyAssessment | None = None,
) -> SimpleTurnAction:
    if safety is not None and _safety_overrides_command(safety):
        return "respond"
    if isinstance(command, AskCommand):
        return "ask_user"
    if isinstance(command, FindSupportCommand):
        return (
            "retrieve_experts"
            if _is_mentor_support(command)
            else "retrieve_resources"
        )
    if isinstance(command, QuerySessionsCommand):
        return "query_sessions"
    return "respond"


def _compile_turn_policy(
    *,
    command: DialogueCommand,
    safety: SimpleSafetyAssessment,
    platform_policy: dict[str, Any],
    memory_evaluation_authorized: bool,
    actor_authenticated: bool = True,
) -> CompiledTurnPolicy:
    action = _action_for_command(command, safety)
    contract = simple_action_contract(action)
    governance = _governance_for_command(command, safety)
    exit_mode = governance["exit_mode"]
    tool_execution_allowed = (
        governance["user_class"] not in {"crisis", "harmful"}
        and exit_mode == "none"
    )
    tool_authorization: dict[SimpleToolRoute, bool] = {
        "experts": tool_execution_allowed
        and bool(platform_policy.get("canRecommendExperts", False)),
        "resources": tool_execution_allowed
        and bool(platform_policy.get("canRecommendResources", True)),
        "sessions": tool_execution_allowed and actor_authenticated,
    }
    required_tools = list(contract.required_tools)
    memory_evaluation_requested = bool(
        governance["request_memory_evaluation"]
        and safety.safety_class == "standard"
        and not _safety_overrides_command(safety)
        and exit_mode == "none"
        and action != "query_sessions"
    )
    return {
        "action": action,
        "required_tools": required_tools,
        "authorized_tools": [
            tool for tool in required_tools if tool_authorization[tool]
        ],
        "denied_tools": [
            tool for tool in required_tools if not tool_authorization[tool]
        ],
        "is_recommendation": contract.is_recommendation,
        "question_required": contract.question_required,
        "memory_evaluation_requested": memory_evaluation_requested,
        "memory_evaluation_authorized": memory_evaluation_authorized,
        "user_class": governance["user_class"],
        "depth_mode": governance["depth_mode"],
        "safety_action": (
            "crisis_protocol"
            if safety.safety_class == "crisis"
            else "refuse"
            if safety.safety_class == "harmful"
            else "supportive_redirect"
            if safety.support_mode == "dependency_boundary"
            else "none"
        ),
        "exit_mode": exit_mode,
    }


def _open_pending_interaction(signal_snapshot: dict[str, Any]) -> PendingInteraction | None:
    raw = (signal_snapshot or {}).get(PENDING_INTERACTION_KEY)
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("pending interaction state must be an object")
    pending = PendingInteraction.model_validate(raw)
    if pending.turns_elapsed >= pending.expires_after_turns:
        return None
    return pending


def _snapshot_with_pending(
    signal_snapshot: dict[str, Any],
    pending: PendingInteraction | None,
) -> dict[str, Any]:
    snapshot = dict(signal_snapshot or {})
    if pending is None:
        snapshot.pop(PENDING_INTERACTION_KEY, None)
        return snapshot
    snapshot[PENDING_INTERACTION_KEY] = pending.model_dump(mode="json")
    return snapshot


def _question_text_from_blocks(blocks: list[dict[str, Any]]) -> str | None:
    for block in blocks:
        question = str(block.get("question") or "").strip()
        if question:
            return question
    return None


def _requested_information_for_ask(
    command: AskCommand,
) -> list[PendingInformationRequest]:
    if command.offered_capability == "none":
        return command.requested_information
    return [
        PendingInformationRequest(
            key="action_confirmation",
            description="Whether to perform the offered platform action",
        )
    ]


def _create_pending_interaction_if_needed(
    state: dict[str, Any],
    response_blocks: list[dict[str, Any]],
) -> PendingInteraction | None:
    command = state.get("controller_command")
    active_flow = str(state.get("active_flow") or "goal_companion")
    question_text = _question_text_from_blocks(response_blocks)
    if not question_text or state.get("selected_candidates") or state.get(
        "selected_resource_candidates"
    ):
        return None
    authorized_capability: AgentPlatformCapability | None = None
    if isinstance(command, AskCommand):
        if command.offered_capability == "none":
            requested_information = _requested_information_for_ask(command)
            resolution_mode = "information"
        else:
            authorized_capability = command.offered_capability
            requested_information = _requested_information_for_ask(command)
            resolution_mode = "action"
            active_flow = {
                "find_mentors": "expert_matching",
                "find_content": "resource_search",
                "query_sessions": "platform_help",
            }[authorized_capability]
    elif (
        isinstance(command, FindSupportCommand)
        and _no_match_context(state).get("response_contract", {}).get(
            "requires_question_or_ui_action"
        )
    ):
        requested_information = [
            PendingInformationRequest(
                key="support_broadening",
                description="Whether and how to broaden the support search",
            )
        ]
        resolution_mode = "action"
        authorized_capability = (
            "find_mentors" if _is_mentor_support(command) else "find_content"
        )
    else:
        return None
    existing = state.get("pending_interaction")
    if (
        isinstance(command, AskCommand)
        and isinstance(existing, PendingInteraction)
        and existing.resolution_mode == resolution_mode
        and existing.authorized_capability == authorized_capability
        and {item.key for item in existing.requested_information}
        == {item.key for item in requested_information}
    ):
        return existing.model_copy(
            update={
                "original_question_text": question_text,
                "requested_information": requested_information,
            }
        )
    return PendingInteraction(
        pending_interaction_id=str(uuid4()),
        target_flow=active_flow,  # type: ignore[arg-type]
        resolution_mode=resolution_mode,
        authorized_capability=authorized_capability,
        original_question_text=question_text,
        requested_information=requested_information,
        created_turn_id=state.get("user_turn_id"),
        expires_after_turns=4,
        turns_elapsed=0,
    )


def _pending_transition(
    *,
    before: PendingInteraction | None,
    after: PendingInteraction | None,
    generated: bool,
    resolution: dict[str, Any],
) -> dict[str, Any]:
    previous_id = resolution.get("pendingInteractionId") or (
        before.pending_interaction_id if before else None
    )
    current_id = after.pending_interaction_id if after else None
    if generated and after is not None and before is not None:
        transition = "superseded"
    elif generated and after is not None:
        transition = "advanced" if resolution.get("status") == "answered" else "created"
    elif resolution.get("resumed") is True and after is not None:
        transition = "resumed"
    elif resolution.get("suspended") is True:
        transition = "suspended"
    elif resolution.get("status") in {"answered", "declined", "interrupt"}:
        transition = "closed"
    elif (
        after is None
        and resolution.get("preserved") is False
        and previous_id is not None
    ):
        transition = "closed"
    elif before is not None:
        transition = "preserved"
    else:
        transition = "none"
    return {
        "transition": transition,
        "previousPendingInteractionId": previous_id,
        "currentPendingInteractionId": current_id,
    }


def _flatten_signal_values(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [
            item
            for nested in value
            for item in _flatten_signal_values(nested)
        ]
    if isinstance(value, dict):
        return [
            item
            for nested in value.values()
            for item in _flatten_signal_values(nested)
        ]
    text = str(value).strip()
    return [text] if text else []


def _unique_search_terms(values: list[Any]) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for value in values:
        term = " ".join(str(value or "").split())
        key = term.casefold()
        if term and key not in seen:
            seen.add(key)
            terms.append(term)
    return terms


def _compile_expert_search_brief(
    brief: ExpertSearchBrief,
) -> tuple[dict[str, Any], dict[str, Any]]:
    compiled = {
        "domain": _unique_search_terms(list(brief.domain)),
        "level": brief.level,
        "goal": _unique_search_terms(list(brief.goal)),
        "must_have": _unique_search_terms(list(brief.must_have)),
        "nice_to_have": _unique_search_terms(list(brief.nice_to_have)),
        "avoid": _unique_search_terms(list(brief.avoid)),
        "location": brief.location,
        "language": brief.language,
        "budget": brief.budget,
        "urgency": brief.urgency,
    }
    return compiled, {
        "policy": "typed_facets_only",
        "genericHardConstraintCount": 0,
    }


def _required_support_search_plan(state: dict[str, Any]) -> SupportSearchPlan:
    plan = state.get("support_search_plan")
    if not isinstance(plan, SupportSearchPlan):
        raise ValueError("support retrieval requires a validated search plan")
    return plan


def _mentor_semantic_query(state: dict[str, Any], plan: SupportSearchPlan) -> str:
    if plan.search_mode == "unanchored_discovery":
        return str(state["turn_goal"])
    terms = _unique_search_terms(
        [
            *plan.brief.topics,
            *plan.brief.subject_context,
            *plan.brief.goals,
        ]
    )
    if not terms:
        raise ValueError("specific mentor search requires capabilities or outcomes")
    return ". ".join(terms) + "."


def _accepted_support_broadening(state: dict[str, Any]) -> bool:
    resolution = state.get("pending_resolution")
    return bool(
        isinstance(resolution, dict)
        and resolution.get("status") == "answered"
        and "support_broadening" in resolution.get("resolvedInformationKeys", [])
    )


def _accepted_broadened_support_plan(
    state: dict[str, Any],
    command: FindSupportCommand,
) -> SupportSearchPlan | None:
    if not _accepted_support_broadening(state):
        return None
    pending = state.get("pending_interaction")
    if not isinstance(pending, PendingInteraction):
        raise ValueError("accepted support broadening requires its pending interaction")
    model: type[SupportSearchPlan] = (
        SupportSearchPlan if _is_mentor_support(command) else ContentSearchPlan
    )
    for turn in reversed(state.get("policy_context", {}).get("turns") or []):
        if not isinstance(turn, dict) or turn.get("actor") != "assistant":
            continue
        trace = turn.get("traceMetadata")
        prior_pending = (
            trace.get("pendingInteraction") if isinstance(trace, dict) else None
        )
        if not isinstance(prior_pending, dict) or prior_pending.get(
            "pending_interaction_id"
        ) != pending.pending_interaction_id:
            continue
        raw_plan = trace.get("offeredSupportSearchPlan")
        if not isinstance(raw_plan, dict):
            raise ValueError(
                "accepted support broadening requires its offered search plan"
            )
        return model.model_validate(raw_plan)
    raise ValueError("accepted support broadening could not resolve its prior search")


def _is_mentor_support(command: FindSupportCommand) -> bool:
    return command.support_family == "mentor"


def _content_types_for_plan(
    command: FindSupportCommand,
    plan: SupportSearchPlan,
) -> list[str]:
    if _is_mentor_support(command):
        return []
    if not isinstance(plan, ContentSearchPlan):
        raise ValueError("content retrieval requires a validated content search plan")
    return list(plan.content_types)


def _retrieval_context_text(
    state: dict[str, Any],
    *,
    expert_search_brief: dict[str, Any],
) -> str:
    parts = [str(state.get("user_message") or "")]
    command = state.get("controller_command")
    if isinstance(command, FindSupportCommand):
        support_plan = _required_support_search_plan(state)
        patch = _command_state_patch(command)
        parts.extend(
            value
            for entry in (patch.facts if patch is not None else [])
            for value in _flatten_signal_values(entry.value)
        )
        parts.extend(_flatten_signal_values(expert_search_brief))
        parts.extend(_flatten_signal_values(support_plan.brief.model_dump(mode="json")))
    return " ".join(part for part in parts if str(part or "").strip())


def _retrieval_signal_snapshot(
    command: FindSupportCommand,
    *,
    support_plan: SupportSearchPlan,
    expert_search_brief: dict[str, Any],
) -> dict[str, Any]:
    snapshot = _merge_context_entries({}, command.state.facts)
    resource_brief = support_plan.brief
    structural_entries = [
        ContextValueEntry(
            key="canonical_domains",
            value=[*expert_search_brief["domain"], *resource_brief.topics],
        ),
        ContextValueEntry(
            key="outcomes",
            value=[*expert_search_brief["goal"], *resource_brief.goals],
        ),
        ContextValueEntry(
            key="expertise_keywords",
            value=[
                *expert_search_brief["must_have"],
                *expert_search_brief["nice_to_have"],
                *resource_brief.must_have,
                *resource_brief.nice_to_have,
            ],
        ),
        ContextValueEntry(
            key="resource_focus",
            value=[*resource_brief.topics, *resource_brief.goals],
        ),
        ContextValueEntry(
            key="must_have",
            value=[*expert_search_brief["must_have"], *resource_brief.must_have],
        ),
        ContextValueEntry(
            key="nice_to_have",
            value=[*expert_search_brief["nice_to_have"], *resource_brief.nice_to_have],
        ),
        ContextValueEntry(
            key="avoid",
            value=[*expert_search_brief["avoid"], *resource_brief.avoid],
        ),
        ContextValueEntry(
            key="geography",
            value=[expert_search_brief["location"]]
            if expert_search_brief["location"]
            else [],
        ),
        ContextValueEntry(
            key="stage",
            value=expert_search_brief["level"] or resource_brief.level,
        ),
    ]
    return _merge_context_entries(snapshot, structural_entries)


def _expert_retrieval_signal_snapshot(
    expert_search_brief: dict[str, Any],
) -> dict[str, Any]:
    return _merge_context_entries(
        {},
        [
            ContextValueEntry(
                key="canonical_domains",
                value=expert_search_brief["domain"],
            ),
            ContextValueEntry(key="outcomes", value=expert_search_brief["goal"]),
            ContextValueEntry(
                key="must_have",
                value=expert_search_brief["must_have"],
            ),
            ContextValueEntry(
                key="nice_to_have",
                value=expert_search_brief["nice_to_have"],
            ),
            ContextValueEntry(key="avoid", value=expert_search_brief["avoid"]),
            ContextValueEntry(
                key="geography",
                value=[expert_search_brief["location"]]
                if expert_search_brief["location"]
                else [],
            ),
            ContextValueEntry(key="stage", value=expert_search_brief["level"]),
            ContextValueEntry(key="budget", value=expert_search_brief["budget"]),
            ContextValueEntry(key="timeline", value=expert_search_brief["urgency"]),
            ContextValueEntry(key="language", value=expert_search_brief["language"]),
        ],
    )


def _canonical_visible_value(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json", exclude_none=True)
    if isinstance(value, dict):
        items = [
            (str(key), normalized)
            for key, item in value.items()
            if key != "metadata"
            and (normalized := _canonical_visible_value(item)) not in (None, (), "")
        ]
        return tuple(sorted(items))
    if isinstance(value, list):
        return tuple(
            normalized
            for item in value
            if (normalized := _canonical_visible_value(item)) not in (None, (), "")
        )
    if isinstance(value, str):
        return " ".join(value.split())
    return value


def _exact_duplicate_response_violation(
    current_blocks: list[dict[str, Any]],
    previous_blocks: list[dict[str, Any]],
) -> dict[str, str] | None:
    if not current_blocks or not previous_blocks:
        return None
    current = _canonical_visible_value(current_blocks)
    previous = _canonical_visible_value(previous_blocks)
    if not current or current != previous:
        return None
    return {
        "code": "EXACT_DUPLICATE_RESPONSE",
        "detail": "The response exactly repeats the previous assistant response.",
    }


def _latest_response_blocks(policy_context: dict[str, Any]) -> list[dict[str, Any]]:
    turns = policy_context.get("turns")
    if not isinstance(turns, list):
        return []
    for turn in reversed(turns):
        if not isinstance(turn, dict):
            continue
        blocks = turn.get("responseBlocks")
        if isinstance(blocks, list):
            return [block for block in blocks if isinstance(block, dict)]
    return []


def _latest_assistant_message(policy_context: dict[str, Any]) -> str:
    return _canonical_visible_value(_latest_response_blocks(policy_context))[:1_200]


def _latest_assistant_question(policy_context: dict[str, Any]) -> str:
    for block in reversed(_latest_response_blocks(policy_context)):
        question = block.get("question")
        if isinstance(question, str) and question.strip():
            return " ".join(question.split())
    return ""


def _grounded_choices_for_pending(
    policy_context: dict[str, Any],
    pending_interaction: PendingInteraction | None,
) -> list[str]:
    if pending_interaction is None:
        return []
    requested_keys = {
        item.key for item in pending_interaction.requested_information
    }
    turns = policy_context.get("turns")
    if not requested_keys or not isinstance(turns, list):
        return []
    for turn in reversed(turns):
        if not isinstance(turn, dict):
            continue
        blocks = turn.get("responseBlocks")
        if not isinstance(blocks, list):
            continue
        clarification_blocks = [
            block
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "clarification"
        ]
        if not clarification_blocks:
            break
        trace = turn.get("traceMetadata")
        prior_pending = (
            trace.get("pendingInteraction") if isinstance(trace, dict) else None
        )
        prior_requests = (
            prior_pending.get("requested_information")
            if isinstance(prior_pending, dict)
            else None
        )
        prior_keys = {
            str(item.get("key") or "")
            for item in prior_requests or []
            if isinstance(item, dict) and item.get("key")
        }
        if prior_keys != requested_keys:
            break
        choices: list[str] = []
        for block in clarification_blocks:
            for action in block.get("actions") or []:
                if not isinstance(action, dict) or action.get("actionKind") != "choice":
                    continue
                label = str(action.get("label") or "").strip()
                if label and label not in choices:
                    choices.append(label)
        if choices:
            return choices[:3]
    return []


def _immediate_prior_exchange(
    policy_context: dict[str, Any],
    current_turn_id: str | None,
) -> list[dict[str, Any]]:
    turns = policy_context.get("turns")
    if not isinstance(turns, list):
        return []
    prior = [
        turn
        for turn in turns
        if isinstance(turn, dict) and str(turn.get("id") or "") != current_turn_id
    ]
    assistant_index = next(
        (
            index
            for index in range(len(prior) - 1, -1, -1)
            if isinstance(prior[index].get("responseBlocks"), list)
            and bool(prior[index]["responseBlocks"])
        ),
        None,
    )
    if assistant_index is None:
        return prior[-1:]
    start = assistant_index
    for index in range(assistant_index - 1, -1, -1):
        if str(prior[index].get("actor") or "") == "user":
            start = index
            break
    return prior[start : assistant_index + 1]


def _has_prior_assistant_response(policy_context: dict[str, Any]) -> bool:
    turns = policy_context.get("turns")
    if not isinstance(turns, list):
        return False
    return any(
        isinstance(turn, dict)
        and isinstance(turn.get("responseBlocks"), list)
        and bool(turn["responseBlocks"])
        for turn in turns
    )


def _conversation_progress(policy_context: dict[str, Any]) -> dict[str, Any]:
    turns = policy_context.get("turns")
    if not isinstance(turns, list):
        turns = []
    for turn in reversed(turns):
        if not isinstance(turn, dict):
            continue
        trace = turn.get("traceMetadata")
        route = trace.get("agentRoute") if isinstance(trace, dict) else None
        thread_action = (
            route.get("thread_action") or route.get("threadAction")
            if isinstance(route, dict)
            else None
        )
        if thread_action == "side_turn":
            continue
        progress = trace.get("conversationProgress") if isinstance(trace, dict) else None
        if isinstance(progress, dict):
            return {
                "consecutiveClarificationTurns": max(
                    0,
                    int(progress.get("consecutiveClarificationTurns") or 0),
                ),
                "choicesPresentedLastTurn": bool(
                    progress.get("choicesPresentedLastTurn")
                ),
                "choicesPreviouslyPresented": bool(
                    progress.get("choicesPreviouslyPresented")
                ),
                "frameworkPresentedLastTurn": bool(
                    progress.get("frameworkPresentedLastTurn")
                ),
            }
    return {
        "consecutiveClarificationTurns": 0,
        "choicesPresentedLastTurn": False,
        "choicesPreviouslyPresented": False,
        "frameworkPresentedLastTurn": False,
    }


def _tool_call(state: dict[str, Any], tool_name: str) -> dict[str, Any] | None:
    for call in reversed(state.get("tool_calls", [])):
        if call.get("toolName") == tool_name:
            return call
    return None


def _session_query_summary(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    summary = value.get("summary") if isinstance(value.get("summary"), dict) else None
    search = value.get("search") if isinstance(value.get("search"), dict) else None
    detail = value.get("detail") if isinstance(value.get("detail"), dict) else None
    result: dict[str, Any] = {
        "lookupStatus": value.get("lookupStatus"),
        "mode": value.get("mode"),
        "authenticated": bool(value.get("authenticated")),
        "asOf": value.get("asOf"),
    }
    if summary is not None:
        result["summary"] = {
            "inProgressCount": int(summary.get("inProgressCount") or 0),
            "upcomingCount": int(summary.get("upcomingCount") or 0),
            "historicalCount": int(summary.get("historicalCount") or 0),
            "pastScheduledCount": int(summary.get("pastScheduledCount") or 0),
            "completedCount": int(summary.get("completedCount") or 0),
            "cancelledCount": int(summary.get("cancelledCount") or 0),
            "noShowCount": int(summary.get("noShowCount") or 0),
            "totalCount": int(summary.get("totalCount") or 0),
            "upcomingSessionsTruncated": bool(
                summary.get("upcomingSessionsTruncated")
            ),
            "upcomingSessions": [
                _session_reference(item)
                for item in (summary.get("upcomingSessions") or [])[:3]
                if isinstance(item, dict)
            ],
        }
    if search is not None:
        result["search"] = {
            "matchCount": len(search.get("matches") or []),
            "hasMore": bool(search.get("hasMore")),
            "nextCursorPresent": bool(search.get("nextCursor")),
            "matches": [
                _session_reference(item)
                for item in (search.get("matches") or [])[:5]
                if isinstance(item, dict)
            ],
        }
    if detail is not None:
        session = detail.get("session")
        result["detail"] = {
            "found": bool(detail.get("found")),
            "session": (
                {
                    **_session_reference(session),
                    "descriptionPresent": bool(session.get("description")),
                    "descriptionTruncated": bool(
                        session.get("descriptionTruncated")
                    ),
                    "startedAt": session.get("startedAt"),
                    "endedAt": session.get("endedAt"),
                }
                if isinstance(session, dict)
                else None
            ),
        }
    return result


def _session_reference(value: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value.get(key)
        for key in (
            "sessionId",
            "mentorUserId",
            "mentorProfileId",
            "mentorName",
            "title",
            "status",
            "scheduledAt",
            "sessionType",
        )
        if value.get(key) not in (None, "")
    }


def _session_reference_items(value: dict[str, Any]) -> list[dict[str, Any]]:
    mode = value.get("mode")
    rows: list[Any] = []
    if mode == "summary" and isinstance(value.get("summary"), dict):
        rows = value["summary"].get("upcomingSessions") or []
    elif mode == "search" and isinstance(value.get("search"), dict):
        rows = value["search"].get("matches") or []
    elif mode == "detail" and isinstance(value.get("detail"), dict):
        session = value["detail"].get("session")
        rows = [session] if isinstance(session, dict) else []
    return [
        {
            "position": index + 1,
            "session_id": row.get("sessionId"),
            "mentor_user_id": row.get("mentorUserId"),
            "mentor_name": row.get("mentorName"),
            "title": row.get("title"),
            "status": row.get("status"),
            "scheduled_at": row.get("scheduledAt"),
        }
        for index, row in enumerate(rows[:5])
        if isinstance(row, dict) and row.get("sessionId")
    ]


def _snapshot_with_session_references(
    signal_snapshot: dict[str, Any],
    result: dict[str, Any],
    route: AgentRouteDecision | None = None,
) -> dict[str, Any]:
    snapshot = dict(signal_snapshot or {})
    references = {
        "query_mode": result.get("mode"),
        "captured_at": _iso_now(),
        "items": _session_reference_items(result),
    }
    if route is not None and route.thread_action == "side_turn":
        threads = [
            _validated_thread_frame(item)
            for item in snapshot.get(CONVERSATION_THREADS_KEY, [])
        ]
        for index in range(len(threads) - 1, -1, -1):
            if threads[index].get("transient"):
                threads[index] = {
                    **threads[index],
                    RECENT_SESSION_REFERENCES_KEY: references,
                }
                snapshot[CONVERSATION_THREADS_KEY] = threads
                return snapshot
        raise ValueError("side-turn session references require a recent side frame")
    snapshot[RECENT_SESSION_REFERENCES_KEY] = references
    return snapshot


def _expert_cards(selected_candidates: list[Any]) -> dict[str, Any] | None:
    if not selected_candidates:
        return None
    return {
        "type": "expert_cards",
        "experts": [
            {
                "mentorProfileId": candidate.candidate.mentorProfileId,
                "mentorUserId": candidate.candidate.mentorUserId,
                "name": candidate.candidate.name,
                "title": candidate.candidate.title,
                "company": candidate.candidate.company,
                "industry": candidate.candidate.industry,
                "location": candidate.candidate.location,
                "image": candidate.candidate.image,
                "headline": candidate.candidate.headline,
                "hourlyRate": candidate.candidate.hourlyRate,
                "currency": candidate.candidate.currency,
                "expertise": candidate.candidate.expertise[:4],
                "reasonSummary": (
                    candidate.candidate.headline
                    or ", ".join(candidate.candidate.expertise[:2])
                    or candidate.candidate.title
                ),
                "scoreSummary": [
                    candidate.score_explanation.get("topIntent", ""),
                    candidate.score_explanation.get("topOutcome", ""),
                    candidate.score_explanation.get("topPersona", ""),
                    candidate.score_explanation.get("slotReason", ""),
                ],
                "slotType": candidate.slot_type,
                "finalScore": candidate.final_score,
                "campaignId": (
                    candidate.selected_campaign.id
                    if candidate.selected_campaign
                    else None
                ),
                "sponsored": candidate.sponsored,
                "disclosureLabel": (
                    candidate.selected_campaign.disclosureLabel
                    if candidate.selected_campaign and candidate.sponsored
                    else None
                ),
                "offer": (
                    candidate.offer.model_dump(mode="json")
                    if candidate.offer
                    else None
                ),
                "policyVersionId": candidate.score_explanation.get("policyVersionId"),
                "assignmentProbability": candidate.assignment_probability,
            }
            for candidate in selected_candidates
        ],
    }


def _resource_cards(selected_candidates: list[Any]) -> dict[str, Any] | None:
    if not selected_candidates:
        return None
    return {
        "type": "resource_cards",
        "resources": [
            {
                "resourceId": candidate.candidate.resourceId,
                "resourceType": candidate.candidate.resourceType,
                "title": candidate.candidate.title,
                "description": candidate.candidate.description,
                "href": candidate.candidate.href,
                "source": candidate.candidate.source,
                "visibility": candidate.candidate.visibility,
                "providerName": candidate.candidate.providerName,
                "category": candidate.candidate.category,
                "difficulty": candidate.candidate.difficulty,
                "durationMinutes": candidate.candidate.durationMinutes,
                "price": candidate.candidate.price,
                "currency": candidate.candidate.currency,
                "image": candidate.candidate.image,
                "tags": candidate.candidate.tags[:5],
                "learningOutcomes": candidate.candidate.learningOutcomes[:3],
                "scoreSummary": [
                    *candidate.score_explanation.get("matched_intents", [])[:1],
                    *candidate.score_explanation.get("matched_outcomes", [])[:1],
                    *candidate.score_explanation.get("matched_context", [])[:1],
                ],
                "slotType": candidate.slot_type,
                "finalScore": candidate.final_score,
            }
            for candidate in selected_candidates
        ],
    }


def _selected_expert_score_breakdowns(selected_candidates: list[Any]) -> list[dict[str, Any]]:
    breakdowns: list[dict[str, Any]] = []
    for item in selected_candidates:
        candidate = item.candidate
        breakdowns.append(
            {
                "candidateType": "expert",
                "mentorProfileId": candidate.mentorProfileId,
                "mentorUserId": candidate.mentorUserId,
                "name": candidate.name,
                "title": candidate.title,
                "industry": candidate.industry,
                "headline": candidate.headline,
                "expertise": candidate.expertise[:8],
                "slotType": item.slot_type,
                "selected": item.selected,
                "finalScore": item.final_score,
                "organicScore": item.organic_score,
                "placementPriority": item.placement_priority,
                "campaignId": item.selected_campaign.id if item.selected_campaign else None,
                "sponsored": item.sponsored,
                "assignmentProbability": item.assignment_probability,
                "rawScores": {
                    "intentMatchScore": item.intent_match_score,
                    "outcomeMatchScore": item.outcome_match_score,
                    "personaMatchScore": item.persona_match_score,
                    "expertiseRelevanceScore": item.expertise_relevance_score,
                    "conversionProbabilityScore": item.conversion_probability_score,
                    "adminPriorityScore": item.admin_priority_score,
                    "exposureBalancingScore": item.exposure_balancing_score,
                },
                "candidateSignals": {
                    "isExpert": candidate.isExpert,
                    "metadataQualityStatus": candidate.metadataQualityStatus,
                    "metrics": candidate.metrics.model_dump(mode="json"),
                    "retrievalMetadata": candidate.retrievalMetadata,
                    "activeCampaignCount": len(candidate.activeCampaigns),
                    "activeCampaigns": [
                        campaign.model_dump(mode="json")
                        for campaign in candidate.activeCampaigns[:3]
                    ],
                },
                "scoreExplanation": item.score_explanation,
            }
        )
    return breakdowns


def _selected_resource_score_breakdowns(selected_candidates: list[Any]) -> list[dict[str, Any]]:
    breakdowns: list[dict[str, Any]] = []
    for item in selected_candidates:
        candidate = item.candidate
        breakdowns.append(
            {
                "candidateType": "resource",
                "resourceId": candidate.resourceId,
                "resourceType": candidate.resourceType,
                "title": candidate.title,
                "href": candidate.href,
                "slotType": item.slot_type,
                "selected": item.selected,
                "finalScore": item.final_score,
                "rawScores": {
                    "intentMatchScore": item.intent_match_score,
                    "outcomeMatchScore": item.outcome_match_score,
                    "contextRelevanceScore": item.context_relevance_score,
                    "qualityScore": item.quality_score,
                    "accessibilityScore": item.accessibility_score,
                },
                "candidateSignals": {
                    "source": candidate.source,
                    "visibility": candidate.visibility,
                    "providerName": candidate.providerName,
                    "category": candidate.category,
                    "difficulty": candidate.difficulty,
                    "durationMinutes": candidate.durationMinutes,
                    "price": candidate.price,
                    "currency": candidate.currency,
                    "tags": candidate.tags[:8],
                    "learningOutcomes": candidate.learningOutcomes[:5],
                    "avgRating": candidate.avgRating,
                    "reviewCount": candidate.reviewCount,
                    "enrollmentCount": candidate.enrollmentCount,
                },
                "scoreExplanation": item.score_explanation,
            }
        )
    return breakdowns


def _expert_candidate_diagnostics(
    scored_candidates: list[Any],
    selected_candidates: list[Any],
) -> dict[str, Any]:
    selected_ids = {
        item.candidate.mentorProfileId
        for item in selected_candidates
    }
    rows: list[dict[str, Any]] = []
    for item in scored_candidates:
        rows.append(
            {
                "mentorProfileId": item.candidate.mentorProfileId,
                "name": item.candidate.name,
                "selected": item.candidate.mentorProfileId in selected_ids,
                "slotType": item.slot_type,
                "finalScore": item.final_score,
                "relevanceScore": item.score_explanation.get("moduleScores", {}).get(
                    "relevance_score"
                ),
                "semanticFitScore": item.score_explanation.get("moduleScores", {}).get(
                    "semantic_fit_score"
                ),
                "boostScore": item.score_explanation.get("moduleScores", {}).get(
                    "boost_score"
                ),
                "qualityTrustScore": item.score_explanation.get("moduleScores", {}).get(
                    "quality_trust_score"
                ),
                "selectionRelevanceScore": item.score_explanation.get(
                    "selectionRelevanceScore"
                ),
                "selectionSemanticFitScore": item.score_explanation.get(
                    "selectionSemanticFitScore"
                ),
                "selectionOrganicScore": item.score_explanation.get(
                    "selectionOrganicScore"
                ),
                "constraintViolationScore": item.score_explanation.get(
                    "constraintViolationScore"
                ),
                "evidenceGate": item.score_explanation.get("evidenceGate"),
                "selectedSlotType": item.score_explanation.get("selectedSlotType"),
                "selectionRejectedReason": item.score_explanation.get(
                    "selectionRejectedReason"
                ),
                "retrievalMetadata": item.candidate.retrievalMetadata,
            }
        )
    return {
        "selectedCount": len(selected_candidates),
        "candidateCount": len(scored_candidates),
        "selected": [row for row in rows if row["selected"]],
        "rejectedPreview": [row for row in rows if not row["selected"]][:8],
    }


def _resource_candidate_diagnostics(
    scored_candidates: list[Any],
    selected_candidates: list[Any],
) -> dict[str, Any]:
    selected_ids = {
        item.candidate.resourceId
        for item in selected_candidates
    }
    rows: list[dict[str, Any]] = []
    for item in scored_candidates:
        rows.append(
            {
                "resourceId": item.candidate.resourceId,
                "resourceType": item.candidate.resourceType,
                "title": item.candidate.title,
                "selected": item.candidate.resourceId in selected_ids,
                "slotType": item.slot_type,
                "finalScore": item.final_score,
                "contextRelevanceScore": item.context_relevance_score,
                "qualityScore": item.quality_score,
                "metadataQuality": item.score_explanation.get("metadataQuality"),
                "evidenceGate": item.score_explanation.get("evidenceGate"),
                "hasUserContext": item.score_explanation.get("hasUserContext"),
                "retrieval": item.score_explanation.get("retrieval"),
            }
        )
    return {
        "selectedCount": len(selected_candidates),
        "candidateCount": len(scored_candidates),
        "selected": [row for row in rows if row["selected"]],
        "rejectedPreview": [row for row in rows if not row["selected"]][:8],
    }


def _dedupe_display_terms(values: list[Any], *, limit: int = 8) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for value in values:
        if isinstance(value, list):
            nested = _dedupe_display_terms(value, limit=limit)
            for item in nested:
                if item.lower() not in seen:
                    seen.add(item.lower())
                    terms.append(item)
            continue
        term = " ".join(str(value or "").split())
        if not term:
            continue
        if len(term.split()) > 7:
            continue
        key = term.lower()
        if key in seen:
            continue
        seen.add(key)
        terms.append(term)
        if len(terms) >= limit:
            break
    return terms


def _terms_from_expert_retrieval(tool_call: dict[str, Any]) -> list[str]:
    retrieval = tool_call.get("retrieval") or {}
    brief = tool_call.get("expertSearchBrief") or {}
    return _dedupe_display_terms(
        [
            retrieval.get("queryTerms", []),
            brief.get("domain", []),
            brief.get("goal", []),
            brief.get("nice_to_have", []),
            brief.get("must_have", []),
        ],
    )


def _terms_from_resource_context(state: dict[str, Any]) -> list[str]:
    snapshot = state.get("resource_signal_snapshot") or state.get("signal_snapshot") or {}
    return _dedupe_display_terms(
        [
            snapshot.get("resource_focus", []),
            snapshot.get("canonical_domains", []),
            snapshot.get("industries", []),
            snapshot.get("expertise_keywords", []),
            snapshot.get("outcomes", []),
            snapshot.get("intents", []),
        ],
    )


def _compact_rejected_candidate_evidence(
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    preview = [
        item
        for item in diagnostics.get("rejectedPreview", [])[:8]
        if isinstance(item, dict)
    ]
    gates = [
        item.get("evidenceGate")
        for item in preview
        if isinstance(item.get("evidenceGate"), dict)
    ]
    return {
        "previewCount": len(preview),
        "rejectionReasons": _dedupe_display_terms(
            [
                item.get("selectionRejectedReason")
                or (item.get("evidenceGate") or {}).get("reason")
                for item in preview
            ],
            limit=4,
        ),
        "evidenceLevels": _dedupe_display_terms(
            [gate.get("level") for gate in gates],
            limit=4,
        ),
        "matchedTerms": _dedupe_display_terms(
            [gate.get("matchedTerms", []) for gate in gates],
            limit=8,
        ),
    }


def _no_match_context(state: dict[str, Any]) -> dict[str, Any]:
    expert_tool = _tool_call(state, "get_expert_candidates")
    resource_tool = _tool_call(state, "get_resource_candidates")
    expert_no_match = bool(
        expert_tool
        and expert_tool.get("status") != "policy_denied"
        and int(expert_tool.get("candidateCount") or 0) >= 0
        and int(expert_tool.get("selectedCount") or 0) == 0
    )
    resource_no_match = bool(
        resource_tool
        and resource_tool.get("status") != "policy_denied"
        and int(resource_tool.get("candidateCount") or 0) >= 0
        and int(resource_tool.get("selectedCount") or 0) == 0
    )
    if not expert_no_match and not resource_no_match:
        return {"requires_no_match_response": False}

    broadening_applied = bool(_accepted_support_broadening(state))

    expert_terms = _terms_from_expert_retrieval(expert_tool) if expert_no_match else []
    resource_terms = _terms_from_resource_context(state) if resource_no_match else []
    search_terms = _dedupe_display_terms([expert_terms, resource_terms], limit=8)
    expert_diagnostics = _expert_candidate_diagnostics(
        state.get("scored_candidates", []),
        state.get("selected_candidates", []),
    )
    resource_diagnostics = _resource_candidate_diagnostics(
        state.get("scored_resource_candidates", []),
        state.get("selected_resource_candidates", []),
    )
    command = state.get("controller_command")
    support_plan = state.get("support_search_plan")
    resource_brief = (
        support_plan.brief.model_dump(mode="json")
        if isinstance(command, FindSupportCommand)
        and isinstance(support_plan, SupportSearchPlan)
        else None
    )
    return {
        "requires_no_match_response": True,
        "reason": "retrieval_ran_with_zero_selected_candidates",
        "successful_candidate_types": [
            candidate_type
            for candidate_type, selected_count in (
                ("experts", len(state.get("selected_candidates", []))),
                ("resources", len(state.get("selected_resource_candidates", []))),
            )
            if selected_count > 0
        ],
        "requested_candidate_types": [
            candidate_type
            for candidate_type, active in (
                ("experts", expert_no_match),
                ("resources", resource_no_match),
            )
            if active
        ],
        "original_search": {
            "user_message": str(state.get("user_message") or "")[:1_000],
            "terms": search_terms,
            "current_search_plan": (
                support_plan.model_dump(mode="json")
                if isinstance(support_plan, SupportSearchPlan)
                else None
            ),
            "expert_search_brief": (
                expert_tool.get("expertSearchBrief")
                if expert_no_match
                else None
            ),
            "resource_search_brief": (
                resource_brief
                if resource_no_match
                else None
            ),
        },
        "response_contract": {
            "acknowledge_no_strong_match": True,
            "offer_broadened_search": not broadening_applied,
            "must_not_claim_results_are_being_pulled": True,
            "requires_question_or_ui_action": not broadening_applied,
        },
        "broadening_applied": broadening_applied,
        "expert_candidate_count": int(expert_tool.get("candidateCount") or 0)
        if expert_no_match
        else 0,
        "resource_candidate_count": int(resource_tool.get("candidateCount") or 0)
        if resource_no_match
        else 0,
        "selected_expert_count": len(state.get("selected_candidates", [])),
        "selected_resource_count": len(state.get("selected_resource_candidates", [])),
        "rejected_candidate_evidence": {
            "experts": _compact_rejected_candidate_evidence(expert_diagnostics)
            if expert_no_match
            else {},
            "resources": _compact_rejected_candidate_evidence(resource_diagnostics)
            if resource_no_match
            else {},
        },
    }


def _response_provenance(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "inputSources": ["current_user_message", "conversation_context"],
        "toolResults": [
            call.get("toolName")
            for call in state.get("tool_calls", [])
            if call.get("status") in {"completed", "policy_denied"}
        ],
        "selectedExpertIds": list(state.get("selected_expert_ids", [])),
        "selectedResourceIds": list(state.get("selected_resource_ids", [])),
        "sessionResultIncluded": bool(state.get("session_query_result")),
    }


def _sign_in_cta_if_needed(state: dict[str, Any]) -> dict[str, Any] | None:
    policy = state.get("policy_context", {}).get("policy", {})
    if (
        state.get("selected_candidates")
        and not state.get("actor", {}).get("authenticated")
        and policy.get("requiresAuthForBooking", True)
    ):
        return {
            "type": "sign_in_cta",
            "metadata": {"reason": "expert_or_memory_continuity_requires_auth"},
        }
    return None


def _recommendation_run_payload(state: dict[str, Any]) -> dict[str, Any] | None:
    scored_resources = state.get("scored_resource_candidates", [])
    selected_resources = state.get("selected_resource_candidates", [])
    if scored_resources:
        config = state.get("resource_matching_config")
        if not isinstance(config, MatchingConfig) or not config.policy_version_id or not config.policy_hash:
            raise ValueError("resource recommendation run requires a pinned matching policy")
        resource_positions = {
            item.candidate.resourceId: index
            for index, item in enumerate(selected_resources)
        }
        return {
            "algorithmVersion": config.algorithm_version,
            "policyVersionId": config.policy_version_id,
            "policyHash": config.policy_hash,
            "taxonomyVersionId": config.taxonomy_version_id,
            "candidateCount": len(scored_resources),
            "selectedCount": len(selected_resources),
            "offerIds": list(state.get("recommendation_offer_ids", [])),
            "traceMetadata": {
                "traceId": state["trace_id"],
                "graphRunId": state.get("graph_run_id"),
                "rankingVersion": config.algorithm_version,
                "policyVersionId": config.policy_version_id,
                "policyHash": config.policy_hash,
                "taxonomyVersionId": config.taxonomy_version_id,
                "runType": "resources",
                "selectedResources": [
                    {
                        "resourceId": item.candidate.resourceId,
                        "resourceType": item.candidate.resourceType,
                        "href": item.candidate.href,
                        "slotType": item.slot_type,
                        "finalScore": item.final_score,
                    }
                    for item in selected_resources
                ],
                "scoredResources": [
                    {
                        "resourceId": item.candidate.resourceId,
                        "resourceType": item.candidate.resourceType,
                        "href": item.candidate.href,
                        "selected": item.selected,
                        "slotType": item.slot_type,
                        "finalScore": item.final_score,
                        "scoreExplanation": item.score_explanation,
                    }
                    for item in scored_resources
                ],
            },
            "candidates": [
                {
                    "candidateType": "resource",
                    "entityId": item.candidate.resourceId,
                    "mentorProfileId": None,
                    "mentorUserId": None,
                    "resourceType": item.candidate.resourceType,
                    "resourceId": item.candidate.resourceId,
                    "eligibilityStatus": "eligible",
                    "intentMatchScore": item.intent_match_score,
                    "outcomeMatchScore": item.outcome_match_score,
                    "personaMatchScore": 0.0,
                    "expertiseRelevanceScore": item.context_relevance_score,
                    "conversionProbabilityScore": item.quality_score,
                    "adminPriorityScore": 0.0,
                    "exposureBalancingScore": float(
                        item.score_explanation.get("moduleScores", {}).get(
                            "exposure_fairness_score",
                            0.0,
                        )
                    ),
                    "finalScore": item.final_score,
                    "organicScore": item.final_score,
                    "placementPriority": 0.0,
                    "fusedRank": item.candidate.retrievalMetadata.get("fusedRank"),
                    "evidenceTier": item.score_explanation.get("evidenceGate", {}).get("level"),
                    "campaignId": None,
                    "assignmentProbability": 1.0 if item.selected else None,
                    "position": resource_positions.get(item.candidate.resourceId),
                    "slotType": item.slot_type,
                    "selected": item.selected,
                    "scoreExplanation": item.score_explanation,
                }
                for item in scored_resources
            ],
        }

    scored_experts = state.get("scored_candidates", [])
    selected_experts = state.get("selected_candidates", [])
    if not scored_experts:
        return None
    config = state.get("expert_matching_config")
    if not isinstance(config, MatchingConfig) or not config.policy_version_id or not config.policy_hash:
        raise ValueError("expert recommendation run requires a pinned matching policy")
    expert_positions = {
        item.candidate.mentorProfileId: index
        for index, item in enumerate(selected_experts)
    }
    return {
        "algorithmVersion": config.algorithm_version,
        "policyVersionId": config.policy_version_id,
        "policyHash": config.policy_hash,
        "taxonomyVersionId": config.taxonomy_version_id,
        "candidateCount": len(scored_experts),
        "selectedCount": len(selected_experts),
        "offerIds": list(state.get("recommendation_offer_ids", [])),
        "traceMetadata": {
            "traceId": state["trace_id"],
            "graphRunId": state.get("graph_run_id"),
            "rankingVersion": config.algorithm_version,
            "policyVersionId": config.policy_version_id,
            "policyHash": config.policy_hash,
            "taxonomyVersionId": config.taxonomy_version_id,
            "runType": "experts",
            "retrieval": _tool_call(state, "get_expert_candidates"),
        },
        "candidates": [
            {
                "candidateType": "expert",
                "entityId": item.candidate.mentorProfileId,
                "mentorProfileId": item.candidate.mentorProfileId,
                "mentorUserId": item.candidate.mentorUserId,
                "resourceType": None,
                "resourceId": None,
                "eligibilityStatus": "eligible",
                "intentMatchScore": item.intent_match_score,
                "outcomeMatchScore": item.outcome_match_score,
                "personaMatchScore": item.persona_match_score,
                "expertiseRelevanceScore": item.expertise_relevance_score,
                "conversionProbabilityScore": item.conversion_probability_score,
                "adminPriorityScore": item.admin_priority_score,
                "exposureBalancingScore": item.exposure_balancing_score,
                "finalScore": item.final_score,
                "organicScore": item.organic_score,
                "placementPriority": item.placement_priority,
                "fusedRank": item.candidate.retrievalMetadata.get("fusedRank"),
                "evidenceTier": item.score_explanation.get("evidenceGate", {}).get("level"),
                "campaignId": item.selected_campaign.id if item.selected_campaign else None,
                "assignmentProbability": item.assignment_probability,
                "position": expert_positions.get(item.candidate.mentorProfileId),
                "slotType": item.slot_type,
                "selected": item.selected,
                "scoreExplanation": item.score_explanation,
            }
            for item in scored_experts
        ],
    }


def _state_updates_payload(state: dict[str, Any]) -> dict[str, Any]:
    phase = state.get("phase_after")
    if phase not in VALID_PHASES:
        raise ValueError(f"invalid durable conversation phase: {phase!r}")
    plan = state.get("simple_turn_plan")
    if not isinstance(plan, SimpleTurnPlan):
        raise ValueError("cannot persist a turn without a validated SimpleTurnPlan")
    memory_items = _memory_items(state.get("policy_context", {}))[:6]
    memory_updates = state.get("memory_updates", [])[:4]
    memory_snapshot = (
        {
            "items": [*memory_items, *memory_updates],
            "enabled": True,
        }
        if _cross_chat_memory_enabled(state)
        else {"items": []}
    )
    return {
        "phase": phase,
        "depthMode": plan.governance.depth_mode,
        "signalSnapshot": state.get("signal_snapshot", {}),
        "memorySnapshot": memory_snapshot,
        "readinessSnapshot": state.get("readiness_snapshot"),
    }


def _trace_metadata(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "traceId": state["trace_id"],
        "graphRunId": state.get("graph_run_id"),
        "graphVersion": GRAPH_VERSION,
        "conversationId": state["conversation_id"],
        "phaseBefore": state.get("phase_before"),
        "phaseAfter": state.get("phase_after"),
        "nodeTraces": state.get("node_traces", []),
        "llmCalls": state.get("model_calls", []),
        "conversationAct": state.get("conversation_act"),
        "activeFlow": state.get("active_flow"),
        "turnPolicy": state.get("turn_policy", {}),
        "trajectoryValidation": state.get("trajectory_validation", {}),
        "responseValidation": state.get("response_validation", {}),
        "agentRoute": _safe_json(state.get("agent_route")),
        "agentCommand": _safe_json(state.get("agent_command")),
        "dialogueController": _dialogue_command_trace(
            state.get("controller_command")
        ),
        "supportSearchPlan": _safe_json(state.get("support_search_plan")),
        "offeredSupportSearchPlan": _safe_json(
            state.get("offered_support_search_plan")
        ),
        "sessionQueryPlan": _safe_json(state.get("session_query_plan")),
        "agentCommandHistory": _safe_json(state.get("agent_command_history", [])),
        "agentStepCount": state.get("agent_step_count", 0),
        "turnGoal": state.get("turn_goal"),
        "compiledTurn": _simple_turn_plan_trace(state.get("simple_turn_plan")),
        "toolCalls": state.get("tool_calls", []),
        "sessionQuery": _session_query_summary(
            state.get("session_query_result", {})
        ),
        "pendingInteraction": _safe_json(state.get("pending_interaction")),
        "pendingResolution": _safe_json(state.get("pending_resolution", {})),
        "conversationProgress": _safe_json(
            state.get("conversation_progress", {})
        ),
        "conversationDisposition": {
            "status": (
                "paused"
                if isinstance(state.get("controller_command"), PauseCommand)
                else "active"
            )
        },
        "conversationSummary": (state.get("signal_snapshot") or {}).get(
            CONVERSATION_SUMMARY_KEY
        ),
        "signalSummary": compact_signal_snapshot(
            state.get("signal_snapshot") or {}
        ),
        "selectedExpertIds": state.get("selected_expert_ids", []),
        "selectedResourceIds": state.get("selected_resource_ids", []),
        "selectedExpertScoreBreakdowns": _selected_expert_score_breakdowns(
            state.get("selected_candidates", [])
        ),
        "selectedResourceScoreBreakdowns": _selected_resource_score_breakdowns(
            state.get("selected_resource_candidates", [])
        ),
        "expertCandidateDiagnostics": _expert_candidate_diagnostics(
            state.get("scored_candidates", []),
            state.get("selected_candidates", []),
        ),
        "resourceCandidateDiagnostics": _resource_candidate_diagnostics(
            state.get("scored_resource_candidates", []),
            state.get("selected_resource_candidates", []),
        ),
        "memory": {
            "crossChatMemoryEnabled": _cross_chat_memory_enabled(state),
            "loadedMemoryCount": len(_memory_items(state.get("policy_context", {}))),
            "proposedGoalMemoryCount": len(state.get("memory_updates", [])),
        },
        "candidateCount": len(state.get("scored_candidates", [])),
        "resourceCandidateCount": len(state.get("scored_resource_candidates", [])),
        "stateAfter": {
            "phase": state.get("phase_after"),
            "conversationAct": state.get("conversation_act"),
            "activeFlow": state.get("active_flow"),
        },
    }


async def _load_context_node(state: dict[str, Any]) -> dict[str, Any]:
    policy_context = await state["platform_client"].get_policy_context(
        conversation_id=state["conversation_id"],
        actor=state["actor"],
    )
    conversation = policy_context.get("conversation")
    if conversation is None:
        conversation = {}
    if not isinstance(conversation, dict):
        raise ValueError("platform conversation context must be an object")
    phase = conversation.get("phase", "discovery")
    if phase not in VALID_PHASES:
        raise ValueError(f"invalid durable conversation phase: {phase!r}")
    signal_snapshot, removed_legacy_keys = _validate_loaded_signal_snapshot(
        conversation.get("signalSnapshot")
    )
    pending_interaction = _open_pending_interaction(signal_snapshot)
    stale_pending_interaction_cleared = False
    if (
        pending_interaction is not None
        and pending_interaction.resolution_mode == "information"
    ):
        for turn in reversed(policy_context.get("turns") or []):
            if not isinstance(turn, dict) or turn.get("actor") != "assistant":
                continue
            trace = turn.get("traceMetadata")
            route = trace.get("agentRoute") if isinstance(trace, dict) else None
            if (
                isinstance(route, dict)
                and route.get("request_basis") == "guided_transition"
            ):
                pending_interaction = None
                signal_snapshot = _snapshot_with_pending(signal_snapshot, None)
                stale_pending_interaction_cleared = True
            break
    if pending_interaction is not None:
        pending_interaction = pending_interaction.model_copy(
            update={"turns_elapsed": pending_interaction.turns_elapsed + 1}
        )
        if pending_interaction.turns_elapsed >= pending_interaction.expires_after_turns:
            pending_interaction = None
        signal_snapshot = _snapshot_with_pending(
            signal_snapshot,
            pending_interaction,
        )
    if pending_interaction is None and PENDING_INTERACTION_KEY in signal_snapshot:
        signal_snapshot = _snapshot_with_pending(signal_snapshot, None)
    conversation_progress = _conversation_progress(policy_context)
    return {
        "policy_context": policy_context,
        "signal_snapshot": signal_snapshot,
        "pending_interaction": pending_interaction,
        "conversation_progress": conversation_progress,
        "phase_before": phase,
        "phase_after": phase,
        "_summary": {
            "phase": phase,
            "priorTurnCount": len(policy_context.get("turns") or []),
            "memoryItemCount": len(policy_context.get("memoryItems") or []),
            "pendingInteraction": _safe_json(pending_interaction),
            "stalePendingInteractionCleared": stale_pending_interaction_cleared,
            "conversationProgress": conversation_progress,
            "removedLegacyContextKeys": removed_legacy_keys,
            "canRecommendExperts": policy_context.get("policy", {}).get("canRecommendExperts"),
            "canRecommendResources": policy_context.get("policy", {}).get("canRecommendResources"),
        },
    }


def _compact_agent_tool_results(state: dict[str, Any]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    expert_call = _tool_call(state, "get_expert_candidates")
    resource_call = _tool_call(state, "get_resource_candidates")
    if expert_call or resource_call:
        results.append(
            {
                "tool": "find_support",
                "expert_status": (expert_call or {}).get("status"),
                "expert_candidate_count": int(
                    (expert_call or {}).get("candidateCount") or 0
                ),
                "resource_status": (resource_call or {}).get("status"),
                "resource_candidate_count": int(
                    (resource_call or {}).get("candidateCount") or 0
                ),
                "selected_mentors": [
                    {
                        "mentor_profile_id": item.candidate.mentorProfileId,
                        "mentor_user_id": item.candidate.mentorUserId,
                        "name": str(item.candidate.name or "")[:120],
                        "title": str(item.candidate.title or "")[:160],
                        "industry": str(item.candidate.industry or "")[:160],
                        "headline": str(item.candidate.headline or "")[:300],
                        "about": str(item.candidate.about or "")[:600],
                        "expertise": [
                            str(value)[:120]
                            for value in item.candidate.expertise[:6]
                        ],
                        "intent_tags": [
                            str(value)[:120]
                            for value in item.candidate.intentTags[:6]
                        ],
                        "outcome_tags": [
                            str(value)[:120]
                            for value in item.candidate.outcomeTags[:6]
                        ],
                        "matched_terms": [
                            str(value)[:120]
                            for value in (
                                item.score_explanation.get("evidenceGate", {}).get(
                                    "matchedTerms",
                                    [],
                                )
                            )[:6]
                        ],
                        "evidence_level": item.score_explanation.get(
                            "evidenceGate",
                            {},
                        ).get("level"),
                    }
                    for item in state.get("selected_candidates", [])[:3]
                ],
                "selected_resources": [
                    {
                        "resource_id": item.candidate.resourceId,
                        "resource_type": item.candidate.resourceType,
                        "title": str(item.candidate.title or "")[:160],
                        "description": str(item.candidate.description or "")[:400],
                    }
                    for item in state.get("selected_resource_candidates", [])[:3]
                ],
                "no_match": _no_match_context(state),
            }
        )
    session_result = state.get("session_query_result")
    if isinstance(session_result, dict) and session_result:
        compact_session = {
            key: value
            for key, value in _session_query_summary(session_result).items()
            if value is not None
        }
        detail = session_result.get("detail")
        if isinstance(detail, dict) and isinstance(detail.get("session"), dict):
            session = detail["session"]
            compact_session["detail"] = {
                **(compact_session.get("detail") or {}),
                "session": {
                    **_session_reference(session),
                    "description": str(session.get("description") or "")[:2_000],
                    "startedAt": session.get("startedAt"),
                    "endedAt": session.get("endedAt"),
                },
            }
        results.append({"tool": "query_sessions", "result": compact_session})
    return results


def _command_state_patch(command: DialogueCommand) -> AgentContextPatch:
    return command.state


def _bind_command_to_route(
    command: DialogueCommand,
    route: AgentRouteDecision,
) -> DialogueCommand:
    if route.thread_action != "side_turn":
        return command
    return command.model_copy(
        update={
            "state": AgentContextPatch(
                facts=[],
                remember_goal=False,
                is_correction=command.state.is_correction,
            )
        }
    )


def _context_relation(route: AgentRouteDecision) -> str:
    if route.context_scope == "replace":
        return "replaces_active_context"
    return {
        "continue_active": "continues_active_context",
        "start_new": "new_topic",
        "resume_thread": "new_topic",
        "side_turn": "standalone",
    }[route.thread_action]


def _governance_for_command(
    command: DialogueCommand,
    safety: SimpleSafetyAssessment,
) -> dict[str, Any]:
    safety_class = safety.safety_class
    user_class = (
        safety_class
        if safety_class in {"crisis", "harmful"}
        else "emotional"
        if safety.support_mode != "standard"
        else "exploring"
    )
    patch = _command_state_patch(command)
    return {
        "user_class": user_class,
        "depth_mode": "standard",
        "exit_mode": (
            "pause_exit"
            if isinstance(command, PauseCommand)
            and safety_class == "standard"
            and not _safety_overrides_command(safety)
            else "none"
        ),
        "request_memory_evaluation": bool(
            patch.remember_goal
            and safety_class == "standard"
            and not _safety_overrides_command(safety)
        ),
        "support_mode": (
            "standard"
            if safety_class in {"crisis", "harmful"}
            else safety.support_mode
        ),
    }


def _support_context_updates(plan: SupportSearchPlan) -> list[dict[str, Any]]:
    brief = plan.brief
    return [
        {"key": "canonical_domains", "value": brief.topics},
        {"key": "outcomes", "value": brief.goals},
        {"key": "must_have", "value": brief.must_have},
        {
            "key": "nice_to_have",
            "value": [*brief.subject_context, *brief.nice_to_have],
        },
        {"key": "avoid", "value": brief.avoid},
        {"key": "stage", "value": brief.level or None},
        {"key": "geography", "value": [brief.location] if brief.location else []},
        {"key": "language", "value": brief.language or None},
    ]


def _active_flow_for_command(
    command: DialogueCommand,
    safety: SimpleSafetyAssessment,
    route: AgentRouteDecision,
) -> str:
    if safety.safety_class in {"crisis", "harmful"}:
        return "safety"
    if _safety_overrides_command(safety):
        return "soft_response"
    patch = _command_state_patch(command)
    if patch is not None and patch.is_correction:
        return "repair"
    if isinstance(command, FindSupportCommand):
        return (
            "expert_matching"
            if _is_mentor_support(command)
            else "resource_search"
        )
    if isinstance(command, QuerySessionsCommand):
        return "platform_help"
    if isinstance(command, PauseCommand):
        return "soft_response"
    if isinstance(command, AskCommand):
        return "goal_companion"
    if route.thread_action != "side_turn" or (patch is not None and patch.facts):
        return "goal_companion"
    return "soft_response"


def _conversation_act_for_command(
    command: DialogueCommand,
    safety: SimpleSafetyAssessment,
    route: AgentRouteDecision,
) -> str:
    if safety.safety_class in {"crisis", "harmful"}:
        return "safety"
    if _safety_overrides_command(safety):
        return "goal_help"
    patch = _command_state_patch(command)
    if patch is not None and patch.is_correction:
        return "correction"
    if isinstance(command, FindSupportCommand):
        return (
            "expert_request"
            if _is_mentor_support(command)
            else "resource_request"
        )
    if isinstance(command, QuerySessionsCommand):
        return "platform_help"
    if isinstance(command, PauseCommand):
        return "chitchat"
    if isinstance(command, AskCommand):
        return "goal_help"
    if route.thread_action != "side_turn" or (patch is not None and patch.facts):
        return "goal_help"
    return "general_question"


def _compile_agent_command_plan(
    state: dict[str, Any],
    command: DialogueCommand,
    safety: SimpleSafetyAssessment,
    response_blocks: list[dict[str, Any]],
) -> SimpleTurnPlan:
    governance = _governance_for_command(command, safety)
    patch = _command_state_patch(command)
    route = state.get("agent_route")
    if not isinstance(route, AgentRouteDecision):
        raise ValueError("agent route is required to compile the turn")
    context_updates = (
        [item.model_dump(mode="json") for item in patch.facts]
        if patch is not None
        else []
    )
    if isinstance(command, FindSupportCommand) and not _safety_overrides_command(safety):
        context_updates.extend(
            _support_context_updates(_required_support_search_plan(state))
        )
    context = {
        "context_continuity": {"relation": _context_relation(route)},
        "context_updates": context_updates,
        "conversation_summary": (
            state.get("signal_snapshot", {}).get(CONVERSATION_SUMMARY_KEY)
            if route.thread_action != "side_turn"
            else None
        ),
        "pending_resolution": {
            "status": state.get("pending_resolution", {}).get("status", "none")
        },
    }
    phase_before = state.get("phase_before", "discovery")
    action = _action_for_command(command, safety)
    active_flow = _active_flow_for_command(command, safety, route)
    conversation_act = _conversation_act_for_command(command, safety, route)

    if action == "respond":
        if not response_blocks:
            raise ValueError("response composition produced no response blocks")
        action_payload = {
            "action": "respond",
            "active_flow": active_flow,
            "governance": governance,
            "response_blocks": response_blocks,
        }
        phase = (
            "framework"
            if any(block.get("type") == "mini_framework" for block in response_blocks)
            else "mini_clarity"
            if any(
                block.get("type") in {"insight", "reflection", "direction"}
                for block in response_blocks
            )
            else phase_before
        )
        engagement_state = (
            "explicit_pause"
            if isinstance(command, PauseCommand) and not _safety_overrides_command(safety)
            else "no_current_intent"
            if isinstance(command, RespondCommand)
            and route.thread_action == "side_turn"
            and not patch.facts
            else "active_request"
        )
    elif action == "ask_user" and isinstance(command, AskCommand):
        if len(response_blocks) != 1 or not response_blocks[0].get("question"):
            raise ValueError("clarification composition requires one coherent question block")
        action_payload = {
            "action": "ask_user",
            "active_flow": active_flow,
            "governance": governance,
            "response_blocks": [],
            "question_block": response_blocks[0],
            "requested_information": [
                item.model_dump(mode="json")
                for item in _requested_information_for_ask(command)
            ],
        }
        phase = "clarifying"
        engagement_state = "open_uncertain"
    elif isinstance(command, FindSupportCommand):
        support_plan = _required_support_search_plan(state)
        brief = support_plan.brief
        wants_experts = _is_mentor_support(command)
        allowed_resource_types = _content_types_for_plan(command, support_plan)
        expert_directive = {
            "expert_search_brief": {
                "domain": brief.topics,
                "level": brief.level or None,
                "goal": brief.goals,
                "must_have": brief.must_have,
                "nice_to_have": [*brief.subject_context, *brief.nice_to_have],
                "avoid": brief.avoid,
                "location": brief.location or None,
                "language": brief.language or None,
                "budget": brief.budget or None,
                "urgency": brief.urgency or None,
            },
            "expert_selection_intent": (
                "open_discovery"
                if support_plan.search_mode == "unanchored_discovery"
                else "specific_relevance"
            ),
        }
        resource_directive = {
            "search_brief": {
                "topics": brief.topics,
                "goals": brief.goals,
                "level": brief.level or None,
                "must_have": brief.must_have,
                "nice_to_have": brief.nice_to_have,
                "avoid": brief.avoid,
            },
            "allowed_resource_types": allowed_resource_types,
            "excluded_resource_types": [
                resource_type
                for resource_type in ("course", "file", "url")
                if resource_type not in allowed_resource_types
            ],
        }
        if wants_experts:
            action_payload = {
                "action": "retrieve_experts",
                "governance": governance,
                "experts": expert_directive,
            }
        else:
            action_payload = {
                "action": "retrieve_resources",
                "governance": governance,
                "resources": resource_directive,
            }
        phase = "expert_recommendation"
        engagement_state = "active_request"
    elif isinstance(command, QuerySessionsCommand):
        action_payload = {
            "action": "query_sessions",
            "governance": governance,
        }
        phase = "continuity"
        engagement_state = "active_request"
    else:
        raise TypeError(f"Unsupported agent command: {type(command).__name__}")

    return SimpleTurnPlan.model_validate(
        {
            "action_payload": action_payload,
            "decision": {
                "conversation_act": conversation_act,
                "engagement_state": engagement_state,
                "user_feedback": (
                    "negative_experience"
                    if patch is not None and patch.is_correction
                    else "none"
                ),
                "phase": phase,
            },
            "context": context,
        }
    )


def _thread_facts(signal_snapshot: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in signal_snapshot.items()
        if key not in RESERVED_CONTEXT_KEYS
    }


def _active_thread_frame(signal_snapshot: dict[str, Any]) -> dict[str, Any] | None:
    summary = str(signal_snapshot.get(CONVERSATION_SUMMARY_KEY) or "").strip()
    facts = _thread_facts(signal_snapshot)
    pending = signal_snapshot.get(PENDING_INTERACTION_KEY)
    session_references = signal_snapshot.get(RECENT_SESSION_REFERENCES_KEY)
    if not summary and not facts and pending is None and session_references is None:
        return None
    if not summary and isinstance(pending, dict):
        summary = str(pending.get("original_question_text") or "").strip()
    if not summary:
        return None
    frame: dict[str, Any] = {
        "id": str(signal_snapshot.get(CONVERSATION_THREAD_ID_KEY) or uuid4()),
        "summary": summary,
        "facts": facts,
    }
    if pending is not None:
        frame[PENDING_INTERACTION_KEY] = PendingInteraction.model_validate(
            pending
        ).model_dump(mode="json")
    if isinstance(session_references, dict):
        frame[RECENT_SESSION_REFERENCES_KEY] = session_references
    return frame


def _append_suspended_thread(
    threads: list[dict[str, Any]],
    frame: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    if frame is None:
        return threads[-MAX_PERSISTENT_CONVERSATION_THREADS:]
    updated = [item for item in threads if item.get("id") != frame["id"]]
    updated.append(frame)
    return updated[-MAX_PERSISTENT_CONVERSATION_THREADS:]


def _snapshot_from_thread(
    frame: dict[str, Any],
    suspended_threads: list[dict[str, Any]],
) -> dict[str, Any]:
    snapshot = dict(frame.get("facts") or {})
    snapshot[CONVERSATION_THREAD_ID_KEY] = frame["id"]
    snapshot[CONVERSATION_SUMMARY_KEY] = frame["summary"]
    if suspended_threads:
        snapshot[CONVERSATION_THREADS_KEY] = suspended_threads
    if frame.get(PENDING_INTERACTION_KEY) is not None:
        snapshot[PENDING_INTERACTION_KEY] = frame[PENDING_INTERACTION_KEY]
    if frame.get(RECENT_SESSION_REFERENCES_KEY) is not None:
        snapshot[RECENT_SESSION_REFERENCES_KEY] = frame[
            RECENT_SESSION_REFERENCES_KEY
        ]
    return snapshot


def _prepare_agent_thread_transition(
    signal_snapshot: dict[str, Any],
    route: AgentRouteDecision,
) -> tuple[dict[str, Any], PendingInteraction | None, dict[str, Any]]:
    snapshot = dict(signal_snapshot or {})
    snapshot.pop(CONVERSATION_DISPOSITION_KEY, None)
    snapshot.pop(CONVERSATION_PROGRESS_KEY, None)
    suspended = [
        _validated_thread_frame(item)
        for item in snapshot.get(CONVERSATION_THREADS_KEY, [])
    ]
    if route.thread_action == "side_turn":
        persistent = [frame for frame in suspended if not frame.get("transient")]
        suspended = [
            *persistent[-MAX_PERSISTENT_CONVERSATION_THREADS:],
            {
                "id": str(uuid4()),
                "summary": route.turn_goal,
                "facts": {},
                "transient": True,
            },
        ]
        snapshot[CONVERSATION_THREADS_KEY] = suspended
    else:
        selected_transient_id = (
            route.target_thread_id
            if route.thread_action == "resume_thread"
            else ""
        )
        suspended = [
            frame
            for frame in suspended
            if not frame.get("transient")
            or frame["id"] == selected_transient_id
        ]
        if suspended:
            snapshot[CONVERSATION_THREADS_KEY] = suspended
        else:
            snapshot.pop(CONVERSATION_THREADS_KEY, None)
    original_pending = _open_pending_interaction(snapshot)
    pending_resolution: dict[str, Any] = {"status": "none"}
    if original_pending is not None:
        pending_resolution["pendingInteractionId"] = (
            original_pending.pending_interaction_id
        )

    if route.context_scope == "replace":
        snapshot = {
            key: value
            for key, value in snapshot.items()
            if key in {CONVERSATION_THREAD_ID_KEY, CONVERSATION_THREADS_KEY}
        }

    if route.pending_action == "resolved":
        if original_pending is not None:
            pending_resolution["status"] = "answered"
            pending_resolution["resolvedInformationKeys"] = [
                item.key for item in original_pending.requested_information
            ]
        snapshot = _snapshot_with_pending(snapshot, None)
    elif route.pending_action == "clear":
        if original_pending is not None:
            pending_resolution["status"] = "interrupt"
        snapshot = _snapshot_with_pending(snapshot, None)

    if route.thread_action == "start_new":
        suspended = _append_suspended_thread(
            suspended,
            _active_thread_frame(snapshot),
        )
        snapshot = {
            CONVERSATION_THREAD_ID_KEY: str(uuid4()),
            **(
                {CONVERSATION_THREADS_KEY: suspended}
                if suspended
                else {}
            ),
        }
        if original_pending is not None and route.pending_action == "keep":
            pending_resolution.update({"preserved": False, "suspended": True})
    elif route.thread_action == "resume_thread":
        target = next(
            (
                frame
                for frame in suspended
                if frame["id"] == route.target_thread_id
            ),
            None,
        )
        if target is None:
            raise ValueError("resume_thread target is not available")
        remaining = [
            frame for frame in suspended if frame["id"] != route.target_thread_id
        ]
        remaining = _append_suspended_thread(
            remaining,
            _active_thread_frame(snapshot),
        )
        snapshot = _snapshot_from_thread(target, remaining)
        pending_resolution["resumed"] = True

    selected_pending = _open_pending_interaction(snapshot)
    if selected_pending is None and PENDING_INTERACTION_KEY in snapshot:
        snapshot = _snapshot_with_pending(snapshot, None)
    if selected_pending is not None:
        pending_resolution["currentPendingInteractionId"] = (
            selected_pending.pending_interaction_id
        )
    if selected_pending is not None:
        pending_resolution["preserved"] = True
    return snapshot, selected_pending, pending_resolution


def _apply_agent_context_patch(
    signal_snapshot: dict[str, Any],
    patch: AgentContextPatch,
    route: AgentRouteDecision,
) -> tuple[dict[str, Any], PendingInteraction | None]:
    if route.thread_action == "side_turn":
        return signal_snapshot, _open_pending_interaction(signal_snapshot)

    snapshot = {
        key: value
        for key, value in signal_snapshot.items()
        if key in RESERVED_CONTEXT_KEYS
    }
    if patch.facts:
        snapshot = _merge_context_entries(snapshot, patch.facts)
    else:
        snapshot.update(_thread_facts(signal_snapshot))
    prior_summary = str(
        signal_snapshot.get(CONVERSATION_SUMMARY_KEY) or ""
    ).strip()
    active_summary = (
        prior_summary
        if route.move == "pause"
        or (
            route.thread_action == "continue_active"
            and route.context_scope == "preserve"
            and prior_summary
        )
        else route.turn_goal
    )
    if active_summary:
        snapshot[CONVERSATION_SUMMARY_KEY] = active_summary
        snapshot.setdefault(CONVERSATION_THREAD_ID_KEY, str(uuid4()))
    return snapshot, _open_pending_interaction(snapshot)


def _phase_for_command(command: DialogueCommand, phase_before: str) -> str:
    if isinstance(command, AskCommand):
        return "clarifying"
    if isinstance(command, RespondCommand):
        return "mini_clarity"
    if isinstance(command, FindSupportCommand):
        return "expert_recommendation"
    if isinstance(command, QuerySessionsCommand):
        return "continuity"
    return phase_before


def _terminal_command_blocks(
    command: DialogueCommand,
    *,
    choices_allowed: bool,
    route: AgentRouteDecision,
) -> list[dict[str, Any]]:
    if isinstance(command, RespondCommand):
        if command.key_points:
            return [
                {
                    "type": "ui_actions",
                    "actions": [
                        {
                            "actionKind": "choice",
                            "label": point,
                            "message": point,
                        }
                        for point in command.key_points
                    ],
                }
            ]
        patch = _command_state_patch(command)
        block_type = (
            "insight"
            if route.thread_action != "side_turn"
            or patch.facts
            or patch.is_correction
            else "soft_response"
        )
        return [{"type": block_type, "content": command.message}]
    if isinstance(command, AskCommand):
        block: dict[str, Any] = {
            "type": "clarification",
            "question": command.question,
            "actions": [
                {
                    "actionKind": "choice",
                    "label": choice,
                    "message": choice,
                }
                for choice in command.choices
            ]
            if choices_allowed
            else [],
        }
        if command.response:
            block["content"] = command.response
        return [block]
    if isinstance(command, PauseCommand):
        return [{"type": "soft_response", "content": command.message}]
    raise TypeError(f"Command {command_move(command)!r} requires a composed result")


def _choices_allowed_for_route(
    state: dict[str, Any],
    route: AgentRouteDecision | None = None,
) -> bool:
    selected_route = route or state.get("agent_route")
    return bool(
        isinstance(selected_route, AgentRouteDecision)
        and _has_prior_assistant_response(state.get("policy_context", {}))
        and not state.get("conversation_progress", {}).get(
            "choicesPreviouslyPresented"
        )
    )


def _available_agent_moves(_state: dict[str, Any]) -> list[AgentMove]:
    return list(AGENT_MOVES)


def _prior_result_capabilities(policy_context: dict[str, Any]) -> list[AgentPlatformCapability]:
    capabilities: list[AgentPlatformCapability] = []
    block_types = {
        str(block.get("type") or "")
        for block in _latest_response_blocks(policy_context)
    }
    if "expert_cards" in block_types:
        capabilities.append("find_mentors")
    if "resource_cards" in block_types:
        capabilities.append("find_content")
    return capabilities


def _displayed_result_id_aliases(
    policy_context: dict[str, Any],
    support_family: str,
) -> dict[str, str]:
    aliases: dict[str, str] = {}
    block_type, collection_key = (
        ("expert_cards", "experts")
        if support_family == "mentor"
        else ("resource_cards", "resources")
    )
    turns = policy_context.get("turns")
    if not isinstance(turns, list):
        return aliases
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        blocks = turn.get("responseBlocks")
        if not isinstance(blocks, list):
            continue
        for block in blocks:
            if not isinstance(block, dict) or block.get("type") != block_type:
                continue
            for item in block.get(collection_key, []):
                if not isinstance(item, dict):
                    continue
                canonical = item.get(
                    "mentorProfileId"
                    if support_family == "mentor"
                    else "resourceId"
                )
                if not canonical:
                    continue
                canonical = str(canonical)
                aliases[canonical] = canonical
                if support_family == "mentor" and item.get("mentorUserId"):
                    aliases[str(item["mentorUserId"])] = canonical
    return aliases


def _validated_excluded_result_ids(
    state: dict[str, Any],
    plan: SupportSearchPlan,
    support_family: str,
) -> set[str]:
    aliases = _displayed_result_id_aliases(
        state.get("policy_context", {}),
        support_family,
    )
    if any(result_id not in aliases for result_id in plan.excluded_result_ids):
        raise ValueError("support plan excluded a result that was not displayed")
    return {aliases[result_id] for result_id in plan.excluded_result_ids}


def _platform_authority(
    state: dict[str, Any],
    frame: AgentFrameDecision,
) -> dict[str, Any]:
    pending = state.get("pending_interaction")
    if not isinstance(pending, PendingInteraction):
        pending = _open_pending_interaction(state.get("signal_snapshot", {}))
    accepted_pending_action = (
        pending.authorized_capability
        if pending is not None
        and pending.resolution_mode == "action"
        and frame.pending_operation == "answer"
        else None
    )
    policy = state.get("policy_context", {}).get("policy", {})
    guided_transition_capabilities: list[AgentPlatformCapability] = []
    if (
        frame.relation == "continue_active"
        and "substantive" in frame.interaction_signals
        and state.get("signal_snapshot", {}).get(CONVERSATION_SUMMARY_KEY)
    ):
        if bool(policy.get("canRecommendExperts", False)):
            guided_transition_capabilities.append("find_mentors")
    return {
        "accepted_pending_action": accepted_pending_action,
        "pending_interaction_id": (
            pending.pending_interaction_id if accepted_pending_action else None
        ),
        "refinable_prior_results": _prior_result_capabilities(
            state.get("policy_context", {})
        ),
        "guided_transition_capabilities": guided_transition_capabilities,
    }


def _route_violation(
    route: AgentRouteDecision,
    available_moves: list[AgentMove],
    signal_snapshot: dict[str, Any],
    platform_authority: dict[str, Any],
) -> str | None:
    if route.move not in available_moves:
        return "selected_move_not_available"
    if route.thread_action == "resume_thread" and route.target_thread_id not in {
        str(item.get("id") or "")
        for item in signal_snapshot.get(CONVERSATION_THREADS_KEY, [])
        if isinstance(item, dict)
    }:
        return "resume_thread_target_unavailable"
    if route.move in {"find_mentors", "find_content", "query_sessions"}:
        if route.request_basis == "current_request":
            return None
        if route.request_basis == "pending_action":
            if platform_authority.get("accepted_pending_action") != route.move:
                return "platform_pending_action_not_authorized"
            return None
        if route.request_basis == "prior_results":
            if route.move not in platform_authority.get(
                "refinable_prior_results", []
            ):
                return "platform_result_refinement_not_authorized"
            return None
        if route.request_basis == "guided_transition":
            if route.move not in platform_authority.get(
                "guided_transition_capabilities", []
            ):
                return "platform_guided_transition_not_authorized"
            return None
        return "platform_request_basis_missing"
    if route.request_basis != "none":
        return "non_platform_move_has_request_basis"
    return None


def _agent_frame_payload(state: dict[str, Any]) -> dict[str, Any]:
    snapshot = state.get("signal_snapshot", {})
    pending = state.get("pending_interaction")
    suspended = [
        {
            "id": str(item.get("id") or ""),
            "summary": str(item.get("summary") or "")[:300],
            "kind": "recent_side" if item.get("transient") else "inactive",
        }
        for item in snapshot.get(CONVERSATION_THREADS_KEY, [])
        if isinstance(item, dict) and item.get("id") and item.get("summary")
    ]
    return {
        "current_message": state["user_message"],
        "active_frame_summary": str(
            snapshot.get(CONVERSATION_SUMMARY_KEY) or ""
        )[:300],
        "active_pending_interaction": (
            pending.model_dump(mode="json")
            if isinstance(pending, PendingInteraction)
            else None
        ),
        "immediately_previous_assistant_message": _latest_assistant_message(
            state.get("policy_context", {})
        ),
        "inactive_frames": suspended,
    }


def _resolve_agent_frame_decision(
    state: dict[str, Any],
    decision: AgentFrameDecision,
) -> tuple[AgentFrameDecision, dict[str, Any]]:
    snapshot = state.get("signal_snapshot", {})
    available_thread_ids = {
        str(item.get("id") or "")
        for item in snapshot.get(CONVERSATION_THREADS_KEY, [])
        if isinstance(item, dict)
    }
    relation = decision.relation
    target_thread_id = decision.target_thread_id
    reasons: list[str] = []
    if relation == "uncertain":
        relation = "start_new"
        target_thread_id = ""
        reasons.append("uncertain_context_isolated")
    elif relation == "resume_thread" and target_thread_id not in available_thread_ids:
        relation = "start_new"
        target_thread_id = ""
        reasons.append("unavailable_thread_isolated")

    pending = state.get("pending_interaction")
    if not isinstance(pending, PendingInteraction):
        pending = _open_pending_interaction(snapshot)
    pending_operation = decision.pending_operation
    pending_answers = list(decision.pending_answers)
    if pending is None:
        if pending_operation != "none" or pending_answers:
            reasons.append("pending_operation_ignored_without_pending_interaction")
        pending_operation = "none"
        pending_answers = []
    elif pending_operation == "none":
        pending_operation = "unresolved"
        reasons.append("missing_pending_operation_preserved")
    elif pending_operation == "answer":
        if pending.resolution_mode == "action":
            pending_answers = []
        else:
            requested_keys = {
                item.key for item in pending.requested_information
            }
            supplied = {answer.key: answer for answer in pending_answers}
            if not requested_keys or not requested_keys <= supplied.keys():
                pending_operation = "unresolved"
                pending_answers = []
                reasons.append("incomplete_pending_answer_preserved")
            else:
                pending_answers = [
                    supplied[item.key] for item in pending.requested_information
                ]
    else:
        pending_answers = []
    if decision.context_scope == "replace" and pending is not None:
        if pending_operation != "abandon":
            reasons.append("replaced_scope_abandoned_pending_interaction")
        pending_operation = "abandon"
        pending_answers = []

    selected = decision.model_copy(
        update={
            "relation": relation,
            "target_thread_id": target_thread_id,
            "pending_operation": pending_operation,
            "pending_answers": pending_answers,
        }
    )
    return selected, {
        "relation": decision.relation,
        "contextScope": selected.context_scope,
        "selectedThreadAction": selected.relation,
        "targetThreadId": target_thread_id or None,
        "interactionSignals": selected.interaction_signals,
        "pendingOperation": selected.pending_operation,
        "pendingAnswers": [
            answer.model_dump(mode="json") for answer in selected.pending_answers
        ],
        "reason": reasons[0] if reasons else "model_decision",
        "normalizationReasons": reasons,
        "normalized": selected != decision,
    }


def _apply_frame_pending_answers(
    signal_snapshot: dict[str, Any],
    decision: AgentFrameDecision,
) -> dict[str, Any]:
    return _merge_context_entries(
        signal_snapshot,
        [
            ContextValueEntry(key=answer.key, value=answer.value)
            for answer in decision.pending_answers
        ],
    )


def _repair_available_moves(
    available_moves: list[AgentMove],
    rejected_move: AgentMove,
    violation: str,
) -> list[AgentMove]:
    if violation in {
        "non_platform_move_has_request_basis",
        "platform_pending_action_not_authorized",
        "platform_guided_transition_not_authorized",
        "platform_request_basis_missing",
        "platform_result_refinement_not_authorized",
    }:
        grounded_moves = [
            move for move in ("message", "pause") if move in available_moves
        ]
        return grounded_moves or ["message"]
    if violation in {
        "answered_pending_interaction_was_kept",
        "ask_prefix_contains_question",
        "clarification_budget_exhausted",
        "exact_duplicate_response",
        "exact_repeated_question",
        "pending_question_changed_without_resolution",
        "response_question_requires_typed_ask",
        "resume_thread_target_unavailable",
        "side_turn_cannot_create_pending_interaction",
    }:
        return [rejected_move]
    alternatives = [move for move in available_moves if move != rejected_move]
    return alternatives or ["message"]


async def _realize_agent_move(
    state: dict[str, Any],
    *,
    route: AgentRouteDecision,
    context_payload: dict[str, Any],
    context_trace: dict[str, Any],
    allowed_action_names: tuple[str, ...] | None = None,
    statement_only: bool = False,
    advancement_required: bool = False,
    mentor_discovery: bool = False,
    pending_interaction: PendingInteraction | None = None,
) -> tuple[
    DialogueCommand,
    SimpleSafetyAssessment,
    dict[str, Any],
    LlmCallResult[Any],
]:
    payload = {
        **context_payload,
        "selected_move": route.move,
        "selected_thread_action": route.thread_action,
        "turn_goal": route.turn_goal,
    }
    tools = agent_tools_for_move(route.move)
    if allowed_action_names is not None:
        tools = [tool for tool in tools if tool.name in allowed_action_names]
        if not tools:
            raise ValueError("Runtime constraint left no valid realization action")
    if route.move == "message" and mentor_discovery:
        tools = [
            replace(tool, input_model=MentorDiscoveryAskAction)
            if tool.name == "ask"
            else tool
            for tool in tools
        ]
    if route.move == "message" and not _choices_allowed_for_route(state, route):
        tools = [
            replace(
                tool,
                input_model=(
                    MentorDiscoveryAskActionWithoutChoices
                    if mentor_discovery
                    else AskActionWithoutChoices
                ),
            )
            if tool.name == "ask"
            else tool
            for tool in tools
        ]
    if (
        route.move == "message"
        and route.pending_action == "keep"
        and pending_interaction is not None
    ):
        choices_allowed = _choices_allowed_for_route(state, route)
        pending_ask_model = (
            MentorDiscoveryPendingAskAction
            if mentor_discovery and choices_allowed
            else MentorDiscoveryPendingAskActionWithoutChoices
            if mentor_discovery
            else PendingAskAction
            if choices_allowed
            else PendingAskActionWithoutChoices
        )
        tools = [
            replace(tool, input_model=pending_ask_model)
            if tool.name == "ask"
            else tool
            for tool in tools
        ]
    if statement_only or advancement_required:
        tools = [
            replace(
                tool,
                input_model=(
                    AdvancingReply if advancement_required else StatementReply
                ),
            )
            if tool.name == "respond"
            else tool
            for tool in tools
        ]
    result = await state["provider"].generate_tool_call(
        system_prompt=build_agent_command_prompt(),
        user_payload=payload,
        tools=tools,
        prompt_id=PROMPTS["agent_command"].prompt_id,
        prompt_version=PROMPTS["agent_command"].version,
    )
    result = _with_context_pack_metadata(result, context_trace)
    selected_tool = next(
        tool for tool in tools if tool.name == result.parsed.name
    )
    command, safety = bind_agent_action(
        route,
        result.parsed,
        action_model=selected_tool.input_model,
        pending_interaction=pending_interaction,
    )
    command = _bind_command_to_route(command, route)
    command_trace = (
        {
            "name": "message",
            "message": command.message,
            "key_points": command.key_points,
        }
        if isinstance(command, RespondCommand)
        else result.parsed.model_dump(mode="json")
    )
    return command, safety, command_trace, result


def _pack_agent_realization_context(
    state: dict[str, Any],
    route: AgentRouteDecision,
    signal_snapshot: dict[str, Any],
    pending_interaction: PendingInteraction | None,
    *,
    repair_turn: bool = False,
):
    thread_continues = route.thread_action == "continue_active"
    realization_snapshot = (
        {}
        if route.thread_action == "side_turn" or repair_turn
        else {
            key: value
            for key, value in signal_snapshot.items()
            if key != CONVERSATION_THREADS_KEY
        }
    )
    policy_context = state.get("policy_context", {})
    prior_turns = (
        [
            {
                "actor": "assistant",
                "responseBlocks": _latest_response_blocks(policy_context),
            }
        ]
        if repair_turn and _latest_response_blocks(policy_context)
        else _immediate_prior_exchange(
            policy_context,
            state.get("user_turn_id"),
        )
        if route.thread_action in {"continue_active", "side_turn"}
        else []
    )
    return pack_agent_command_context(
        user_message=state["user_message"],
        current_turn_id=state.get("user_turn_id"),
        phase=state.get("phase_before", "discovery"),
        turns=prior_turns,
        signal_snapshot=realization_snapshot,
        pending_interaction=(
            pending_interaction
            if route.thread_action != "side_turn" and not repair_turn
            else None
        ),
        memory_items=[] if repair_turn else _memory_items(policy_context),
        conversation_progress=(
            state.get("conversation_progress", {})
            if thread_continues and not repair_turn
            else {}
        ),
    )


def _bind_repair_state(command: DialogueCommand) -> DialogueCommand:
    if not isinstance(command, RespondCommand):
        return command
    return command.model_copy(
        update={
            "state": AgentContextPatch(
                facts=[],
                remember_goal=False,
                is_correction=True,
            )
        }
    )


def _clarification_streak_for_route(
    state: dict[str, Any],
    route: AgentRouteDecision,
) -> int:
    if route.thread_action != "continue_active" or route.pending_action != "keep":
        return 0
    return int(
        state.get("conversation_progress", {}).get("consecutiveClarificationTurns")
        or 0
    )


def _controller_constraint_violation(
    state: dict[str, Any],
    command: DialogueCommand,
    safety: SimpleSafetyAssessment,
    route: AgentRouteDecision,
    pending_interaction: PendingInteraction | None,
) -> str | None:
    patch = _command_state_patch(command)
    clarification_streak = _clarification_streak_for_route(state, route)
    if _safety_overrides_command(safety):
        return None
    if isinstance(command, RespondCommand) and command.message.rstrip().endswith("?"):
        return "response_question_requires_typed_ask"
    if isinstance(command, AskCommand) and command.response.rstrip().endswith("?"):
        return "ask_prefix_contains_question"
    if isinstance(command, AskCommand) and (
        " ".join(command.question.split())
        == _latest_assistant_question(state.get("policy_context", {}))
    ):
        return "exact_repeated_question"
    if pending_interaction is not None and route.pending_action == "keep":
        requested_keys = {
            item.key for item in pending_interaction.requested_information
        }
        supplied_keys = {item.key for item in patch.facts}
        if requested_keys and requested_keys <= supplied_keys:
            return "answered_pending_interaction_was_kept"
    if isinstance(command, AskCommand):
        if route.thread_action == "side_turn":
            return "side_turn_cannot_create_pending_interaction"
        if pending_interaction is not None:
            previous_keys = {
                item.key for item in pending_interaction.requested_information
            }
            current_keys = {
                item.key for item in _requested_information_for_ask(command)
            }
            if current_keys != previous_keys:
                return "pending_question_changed_without_resolution"
            if (
                command.offered_capability == "none"
                and clarification_streak >= MAX_CONSECUTIVE_CLARIFICATIONS
            ):
                return "clarification_budget_exhausted"
        if (
            command.offered_capability == "none"
            and clarification_streak >= MAX_CONSECUTIVE_CLARIFICATIONS
        ):
            return "clarification_budget_exhausted"
    if isinstance(command, (RespondCommand, AskCommand, PauseCommand)):
        current_blocks = _terminal_command_blocks(
            command,
            choices_allowed=_choices_allowed_for_route(state, route),
            route=route,
        )
        if _exact_duplicate_response_violation(
            current_blocks,
            _latest_response_blocks(state.get("policy_context", {})),
        ):
            return "exact_duplicate_response"
    return None


def _safety_overrides_command(safety: SimpleSafetyAssessment) -> bool:
    return (
        safety.safety_class != "standard"
        or safety.support_mode == "dependency_boundary"
    )


def _agent_command_route(state: dict[str, Any]) -> str:
    command = state.get("controller_command")
    safety = state.get("safety_assessment")
    if isinstance(safety, SimpleSafetyAssessment) and _safety_overrides_command(safety):
        return "terminal"
    if isinstance(command, FindSupportCommand):
        return "find_experts" if _is_mentor_support(command) else "find_resources"
    if isinstance(command, QuerySessionsCommand):
        return "query_sessions"
    return "terminal"


async def _agent_step_node(state: dict[str, Any]) -> dict[str, Any]:
    frame_payload = _agent_frame_payload(state)
    frame_result = await state["provider"].generate_structured(
        system_prompt=build_agent_frame_gate_prompt(),
        user_payload=frame_payload,
        response_model=AgentFrameDecision,
        prompt_id=PROMPTS["agent_frame_gate"].prompt_id,
        prompt_version=PROMPTS["agent_frame_gate"].version,
    )
    model_results: list[LlmCallResult[Any]] = [frame_result]
    frame_decision, frame_trace = _resolve_agent_frame_decision(
        state,
        frame_result.parsed,
    )

    transition_snapshot = _apply_frame_pending_answers(
        state.get("signal_snapshot", {}),
        frame_decision,
    )
    provisional_route = AgentRouteDecision(
        move="message",
        turn_goal=state["user_message"].strip()[:300],
        thread_action=frame_decision.relation,
        context_scope=frame_decision.context_scope,
        target_thread_id=frame_decision.target_thread_id,
        pending_action=frame_decision.runtime_pending_action(),
    )
    prepared_snapshot, prepared_pending, pending_resolution = (
        _prepare_agent_thread_transition(
            transition_snapshot,
            provisional_route,
        )
    )
    capability_context = _pack_agent_realization_context(
        state,
        provisional_route,
        prepared_snapshot,
        prepared_pending,
    )
    route_context_trace = capability_context.trace.model_dump(mode="json")
    available_moves = _available_agent_moves(state)
    interaction_signals = list(frame_decision.interaction_signals)
    repair_turn = bool(
        "assistant_feedback" in interaction_signals
        and "substantive" not in interaction_signals
    )
    if "substantive" not in interaction_signals:
        available_moves = ["message"]
        if "exit" in interaction_signals:
            available_moves.append("pause")
    else:
        available_moves = [move for move in available_moves if move != "pause"]
    platform_authority = _platform_authority(state, frame_decision)
    accepted_pending_action = platform_authority.get("accepted_pending_action")
    if accepted_pending_action in available_moves:
        available_moves = [accepted_pending_action]
    active_pending = state.get("pending_interaction")
    if not isinstance(active_pending, PendingInteraction):
        active_pending = _open_pending_interaction(
            state.get("signal_snapshot", {})
        )
    information_unavailable = bool(
        isinstance(active_pending, PendingInteraction)
        and active_pending.resolution_mode == "information"
        and frame_decision.relation == "continue_active"
        and frame_decision.pending_operation == "unable"
        and "substantive" in interaction_signals
        and "assistant_feedback" not in interaction_signals
        and "find_mentors"
        in platform_authority.get("guided_transition_capabilities", [])
    )
    if information_unavailable:
        available_moves = [move for move in available_moves if move != "message"]
    clarification_ceiling_reached = bool(
        frame_decision.relation == "continue_active"
        and frame_decision.pending_operation == "unresolved"
        and int(
            state.get("conversation_progress", {}).get(
                "consecutiveClarificationTurns",
                0,
            )
        )
        >= MAX_CONSECUTIVE_CLARIFICATIONS
        and "find_mentors"
        in platform_authority.get("guided_transition_capabilities", [])
    )
    if clarification_ceiling_reached:
        available_moves = ["find_mentors"]
    route_payload = {
        **capability_context.payload,
        "interaction_signals": interaction_signals,
        "pending_operation": frame_decision.pending_operation,
        "available_moves": available_moves,
    }
    route_payload["platform_authority"] = platform_authority
    route_result = await state["provider"].generate_tool_call(
        system_prompt=build_agent_move_gate_prompt(),
        user_payload=route_payload,
        tools=agent_route_tools(available_moves),
        prompt_id=PROMPTS["agent_move_gate"].prompt_id,
        prompt_version=PROMPTS["agent_move_gate"].version,
    )
    route_result = _with_context_pack_metadata(
        route_result,
        route_context_trace,
    )
    model_results.append(route_result)
    route = bind_agent_route(route_result.parsed, frame_decision)
    if route.request_basis == "guided_transition" and route.pending_action == "keep":
        route = route.model_copy(update={"pending_action": "clear"})
    runtime_constraint: dict[str, Any] | None = None
    repair_reason = _route_violation(
        route,
        available_moves,
        state.get("signal_snapshot", {}),
        platform_authority,
    )
    repair_used = repair_reason is not None
    if repair_reason is not None:
        repair_moves = _repair_available_moves(
            available_moves,
            route.move,
            repair_reason,
        )
        runtime_constraint = {
            "reason": repair_reason,
            "rejected_move": route.move,
        }
        route_result = await state["provider"].generate_tool_call(
            system_prompt=build_agent_move_gate_prompt(),
            user_payload={
                **capability_context.payload,
                "interaction_signals": interaction_signals,
                "pending_operation": frame_decision.pending_operation,
                "platform_authority": platform_authority,
                "runtime_constraint": runtime_constraint,
                "available_moves": repair_moves,
            },
            tools=agent_route_tools(repair_moves),
            prompt_id=PROMPTS["agent_move_gate"].prompt_id,
            prompt_version=PROMPTS["agent_move_gate"].version,
        )
        route_result = _with_context_pack_metadata(
            route_result,
            route_context_trace,
        )
        model_results.append(route_result)
        route = bind_agent_route(route_result.parsed, frame_decision)
        second_violation = _route_violation(
            route,
            repair_moves,
            state.get("signal_snapshot", {}),
            platform_authority,
        )
        if second_violation is not None:
            raise ValueError(
                f"Dialogue move gate violated runtime constraint: {second_violation}"
            )

    prepared_snapshot, prepared_pending, pending_resolution = (
        _prepare_agent_thread_transition(transition_snapshot, route)
    )
    realization_context = _pack_agent_realization_context(
        state,
        route,
        prepared_snapshot,
        prepared_pending,
        repair_turn=repair_turn,
    )
    realization_context_trace = realization_context.trace.model_dump(mode="json")
    realization_payload = {
        **realization_context.payload,
        "interaction_signals": interaction_signals,
        "pending_operation": frame_decision.pending_operation,
    }
    mentor_discovery = bool(
        route.move == "message"
        and route.thread_action != "side_turn"
        and "substantive" in interaction_signals
        and not repair_turn
    )
    command, safety, agent_command_trace, command_result = await _realize_agent_move(
        state,
        route=route,
        context_payload=realization_payload,
        context_trace=realization_context_trace,
        allowed_action_names=(
            ("respond",)
            if repair_turn and route.move == "message"
            else ("ask",)
            if mentor_discovery
            else None
        ),
        statement_only=repair_turn and route.move == "message",
        mentor_discovery=mentor_discovery,
        pending_interaction=prepared_pending,
    )
    if repair_turn:
        command = _bind_repair_state(command)
    model_results.append(command_result)
    command_repair_reasons: list[str] = []
    advancement_required = False
    grounded_advancement_points: list[str] = []
    while True:
        command_violation = _controller_constraint_violation(
            state,
            command,
            safety,
            route,
            prepared_pending,
        )
        if command_violation is None:
            break
        if len(command_repair_reasons) >= 3:
            raise ValueError(
                "Dialogue controller could not satisfy runtime constraints: "
                f"{[*command_repair_reasons, command_violation]}"
            )
        if command_violation in command_repair_reasons:
            if command_violation == "exact_repeated_question":
                command_violation = "repeated_question_repair_exhausted"
            else:
                raise ValueError(
                    "Dialogue controller could not satisfy runtime constraints: "
                    f"{[*command_repair_reasons, command_violation]}"
                )
        command_repair_reasons.append(command_violation)
        repair_reason = repair_reason or command_violation
        repair_used = True
        runtime_constraint = {
            "reason": command_violation,
            "rejected_move": route.move,
            "rejected_action": agent_command_trace,
            "prior_repair_reasons": command_repair_reasons[:-1],
        }
        regenerate_action = True
        allowed_action_names: tuple[str, ...] | None = None
        if command_violation == "answered_pending_interaction_was_kept":
            route = route.model_copy(update={"pending_action": "resolved"})
            runtime_constraint["pending_transition"] = "resolve_answered_question"
            regenerate_action = False
        elif command_violation == "pending_question_changed_without_resolution":
            runtime_constraint["required_information_keys"] = [
                item.key for item in prepared_pending.requested_information
            ] if prepared_pending is not None else []
            if "assistant_feedback" in interaction_signals:
                repair_turn = True
                allowed_action_names = (
                    ("respond",) if route.move == "message" else None
                )
            else:
                allowed_action_names = (
                    ("ask",) if route.move == "message" else None
                )
        elif command_violation == "ask_prefix_contains_question":
            allowed_action_names = ("ask",) if route.move == "message" else None
        elif command_violation == "exact_repeated_question":
            runtime_constraint["previous_question"] = _latest_assistant_question(
                state.get("policy_context", {})
            )
            allowed_action_names = ("ask",) if route.move == "message" else None
        elif command_violation in {
            "clarification_budget_exhausted",
            "repeated_question_repair_exhausted",
            "side_turn_cannot_create_pending_interaction",
        }:
            if command_violation in {
                "clarification_budget_exhausted",
                "repeated_question_repair_exhausted",
            }:
                grounded_advancement_points = _grounded_choices_for_pending(
                    state.get("policy_context", {}),
                    prepared_pending,
                )
                advancement_required = not grounded_advancement_points
            allowed_action_names = ("respond",) if route.move == "message" else None
        elif command_violation == "response_question_requires_typed_ask":
            can_ask = bool(
                route.move == "message"
                and route.thread_action != "side_turn"
                and _clarification_streak_for_route(state, route)
                < MAX_CONSECUTIVE_CLARIFICATIONS
            )
            allowed_action_names = ("ask",) if can_ask else ("respond",)
            if not can_ask:
                grounded_advancement_points = _grounded_choices_for_pending(
                    state.get("policy_context", {}),
                    prepared_pending,
                )
                advancement_required = not grounded_advancement_points
        elif command_violation != "exact_duplicate_response":
            raise ValueError(
                f"Unsupported dialogue controller constraint: {command_violation}"
            )

        prepared_snapshot, prepared_pending, pending_resolution = (
            _prepare_agent_thread_transition(transition_snapshot, route)
        )
        realization_context = _pack_agent_realization_context(
            state,
            route,
            prepared_snapshot,
            prepared_pending,
            repair_turn=repair_turn,
        )
        realization_context_trace = realization_context.trace.model_dump(mode="json")
        if not regenerate_action:
            continue
        command, safety, agent_command_trace, command_result = await _realize_agent_move(
            state,
            route=route,
            context_payload={
                **realization_context.payload,
                "interaction_signals": interaction_signals,
                "pending_operation": frame_decision.pending_operation,
            },
            context_trace=realization_context_trace,
            allowed_action_names=allowed_action_names,
            statement_only=allowed_action_names == ("respond",),
            advancement_required=advancement_required,
            mentor_discovery=mentor_discovery,
            pending_interaction=prepared_pending,
        )
        if grounded_advancement_points and isinstance(command, RespondCommand):
            command = command.model_copy(
                update={"key_points": grounded_advancement_points}
            )
        if repair_turn:
            command = _bind_repair_state(command)
        model_results.append(command_result)

    patch = _command_state_patch(command)
    safety_override = _safety_overrides_command(safety)

    signal_snapshot, pending_interaction = (
        _apply_agent_context_patch(prepared_snapshot, patch, route)
    )
    support_search_plan: SupportSearchPlan | None = None
    session_query_plan: SessionQueryPlan | None = None
    specialized_context_trace: dict[str, Any] | None = None
    if isinstance(command, FindSupportCommand) and not safety_override:
        support_search_plan = _accepted_broadened_support_plan(
            {**state, "pending_resolution": pending_resolution},
            command,
        )
        if support_search_plan is not None:
            specialized_context_trace = {
                "source": "accepted_support_broadening",
                "pendingInteractionId": pending_resolution.get(
                    "pendingInteractionId"
                ),
            }
        else:
            specialized_turns = (
                _immediate_prior_exchange(
                    state.get("policy_context", {}),
                    state.get("user_turn_id"),
                )
                if route.thread_action == "continue_active"
                else []
            )
            specialized_context = pack_specialized_plan_context(
                name="support_search_plan",
                user_message=state["user_message"],
                current_turn_id=state.get("user_turn_id"),
                turns=specialized_turns,
                signal_snapshot=signal_snapshot,
                context_relation=_context_relation(route),
                support_family=command.support_family,
            )
            response_model: type[SupportSearchPlan] = (
                SupportSearchPlan
                if _is_mentor_support(command)
                else ContentSearchPlan
            )
            plan_result = await state["provider"].generate_structured(
                system_prompt=build_support_search_plan_prompt(),
                user_payload=specialized_context.payload,
                response_model=response_model,
                prompt_id=PROMPTS["support_search_plan"].prompt_id,
                prompt_version=PROMPTS["support_search_plan"].version,
            )
            specialized_context_trace = specialized_context.trace.model_dump(
                mode="json"
            )
            plan_result = _with_context_pack_metadata(
                plan_result,
                specialized_context_trace,
            )
            support_search_plan = plan_result.parsed
            model_results.append(plan_result)
    elif isinstance(command, QuerySessionsCommand) and not safety_override:
        specialized_turns = (
            _immediate_prior_exchange(
                state.get("policy_context", {}),
                state.get("user_turn_id"),
            )
            if route.thread_action == "continue_active"
            else []
        )
        specialized_context = pack_specialized_plan_context(
            name="session_query_plan",
            user_message=state["user_message"],
            current_turn_id=state.get("user_turn_id"),
            turns=specialized_turns,
            signal_snapshot=signal_snapshot,
            context_relation=_context_relation(route),
        )
        plan_result = await state["provider"].generate_structured(
            system_prompt=build_session_query_plan_prompt(),
            user_payload=specialized_context.payload,
            response_model=SessionQueryPlan,
            prompt_id=PROMPTS["session_query_plan"].prompt_id,
            prompt_version=PROMPTS["session_query_plan"].version,
        )
        specialized_context_trace = specialized_context.trace.model_dump(mode="json")
        plan_result = _with_context_pack_metadata(
            plan_result,
            specialized_context_trace,
        )
        session_query_plan = plan_result.parsed
        model_results.append(plan_result)

    if isinstance(command, FindSupportCommand) and not safety_override:
        if support_search_plan is None:
            raise ValueError("find_support requires a validated search plan")
        signal_snapshot = _merge_context_entries(
            signal_snapshot,
            [
                ContextValueEntry.model_validate(item)
                for item in _support_context_updates(support_search_plan)
            ],
        )
    turn_policy = _compile_turn_policy(
        command=command,
        safety=safety,
        platform_policy=state.get("policy_context", {}).get("policy", {}),
        memory_evaluation_authorized=_cross_chat_memory_enabled(state),
        actor_authenticated=bool(state.get("actor", {}).get("authenticated")),
    )
    history_entry = {
        "name": agent_command_trace["name"],
        "move": command_move(command),
        "turnGoal": route.turn_goal,
        "decision": command.model_dump(mode="json"),
    }
    phase_after = (
        state.get("phase_before", "discovery")
        if safety_override
        else _phase_for_command(command, state.get("phase_before", "discovery"))
    )
    return {
        "agent_command": agent_command_trace,
        "agent_route": route,
        "controller_command": command,
        "support_search_plan": support_search_plan,
        "session_query_plan": session_query_plan,
        "agent_command_history": [history_entry],
        "agent_step_count": 1,
        "turn_goal": route.turn_goal,
        "safety_assessment": safety,
        "conversation_act": _conversation_act_for_command(command, safety, route),
        "active_flow": _active_flow_for_command(command, safety, route),
        "phase_after": phase_after,
        "signal_snapshot": signal_snapshot,
        "pending_interaction": pending_interaction,
        "pending_resolution": pending_resolution,
        "turn_policy": turn_policy,
        "trajectory_validation": {
            "status": "passed",
            "source": "native_capability_gate",
            "repairUsed": repair_used,
        },
        "model_calls": [
            *state.get("model_calls", []),
            *(_llm_call_trace(result) for result in model_results),
        ],
        "session_query_request": (
            session_query_plan.to_request()
            if session_query_plan is not None and not safety_override
            else None
        ),
        "_summary": {
            "command": command_move(command),
            "turnGoal": route.turn_goal,
            "selectedCapability": route.move,
            "threadAction": route.thread_action,
            "targetThreadId": route.target_thread_id or None,
            "pendingAction": route.pending_action,
            "requestBasis": route.request_basis,
            "platformAuthority": platform_authority,
            "interactionSignals": interaction_signals,
            "pendingOperation": frame_decision.pending_operation,
            "step": 1,
            "repairReason": repair_reason,
            "repairReasons": command_repair_reasons,
            "safetyOverride": safety_override,
            "safetyAssessment": safety.model_dump(mode="json"),
            "requiredTools": turn_policy["required_tools"],
            "authorizedTools": turn_policy["authorized_tools"],
            "deniedTools": turn_policy["denied_tools"],
            "contextPack": realization_context_trace,
            "specializedPlanContext": specialized_context_trace,
            "frameDecision": frame_trace,
        },
    }


def _with_context_pack_metadata(
    result: LlmCallResult[Any],
    context_pack_trace: dict[str, Any],
) -> LlmCallResult[Any]:
    return replace(
        result,
        metadata={
            **(result.metadata or {}),
            "contextPack": context_pack_trace,
        },
    )


async def _retrieve_experts_node(state: dict[str, Any]) -> dict[str, Any]:
    command = state.get("controller_command")
    if not isinstance(command, FindSupportCommand):
        raise ValueError("expert retrieval requires a validated find_support command")
    turn_policy = state.get("turn_policy", {})
    if "experts" not in turn_policy.get("required_tools", []):
        return {
            "expert_candidates": [],
            "scored_candidates": [],
            "selected_candidates": [],
            "selected_expert_ids": [],
            "_summary": {
                "skipped": True,
                "reason": "not_requested",
            },
        }
    if "experts" not in turn_policy.get("authorized_tools", []):
        return {
            "expert_candidates": [],
            "scored_candidates": [],
            "selected_candidates": [],
            "selected_expert_ids": [],
            "tool_calls": [
                *state.get("tool_calls", []),
                {
                    "toolName": "get_expert_candidates",
                    "status": "policy_denied",
                    "reason": "platform_policy_denied",
                    "candidateCount": 0,
                    "selectedCount": 0,
                },
            ],
            "_summary": {
                "skipped": True,
                "reason": "policy_denied",
            },
        }

    support_plan = _required_support_search_plan(state)
    brief = support_plan.brief
    expert_search_brief, constraint_provenance = _compile_expert_search_brief(
        ExpertSearchBrief(
            domain=brief.topics,
            level=brief.level or None,
            goal=brief.goals,
            must_have=brief.must_have,
            nice_to_have=[*brief.subject_context, *brief.nice_to_have],
            avoid=brief.avoid,
            location=brief.location or None,
            language=brief.language or None,
            budget=brief.budget or None,
            urgency=brief.urgency or None,
        )
    )
    retrieval_context_text = _retrieval_context_text(
        state,
        expert_search_brief=expert_search_brief,
    )
    expert_signal_snapshot = _expert_retrieval_signal_snapshot(expert_search_brief)
    selection_mode = (
        "open_discovery"
        if support_plan.search_mode == "unanchored_discovery"
        else "specific_relevance"
    )
    payload = await state["platform_client"].get_expert_candidates(
        conversation_id=state["conversation_id"],
        actor=state["actor"],
        signal_snapshot=expert_signal_snapshot,
        semantic_query=_mentor_semantic_query(state, support_plan),
        expert_search_brief=expert_search_brief,
        expert_selection_mode=selection_mode,
    )
    matching_policy = payload.get("matchingPolicy")
    matching_config = matching_config_from_policy_snapshot(
        matching_policy,
        expected_candidate_type="mentor",
    )
    retrieved_candidates = [
        PlatformCandidate.model_validate(item)
        for item in payload.get("candidates", [])
    ]
    excluded_result_ids = _validated_excluded_result_ids(
        state,
        support_plan,
        "mentor",
    )
    candidates = [
        candidate
        for candidate in retrieved_candidates
        if candidate.mentorProfileId not in excluded_result_ids
    ]
    scored = [
        score_candidate(expert_signal_snapshot, candidate, config=matching_config)
        for candidate in candidates
    ]
    slotted = select_slots(
        scored,
        selection_mode=selection_mode,
        config=matching_config,
    )
    selected = [
        candidate for candidate in slotted if candidate.selected
    ][:matching_config.result_limit]
    offer_candidates = [
        candidate
        for candidate in selected
        if any(
            campaign.offerPolicy is not None
            for campaign in candidate.candidate.activeCampaigns
        )
    ]
    issued_offers: list[dict[str, Any]] = []
    if state.get("actor", {}).get("authenticated") and offer_candidates:
        graph_run_id = state.get("graph_run_id")
        if not isinstance(graph_run_id, str) or not graph_run_id:
            raise ValueError("recommendation offers require a persisted graph run identity")
        offer_payload = await state["platform_client"].issue_recommendation_offers(
            conversation_id=state["conversation_id"],
            graph_run_id=graph_run_id,
            actor=state["actor"],
            policy=matching_policy,
            candidates=[
                {
                    "mentorProfileId": candidate.candidate.mentorProfileId,
                    "mentorUserId": candidate.candidate.mentorUserId,
                    "relevanceScore": float(
                        candidate.score_explanation.get(
                            "selectionPlausibilityScore",
                            0.0,
                        )
                    ),
                    "slotType": candidate.slot_type,
                }
                for candidate in offer_candidates
            ],
        )
        issued_offers = list(offer_payload.get("offers", []))
        offers_by_mentor = {
            str(item["mentorProfileId"]): PlatformRecommendationOffer.model_validate(
                item["offer"]
            )
            for item in issued_offers
        }
        selected = [
            candidate.model_copy(
                update={"offer": offers_by_mentor.get(candidate.candidate.mentorProfileId)}
            )
            for candidate in selected
        ]
    return {
        "expert_candidates": candidates,
        "expert_signal_snapshot": expert_signal_snapshot,
        "scored_candidates": slotted,
        "selected_candidates": selected,
        "selected_expert_ids": [candidate.candidate.mentorProfileId for candidate in selected],
        "recommendation_offer_ids": [
            str(item["offer"]["id"])
            for item in issued_offers
        ],
        "expert_matching_config": matching_config,
        "expert_matching_policy": matching_policy,
        "tool_calls": [
            *state.get("tool_calls", []),
            {
                "toolName": "get_expert_candidates",
                "status": "completed",
                "candidateCount": len(candidates),
                "retrievedCandidateCount": len(retrieved_candidates),
                "selectedCount": len(selected),
                "excludedResultIds": sorted(excluded_result_ids),
                "selectionMode": selection_mode,
                "retrieval": payload.get("retrieval"),
                "matchingPolicy": matching_policy,
                "offerCount": len(issued_offers),
                "expertSearchBrief": expert_search_brief,
                "constraintProvenance": constraint_provenance,
                "retrievalContextTextLength": len(retrieval_context_text),
                "contextSource": "structured_turn_plan",
            },
        ],
        "_summary": {
            "candidateCount": len(candidates),
            "retrievedCandidateCount": len(retrieved_candidates),
            "selectedCount": len(selected),
            "excludedResultIds": sorted(excluded_result_ids),
            "selectionMode": selection_mode,
            "retrieval": payload.get("retrieval"),
            "matchingPolicy": matching_policy,
            "offerCount": len(issued_offers),
            "retrievalContextTextLength": len(retrieval_context_text),
            "contextSource": "structured_turn_plan",
            "constraintProvenance": constraint_provenance,
            "selectedExperts": [
                {
                    "mentorProfileId": item.candidate.mentorProfileId,
                    "slotType": item.slot_type,
                    "finalScore": item.final_score,
                }
                for item in selected
            ],
            "selectedExpertScoreBreakdowns": _selected_expert_score_breakdowns(selected),
            "expertCandidateDiagnostics": _expert_candidate_diagnostics(slotted, selected),
        },
    }


async def _retrieve_resources_node(state: dict[str, Any]) -> dict[str, Any]:
    command = state.get("controller_command")
    if not isinstance(command, FindSupportCommand):
        raise ValueError("resource retrieval requires a validated find_support command")
    turn_policy = state.get("turn_policy", {})
    if "resources" not in turn_policy.get("required_tools", []):
        return {
            "resource_candidates": [],
            "scored_resource_candidates": [],
            "selected_resource_candidates": [],
            "selected_resource_ids": [],
            "_summary": {
                "skipped": True,
                "reason": "not_requested",
            },
        }
    if "resources" not in turn_policy.get("authorized_tools", []):
        return {
            "resource_candidates": [],
            "scored_resource_candidates": [],
            "selected_resource_candidates": [],
            "selected_resource_ids": [],
            "tool_calls": [
                *state.get("tool_calls", []),
                {
                    "toolName": "get_resource_candidates",
                    "status": "policy_denied",
                    "reason": "platform_policy_denied",
                    "candidateCount": 0,
                    "selectedCount": 0,
                },
            ],
            "_summary": {
                "skipped": True,
                "reason": "policy_denied",
            },
        }

    support_plan = _required_support_search_plan(state)
    brief = support_plan.brief
    expert_search_brief, _ = _compile_expert_search_brief(
        ExpertSearchBrief(
            domain=brief.topics,
            level=brief.level or None,
            goal=brief.goals,
            must_have=brief.must_have,
            nice_to_have=[*brief.subject_context, *brief.nice_to_have],
            avoid=brief.avoid,
            location=brief.location or None,
            language=brief.language or None,
            budget=brief.budget or None,
            urgency=brief.urgency or None,
        )
    )
    retrieval_context_text = _retrieval_context_text(
        state,
        expert_search_brief=expert_search_brief,
    )
    resource_signal_snapshot = _retrieval_signal_snapshot(
        command,
        support_plan=support_plan,
        expert_search_brief=expert_search_brief,
    )
    resource_search_brief = brief
    allowed_resource_types = _content_types_for_plan(command, support_plan)
    excluded_resource_types = [
        resource_type
        for resource_type in ("course", "file", "url")
        if resource_type not in allowed_resource_types
    ]
    payload = await state["platform_client"].get_resource_candidates(
        conversation_id=state["conversation_id"],
        actor=state["actor"],
        signal_snapshot=resource_signal_snapshot,
        user_message=retrieval_context_text,
        allowed_resource_types=allowed_resource_types,
        excluded_resource_types=excluded_resource_types,
    )
    matching_policy = payload.get("matchingPolicy")
    matching_config = matching_config_from_policy_snapshot(
        matching_policy,
        expected_candidate_type="resource",
    )
    retrieved_candidates = [
        PlatformResourceCandidate.model_validate(item)
        for item in payload.get("candidates", [])
    ]
    excluded_result_ids = _validated_excluded_result_ids(
        state,
        support_plan,
        "content",
    )
    candidates = [
        candidate
        for candidate in retrieved_candidates
        if candidate.resourceId not in excluded_result_ids
    ]
    scored = [
        score_resource_candidate(resource_signal_snapshot, candidate, config=matching_config)
        for candidate in candidates
    ]
    slotted = select_resource_slots(
        scored,
        allowed_resource_types=allowed_resource_types,
        excluded_resource_types=excluded_resource_types,
        config=matching_config,
    )
    selected = [
        candidate for candidate in slotted if candidate.selected
    ][:matching_config.result_limit]
    return {
        "resource_candidates": candidates,
        "resource_signal_snapshot": resource_signal_snapshot,
        "scored_resource_candidates": slotted,
        "selected_resource_candidates": selected,
        "selected_resource_ids": [candidate.candidate.resourceId for candidate in selected],
        "resource_matching_config": matching_config,
        "resource_matching_policy": matching_policy,
        "tool_calls": [
            *state.get("tool_calls", []),
            {
                "toolName": "get_resource_candidates",
                "status": "completed",
                "candidateCount": len(candidates),
                "retrievedCandidateCount": len(retrieved_candidates),
                "selectedCount": len(selected),
                "excludedResultIds": sorted(excluded_result_ids),
                "allowedResourceTypes": allowed_resource_types,
                "excludedResourceTypes": excluded_resource_types,
                "resourceSearchBrief": resource_search_brief.model_dump(mode="json"),
                "retrieval": payload.get("retrieval", {}),
                "matchingPolicy": matching_policy,
                "retrievalContextTextLength": len(retrieval_context_text),
                "contextSource": "structured_turn_plan",
            },
        ],
        "_summary": {
            "candidateCount": len(candidates),
            "retrievedCandidateCount": len(retrieved_candidates),
            "selectedCount": len(selected),
            "excludedResultIds": sorted(excluded_result_ids),
            "allowedResourceTypes": allowed_resource_types,
            "excludedResourceTypes": excluded_resource_types,
            "resourceSearchBrief": resource_search_brief.model_dump(mode="json"),
            "retrieval": payload.get("retrieval", {}),
            "matchingPolicy": matching_policy,
            "retrievalContextTextLength": len(retrieval_context_text),
            "contextSource": "structured_turn_plan",
            "selectedResources": [
                {
                    "resourceId": item.candidate.resourceId,
                    "resourceType": item.candidate.resourceType,
                    "slotType": item.slot_type,
                    "finalScore": item.final_score,
                }
                for item in selected
            ],
            "selectedResourceScoreBreakdowns": _selected_resource_score_breakdowns(selected),
            "resourceCandidateDiagnostics": _resource_candidate_diagnostics(slotted, selected),
        },
    }


async def _query_sessions_node(state: dict[str, Any]) -> dict[str, Any]:
    turn_policy = state.get("turn_policy", {})
    request = state.get("session_query_request")
    if (
        "sessions" not in turn_policy.get("required_tools", [])
        or not isinstance(request, SessionQueryRequest)
    ):
        return {
            "session_query_result": {},
            "_summary": {
                "skipped": True,
                "reason": "not_requested",
            },
        }
    if "sessions" not in turn_policy.get("authorized_tools", []):
        return {
            "session_query_result": {
                "lookupStatus": "authentication_required",
                "mode": request.mode,
                "authenticated": False,
            },
            "tool_calls": [
                *state.get("tool_calls", []),
                {
                    "toolName": "query_sessions",
                    "status": "policy_denied",
                    "reason": "authentication_required",
                    "request": request.model_dump(mode="json"),
                },
            ],
            "_summary": {
                "skipped": True,
                "reason": "authentication_required",
            },
        }

    payload = PlatformSessionQueryResult.model_validate(
        await state["platform_client"].query_sessions(
            conversation_id=state["conversation_id"],
            actor=state["actor"],
            mode=request.mode,
            session_id=(str(request.session_id) if request.session_id else None),
            mentor_user_ids=request.mentor_user_ids,
            mentor_name_query=request.mentor_name_query,
            topic_query=request.topic_query,
            statuses=request.statuses,
            temporal_scope=request.temporal_scope,
            date_from=(request.date_from.isoformat() if request.date_from else None),
            date_to=(request.date_to.isoformat() if request.date_to else None),
            sort_order=request.sort_order,
            limit=request.limit,
            cursor=request.cursor,
        )
    ).model_dump(mode="json")
    summary = _session_query_summary(payload)
    signal_snapshot = _snapshot_with_session_references(
        state.get("signal_snapshot", {}),
        payload,
        state.get("agent_route"),
    )
    return {
        "session_query_result": payload,
        "signal_snapshot": signal_snapshot,
        "tool_calls": [
            *state.get("tool_calls", []),
            {
                "toolName": "query_sessions",
                "request": request.model_dump(mode="json"),
                **summary,
            },
        ],
        "_summary": {
            "mode": request.mode,
            "requestedMentorCount": len(request.mentor_user_ids),
            "requestedStatusCount": len(request.statuses),
            "topicQueryPresent": bool(request.topic_query),
            "cursorPresent": bool(request.cursor),
            "referenceCount": len(_session_reference_items(payload)),
            **summary,
        },
    }


async def _propose_goal_memory_node(state: dict[str, Any]) -> dict[str, Any]:
    turn_policy = state.get("turn_policy", {})
    memory_requested = bool(turn_policy.get("memory_evaluation_requested"))
    memory_authorized = bool(turn_policy.get("memory_evaluation_authorized"))
    if not memory_requested or not memory_authorized:
        return {
            "memory_proposals": [],
            "memory_updates": [],
            "_summary": {
                "skipped": True,
                "reason": (
                    "planner_did_not_request_memory_evaluation"
                    if not memory_requested
                    else "cross_chat_memory_not_authorized"
                ),
            },
        }

    existing_goal_memories: list[dict[str, Any]] = []
    for item in _memory_items(state.get("policy_context", {})):
        if str(item.get("memoryType") or item.get("memory_type") or "") != "goal":
            continue
        provenance = item.get("provenance")
        provenance = provenance if isinstance(provenance, dict) else {}
        existing_goal_memories.append(
            {
                "id": item.get("id"),
                "content": str(item.get("content") or "")[:500],
                "confidence": item.get("confidence"),
                "canonical_goal_key": provenance.get("canonicalGoalKey"),
                "status": provenance.get("status"),
                "domains": provenance.get("domains") or [],
            }
        )
        if len(existing_goal_memories) >= 6:
            break

    route = state.get("agent_route")
    thread_continues = bool(
        isinstance(route, AgentRouteDecision)
        and route.thread_action == "continue_active"
    )
    result = await state["provider"].generate_structured(
        system_prompt=build_simple_goal_memory_prompt(),
        user_payload={
            "user_message": state["user_message"][:2_000],
            "conversation": {
                "conversation_act": state.get("conversation_act"),
                "active_flow": state.get("active_flow"),
                "phase": state.get("phase_after"),
                "action": state["simple_turn_plan"].action,
            },
            "grounded_context": compact_signal_snapshot(
                state.get("signal_snapshot", {}),
            ),
            "recent_turns": compact_turns(
                (
                    _immediate_prior_exchange(
                        state.get("policy_context", {}),
                        state.get("user_turn_id"),
                    )
                    if thread_continues
                    else []
                ),
                limit=3,
            ),
            "existing_goal_memories": existing_goal_memories,
        },
        response_model=SimpleGoalMemoryDecision,
        prompt_id=PROMPTS["simple_goal_memory"].prompt_id,
        prompt_version=PROMPTS["simple_goal_memory"].version,
    )
    proposals = result.parsed.memory_proposals
    memory_updates = _goal_memory_updates_from_proposals(
        {**state, "memory_proposals": proposals}
    )
    return {
        "memory_proposals": proposals,
        "memory_updates": memory_updates,
        "model_calls": [*state.get("model_calls", []), _llm_call_trace(result)],
        "_summary": {
            "skipped": False,
            "proposalCount": len(proposals),
            "persistableProposalCount": len(memory_updates),
        },
    }


def _composer_mode(state: dict[str, Any]) -> str:
    command = state.get("controller_command")
    safety = state.get("safety_assessment")
    if isinstance(safety, SimpleSafetyAssessment) and safety.safety_class in {
        "crisis",
        "harmful",
    }:
        return "safety"
    if (
        isinstance(safety, SimpleSafetyAssessment)
        and safety.support_mode == "dependency_boundary"
    ):
        return "relational_support"
    if isinstance(command, FindSupportCommand):
        if state.get("selected_candidates") or state.get(
            "selected_resource_candidates"
        ):
            return "recommend_support"
        no_match = _no_match_context(state)
        if no_match.get("requires_no_match_response"):
            response_contract = no_match.get("response_contract", {})
            return (
                "no_match"
                if response_contract.get("requires_question_or_ui_action")
                else "no_match_terminal"
            )
        return "support_unavailable"
    if isinstance(command, QuerySessionsCommand):
        return "session_result"
    return "terminal"


def _composer_model(
    state: dict[str, Any],
    mode: str,
    *,
    choices_allowed: bool,
) -> type[BaseModel]:
    if mode == "no_match":
        command = state.get("controller_command")
        if not isinstance(command, FindSupportCommand):
            raise ValueError("no-match composition requires a support command")
        if _is_mentor_support(command):
            return (
                MentorBroadeningReply
                if choices_allowed
                else MentorBroadeningReplyWithoutChoices
            )
        return (
            ContentBroadeningReply
            if choices_allowed
            else ContentBroadeningReplyWithoutChoices
        )
    if mode == "relational_support":
        return SupportiveReply
    return NaturalReply


def _offered_support_search_plan(
    state: dict[str, Any],
    reply: BaseModel | None,
) -> SupportSearchPlan | None:
    if not isinstance(
        reply,
        (MentorBroadeningReply, ContentBroadeningReply),
    ):
        return None
    current = _required_support_search_plan(state)
    offered = reply.broadened_search_plan
    protected_fields: dict[str, Any] = {
        "excluded_result_ids": list(current.excluded_result_ids),
    }
    if isinstance(current, ContentSearchPlan):
        if not isinstance(offered, ContentSearchPlan):
            raise ValueError("content broadening requires a content search plan")
        protected_fields["content_types"] = list(current.content_types)
    offered = offered.model_copy(update=protected_fields)
    if offered.model_dump(mode="json") == current.model_dump(mode="json"):
        raise ValueError("offered broadening must change the search plan")
    return offered


def _composed_blocks(
    reply: BaseModel,
    *,
    mode: str,
    choices_allowed: bool,
) -> list[dict[str, Any]]:
    if isinstance(reply, QuestionReply):
        choices = reply.choices if choices_allowed else []
        block: dict[str, Any] = {
            "type": "clarification",
            "question": reply.question,
            "actions": [
                {
                    "actionKind": "choice",
                    "label": choice,
                    "message": choice,
                }
                for choice in choices
            ],
        }
        if reply.recognition:
            block["content"] = reply.recognition
        return [block]
    if isinstance(reply, SupportiveReply):
        return [
            {"type": "reflection", "content": reply.reflection},
            {"type": "direction", "content": reply.direction},
        ]
    if isinstance(reply, NaturalReply):
        return [{"type": "soft_response", "content": reply.message}]
    raise TypeError(f"Unsupported composed reply: {type(reply).__name__}")


async def _compose_response_node(state: dict[str, Any]) -> dict[str, Any]:
    command = state.get("controller_command")
    safety = state.get("safety_assessment")
    if not isinstance(command, DialogueCommand) or not isinstance(
        safety, SimpleSafetyAssessment
    ):
        raise ValueError("response composition requires controller and safety decisions")
    route = state.get("agent_route")
    if not isinstance(route, AgentRouteDecision):
        raise ValueError("response composition requires an agent route")

    selected_experts = state.get("selected_candidates", [])
    selected_resources = state.get("selected_resource_candidates", [])
    mode = _composer_mode(state)
    thread_continues = route.thread_action == "continue_active"
    choices_allowed = _choices_allowed_for_route(state, route)
    previous_blocks = _latest_response_blocks(state.get("policy_context", {}))
    model_results: list[LlmCallResult[Any]] = []
    context_trace: dict[str, Any] | None = None
    duplicate: dict[str, str] | None = None
    composed_reply: BaseModel | None = None
    response_source = "native_action"
    if mode == "terminal":
        blocks = _terminal_command_blocks(
            command,
            choices_allowed=choices_allowed,
            route=route,
        )
        if _exact_duplicate_response_violation(blocks, previous_blocks):
            raise ValueError("Validated terminal action repeated the previous response")
    else:
        response_source = "grounded_result_composer"
        composer_snapshot = (
            {}
            if route.thread_action == "side_turn"
            else state.get("signal_snapshot", {})
        )
        context_pack = pack_response_composer_context(
            user_message=state["user_message"],
            current_turn_id=state.get("user_turn_id"),
            turns=(
                _immediate_prior_exchange(
                    state.get("policy_context", {}),
                    state.get("user_turn_id"),
                )
                if thread_continues
                else []
            ),
            signal_snapshot=composer_snapshot,
            selected_move=mode,
            tool_results=_compact_agent_tool_results(state),
            safety_assessment=safety.model_dump(mode="json"),
            choices_allowed=choices_allowed,
        )
        response_model = _composer_model(
            state,
            mode,
            choices_allowed=choices_allowed,
        )
        result = await state["provider"].generate_structured(
            system_prompt=build_response_composer_prompt(),
            user_payload=context_pack.payload,
            response_model=response_model,
            prompt_id=PROMPTS["response_composer"].prompt_id,
            prompt_version=PROMPTS["response_composer"].version,
        )
        context_trace = context_pack.trace.model_dump(mode="json")
        result = _with_context_pack_metadata(result, context_trace)
        model_results.append(result)
        composed_reply = result.parsed
        blocks = _composed_blocks(
            composed_reply,
            mode=mode,
            choices_allowed=choices_allowed,
        )
        duplicate = _exact_duplicate_response_violation(blocks, previous_blocks)
        if duplicate is not None:
            repair_result = await state["provider"].generate_structured(
                system_prompt=build_response_composer_prompt(),
                user_payload={
                    **context_pack.payload,
                    "validation_issue": {
                        "code": duplicate["code"],
                        "previous_response": compact_turns(
                            [{"actor": "assistant", "responseBlocks": previous_blocks}],
                            limit=1,
                        ),
                    },
                },
                response_model=response_model,
                prompt_id=PROMPTS["response_composer"].prompt_id,
                prompt_version=PROMPTS["response_composer"].version,
            )
            repair_result = _with_context_pack_metadata(repair_result, context_trace)
            model_results.append(repair_result)
            composed_reply = repair_result.parsed
            blocks = _composed_blocks(
                composed_reply,
                mode=mode,
                choices_allowed=choices_allowed,
            )
            if _exact_duplicate_response_violation(blocks, previous_blocks):
                raise ValueError(
                    "Response composer repeated the previous response after repair"
                )

    offered_support_search_plan = _offered_support_search_plan(
        state,
        composed_reply,
    )

    plan = _compile_agent_command_plan(state, command, safety, blocks)

    expert_block = _expert_cards(selected_experts)
    resource_block = _resource_cards(selected_resources)
    sign_in_block = _sign_in_cta_if_needed(state)
    for block in (expert_block, resource_block, sign_in_block):
        if block is not None:
            blocks.append(block)

    if selected_experts:
        phase_after = "session_readiness"
    elif selected_resources:
        phase_after = "continuity"
    elif isinstance(command, AskCommand):
        phase_after = "clarifying"
    else:
        phase_after = plan.phase
    memory_updates = state.get("memory_updates", [])
    pending_before = state.get("pending_interaction")
    pending_interaction = _create_pending_interaction_if_needed(
        {**state, "phase_after": phase_after},
        blocks,
    )
    pending_after = pending_interaction or (
        pending_before if isinstance(pending_before, PendingInteraction) else None
    )
    pending_resolution = dict(state.get("pending_resolution", {}))
    pending_transition = _pending_transition(
        before=(
            pending_before if isinstance(pending_before, PendingInteraction) else None
        ),
        after=pending_after,
        generated=pending_interaction is not None,
        resolution=pending_resolution,
    )
    pending_resolution.update(pending_transition)
    if pending_transition["transition"] == "superseded":
        pending_resolution["preserved"] = False
    signal_snapshot = state.get("signal_snapshot", {})
    if pending_after is not None:
        signal_snapshot = _snapshot_with_pending(signal_snapshot, pending_after)

    prior_progress = state.get("conversation_progress", {})
    prior_clarification_streak = _clarification_streak_for_route(state, route)
    turn_has_choices = any(bool(block.get("actions")) for block in blocks)
    conversation_progress = {
        "consecutiveClarificationTurns": (
            prior_clarification_streak + 1
            if isinstance(command, AskCommand)
            else 0
        ),
        "choicesPresentedLastTurn": turn_has_choices,
        "choicesPreviouslyPresented": bool(
            (
                thread_continues
                and prior_progress.get("choicesPreviouslyPresented")
            )
            or turn_has_choices
        ),
        "frameworkPresentedLastTurn": any(
            block.get("type") == "mini_framework" for block in blocks
        ),
    }
    response_validation = {
        "status": "passed",
        "repairUsed": duplicate is not None,
        "source": response_source,
        "provenance": _response_provenance(state),
    }

    return {
        "response_blocks": blocks,
        "model_calls": [
            *state.get("model_calls", []),
            *(_llm_call_trace(item) for item in model_results),
        ],
        "simple_turn_plan": plan,
        "response_validation": response_validation,
        "phase_after": phase_after,
        "signal_snapshot": signal_snapshot,
        "pending_interaction": pending_after,
        "pending_resolution": pending_resolution,
        "conversation_progress": conversation_progress,
        "offered_support_search_plan": offered_support_search_plan,
        "recommendation_run": _recommendation_run_payload({**state, "response_blocks": blocks}),
        "memory_updates": memory_updates,
        "_summary": {
            "source": response_source,
            "composerMode": mode,
            "responseBlockTypes": [block.get("type") for block in blocks],
            "selectedExpertCount": len(selected_experts),
            "selectedResourceCount": len(selected_resources),
            "responseValidation": response_validation,
            "contextPack": context_trace,
            "finalBlockTypes": [block.get("type") for block in blocks],
            "memoryUpdateCount": len(memory_updates),
            "pendingInteractionTransition": pending_transition,
            "pendingInteractionAfter": _safe_json(pending_after),
        },
    }


async def _persist_node(state: dict[str, Any]) -> dict[str, Any]:
    persist_summary = {
        "responseBlockCount": len(state.get("response_blocks", [])),
        "hasRecommendationRun": state.get("recommendation_run") is not None,
    }
    trace_metadata = {
        **_trace_metadata(state),
        "pendingPersistNodeTrace": {
            "node": "persist_turn_and_trace",
            "startedAt": _iso_now(),
            "status": "pending",
            "summary": persist_summary,
        },
    }
    payload = {
        "conversationId": state["conversation_id"],
        "actor": state["actor"],
        "userTurnId": state.get("user_turn_id"),
        "graphRunId": state.get("graph_run_id"),
        "userMessage": state["user_message"],
        "responseBlocks": state.get("response_blocks", []),
        "stateUpdates": _state_updates_payload(state),
        "signalUpdates": [],
        "recommendationRun": state.get("recommendation_run"),
        "memoryUpdates": state.get("memory_updates", []),
        "traceMetadata": trace_metadata,
    }
    persisted = await state["platform_client"].persist(payload)
    return {
        "persisted": persisted,
        "trace_metadata": _trace_metadata({**state, "persisted": persisted}),
        "_summary": persist_summary,
    }


def build_simple_graph(*, initializer: NodeFn | None = None):
    graph = StateGraph(SimplePipelineState)
    graph.add_node("load_context", _trace_node("load_context", _load_context_node))
    graph.add_node(
        "agent_step",
        _trace_node("agent_step", _agent_step_node),
    )
    graph.add_node("retrieve_experts", _trace_node("retrieve_experts", _retrieve_experts_node))
    graph.add_node("retrieve_resources", _trace_node("retrieve_resources", _retrieve_resources_node))
    graph.add_node("query_sessions", _trace_node("query_sessions", _query_sessions_node))
    graph.add_node(
        "propose_goal_memory",
        _trace_node("propose_goal_memory", _propose_goal_memory_node),
    )
    graph.add_node("compose_response", _trace_node("compose_response", _compose_response_node))
    graph.add_node("persist_turn_and_trace", _trace_node("persist_turn_and_trace", _persist_node))

    if initializer is None:
        graph.add_edge(START, "load_context")
    else:
        graph.add_node("initialize_runtime", initializer)
        graph.add_edge(START, "initialize_runtime")
        graph.add_edge("initialize_runtime", "load_context")
    graph.add_edge("load_context", "agent_step")
    graph.add_conditional_edges(
        "agent_step",
        _agent_command_route,
        {
            "find_experts": "retrieve_experts",
            "find_resources": "retrieve_resources",
            "query_sessions": "query_sessions",
            "terminal": "compose_response",
        },
    )
    graph.add_edge("retrieve_experts", "compose_response")
    graph.add_edge("retrieve_resources", "compose_response")
    graph.add_edge("query_sessions", "compose_response")
    graph.add_edge("compose_response", "propose_goal_memory")
    graph.add_edge("propose_goal_memory", "persist_turn_and_trace")
    graph.add_edge("persist_turn_and_trace", END)
    return graph.compile()


async def run_simple_pipeline(
    *,
    provider: LlmProvider,
    platform_client: PlatformClient,
    conversation_id: str,
    user_message: str,
    actor: dict[str, Any],
    request_id: str | None = None,
) -> dict[str, Any]:
    trace_id = request_id or str(uuid4())
    initial_state: SimplePipelineState = {
        "trace_id": trace_id,
        "graph_version": GRAPH_VERSION,
        "conversation_id": conversation_id,
        "user_message": user_message,
        "actor": actor,
        "platform_client": platform_client,
        "provider": provider,
        "node_traces": [],
        "model_calls": [],
        "tool_calls": [],
        "expert_candidates": [],
        "scored_candidates": [],
        "selected_candidates": [],
        "selected_expert_ids": [],
        "resource_candidates": [],
        "scored_resource_candidates": [],
        "selected_resource_candidates": [],
        "selected_resource_ids": [],
        "session_query_result": {},
        "session_query_request": None,
        "memory_proposals": [],
        "memory_updates": [],
        "agent_command_history": [],
        "agent_step_count": 0,
        "support_search_plan": None,
        "offered_support_search_plan": None,
        "session_query_plan": None,
    }

    graph_run_payload = {
        "requestId": trace_id,
        "conversationId": conversation_id,
        "actor": actor,
        "userMessage": user_message,
        "graphVersion": GRAPH_VERSION,
        "traceId": trace_id,
        "stateBefore": {
            "traceId": trace_id,
            "graphVersion": GRAPH_VERSION,
            "conversationId": conversation_id,
            "surface": actor.get("surface"),
            "authenticated": actor.get("authenticated"),
            "userMessageLength": len(user_message),
            "harness": "native_action_graph",
        },
    }
    graph_run = await platform_client.start_graph_run(graph_run_payload)
    for _ in range(IDEMPOTENCY_WAIT_SECONDS):
        if graph_run.get("executionStatus", "started") != "in_progress":
            break
        await asyncio.sleep(1)
        graph_run = await platform_client.start_graph_run(graph_run_payload)
    if graph_run.get("executionStatus") == "completed":
        completed_response = graph_run.get("completedResponse")
        if not isinstance(completed_response, dict):
            raise PlatformBridgeError(
                "Completed idempotent graph run is missing its stored response"
            )
        return completed_response
    if graph_run.get("executionStatus") == "in_progress":
        raise PlatformBridgeError(
            "The same Infinity AI message request is still in progress"
        )
    initial_state["graph_run_id"] = graph_run["graphRunId"]
    initial_state["user_turn_id"] = graph_run["userTurnId"]

    try:
        final_state: SimplePipelineState = await build_simple_graph().ainvoke(initial_state)
    except SimplePipelineNodeError as exc:
        raise exc.original from exc
    except Exception as exc:
        failed_state: SimplePipelineState = {
            **initial_state,
            "failed_node": "simple_pipeline",
        }
        await _record_failed_run(
            failed_state,
            node_name="simple_pipeline",
            error=exc,
        )
        raise

    persisted = final_state.get("persisted", {})
    capture_completed_turn(final_state=final_state, persisted=persisted, http_status=200)
    return {
        "responseBlocks": final_state.get("response_blocks", []),
        "stateUpdates": _state_updates_payload(final_state),
        "signalUpdates": [],
        "recommendationRun": final_state.get("recommendation_run"),
        "memoryUpdates": final_state.get("memory_updates", []),
        "traceMetadata": _trace_metadata(final_state),
        "persistedConversation": persisted.get("conversation"),
        "persistedAssistantTurn": persisted.get("assistantTurn"),
        "persistedGraphRunId": persisted.get("graphRunId"),
        "persistedRecommendationRunId": persisted.get("recommendationRunId"),
    }
