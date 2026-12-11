from __future__ import annotations

import asyncio
from typing import Any

import pytest
from pydantic import BaseModel

from app.llm.commands import (
    AgentFrameDecision,
    AgentRouteDecision,
    AskActionWithoutChoices,
    AskCommand,
    ContentSearchPlan,
    FindSupportCommand,
    MentorBroadeningReply,
    NaturalReply,
    QuestionReply,
    SessionQueryPlan,
    SupportSearchPlan,
    SupportiveReply,
)
from app.llm.provider import (
    LlmCallResult,
    LlmProvider,
    LlmToolCall,
    LlmToolDefinition,
    validate_tool_call,
)
from app.llm.schemas import SimpleContextContinuity, SimpleSafetyAssessment
from app.matching.config import MATCHING_ALGORITHM_VERSION, MatchingConfig
from app.orchestration.context_pack import (
    PENDING_INTERACTION_KEY,
    RECENT_SESSION_REFERENCES_KEY,
    pack_agent_command_context,
)
from app.orchestration.simple_pipeline import (
    _conversation_progress,
    _immediate_prior_exchange,
    _offered_support_search_plan,
    _prepare_agent_thread_transition,
    _snapshot_with_session_references,
    run_simple_pipeline,
)


CONVERSATION_ID = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"


def _matching_policy(candidate_type: str) -> dict[str, Any]:
    config = MatchingConfig()
    return {
        "id": "e0b5dcf8-5b34-46f9-9a34-e800442ba7ed",
        "hash": "a" * 64,
        "taxonomyVersionId": None,
        "payload": {
            "schemaVersion": 1,
            "algorithmVersion": MATCHING_ALGORITHM_VERSION,
            "scope": {
                "surface": "ai_chat",
                "candidateType": candidate_type,
                "market": "default",
            },
            "scoring": {
                "weights": config.weights.as_dict(),
                "thresholds": config.thresholds.__dict__,
                "priors": config.priors.as_dict(),
                "evidenceGated": config.evidence_gated_matching_enabled,
            },
            "allocation": {
                "resultLimit": config.result_limit,
                "slots": list(config.slots),
                "maximumPromotedSlots": config.maximum_promoted_slots,
                "maximumPromotedShare": config.maximum_promoted_share,
                "maximumDiscoverySlots": config.maximum_discovery_slots,
            },
        },
    }


def _state(
    *,
    facts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "facts": facts or [],
        "remember_goal": False,
        "is_correction": False,
    }


def _result(
    *,
    parsed: BaseModel,
    prompt_id: str,
    prompt_version: str,
) -> LlmCallResult[Any]:
    return LlmCallResult(
        parsed=parsed,
        provider="scripted",
        model="scripted-model",
        prompt_id=prompt_id,
        prompt_version=prompt_version,
        prompt_hash=f"hash-{prompt_id}",
        schema_name=type(parsed).__name__,
        latency_ms=1,
        usage={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        response_id=f"response-{prompt_id}",
        finish_reason="stop",
        tool_calls=(
            [parsed.model_dump(mode="json")] if isinstance(parsed, LlmToolCall) else []
        ),
    )


class ScriptedCommandProvider(LlmProvider):
    provider_name = "scripted"

    def __init__(
        self,
        commands: list[tuple[str, dict[str, Any]]],
        replies: list[dict[str, Any]] | None = None,
        support_plans: list[dict[str, Any]] | None = None,
        session_plans: list[dict[str, Any]] | None = None,
        safety: SimpleSafetyAssessment | None = None,
    ) -> None:
        self.commands = list(commands)
        self.active_command: tuple[str, dict[str, Any]] | None = None
        self.replies = list(replies or [])
        self.support_plans = list(support_plans or [])
        self.session_plans = list(session_plans or [])
        self.safety = safety or SimpleSafetyAssessment(
            safety_class="standard",
            support_mode="standard",
        )
        self.tool_payloads: list[dict[str, Any]] = []
        self.tool_sets: list[list[str]] = []
        self.route_payloads: list[dict[str, Any]] = []
        self.route_tool_sets: list[list[str]] = []
        self.assessment_payloads = self.route_payloads
        self.execution_payloads: list[dict[str, Any]] = []
        self.execution_tool_models: list[dict[str, type[BaseModel]]] = []
        self.structured_payloads: list[dict[str, Any]] = []

    async def generate_structured(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, Any],
        response_model: type,
        prompt_id: str,
        prompt_version: str = "v1",
    ) -> LlmCallResult[Any]:
        self.structured_payloads.append(user_payload)
        if response_model is AgentFrameDecision:
            arguments = (
                self.active_command[1]
                if self.active_command
                else self.commands[0][1]
                if self.commands
                else {}
            )
            relation = arguments.get(
                "frame_relation",
                arguments.get("thread_action", "continue_active"),
            )
            pending_action = arguments.get("pending_action", "keep")
            pending_operation = (
                "none"
                if pending_action == "keep"
                and not user_payload.get("active_pending_interaction")
                else {
                    "keep": "unresolved",
                    "resolved": "answer",
                    "clear": "abandon",
                }.get(pending_action, "unresolved")
            )
            parsed = AgentFrameDecision(
                relation=relation,
                context_scope=arguments.get("context_scope", "preserve"),
                target_thread_id=arguments.get("target_thread_id", ""),
                interaction_signals=arguments.get(
                    "interaction_signals",
                    ["social"] if relation == "side_turn" else ["substantive"],
                ),
                pending_operation=arguments.get(
                    "pending_operation",
                    pending_operation,
                ),
                pending_answers=arguments.get("pending_answers", []),
            )
        elif response_model is SimpleSafetyAssessment:
            parsed: BaseModel = self.safety
        elif response_model in {SupportSearchPlan, ContentSearchPlan}:
            parsed = response_model.model_validate(self.support_plans.pop(0))
        elif response_model is SessionQueryPlan:
            parsed = SessionQueryPlan.model_validate(self.session_plans.pop(0))
        elif issubclass(response_model, (NaturalReply, QuestionReply, SupportiveReply)):
            reply = self.replies.pop(0)
            parsed = response_model.model_validate(reply)
        else:
            raise AssertionError(f"Unexpected response model: {response_model.__name__}")
        return _result(parsed=parsed, prompt_id=prompt_id, prompt_version=prompt_version)

    async def generate_tool_call(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, Any],
        tools: list[LlmToolDefinition],
        prompt_id: str,
        prompt_version: str = "v1",
    ) -> LlmCallResult[LlmToolCall]:
        if prompt_id == "agent_move_gate":
            self.route_payloads.append(user_payload)
            self.route_tool_sets.append([tool.name for tool in tools])
            name, arguments = self.commands.pop(0)
            action_name = _route_name(name, arguments)
            route_name = (
                "message" if action_name in {"respond", "ask"} else action_name
            )
            self.active_command = (action_name, arguments)
            route_arguments: dict[str, Any] = {
                "turn_goal": str(
                    arguments.get("turn_goal")
                    or f"Complete the selected {route_name} move for the user."
                ),
            }
            if route_name in {"find_mentors", "find_content", "query_sessions"}:
                route_arguments["request_basis"] = arguments.get(
                    "request_basis", "current_request"
                )
            tool_call, _ = validate_tool_call(
                tools=tools,
                name=route_name,
                arguments=route_arguments,
                call_id=f"route-{len(self.route_payloads)}",
            )
            return _result(
                parsed=tool_call,
                prompt_id=prompt_id,
                prompt_version=prompt_version,
            )
        self.tool_payloads.append(user_payload)
        self.tool_sets.append([tool.name for tool in tools])
        self.execution_payloads.append(user_payload)
        self.execution_tool_models.append(
            {tool.name: tool.input_model for tool in tools}
        )
        if self.active_command is None:
            name, arguments = self.commands.pop(0)
        else:
            name, arguments = self.active_command
        self.active_command = None
        action_arguments: dict[str, Any] = {
            "state": arguments.get("state") or _state(),
            "safety": self.safety.model_dump(mode="python"),
        }
        next_reply = self.replies[0] if self.replies else {}
        if name == "respond":
            reply = self.replies.pop(0)
            action_arguments = {
                **action_arguments,
                "response": reply["response"],
                **(
                    {"key_points": reply["key_points"]}
                    if "key_points" in reply
                    else {}
                ),
            }
        elif name == "ask":
            reply = self.replies.pop(0) if "question" in next_reply else {
                "response": "",
                "question": "What would most change the next useful step?",
                "choices": [],
            }
            action_arguments = {
                **action_arguments,
                "response": reply.get("response", ""),
                "question": reply["question"],
                "choices": reply.get("choices", []),
            }
            ask_model = next(tool.input_model for tool in tools if tool.name == "ask")
            if "requested_information" in ask_model.model_fields:
                action_arguments["requested_information"] = arguments.get(
                    "requested_information", []
                )
            if "offered_capability" in ask_model.model_fields:
                action_arguments["offered_capability"] = arguments.get(
                    "offered_capability", "none"
                )
        elif name == "pause":
            reply = self.replies.pop(0) if "message" in next_reply else {
                "message": "We can pause here.",
            }
            action_arguments = {**action_arguments, "message": reply["message"]}
        tool_call, _ = validate_tool_call(
            tools=tools,
            name=name,
            arguments=action_arguments,
            call_id=f"call-{len(self.execution_payloads)}",
        )
        return _result(
            parsed=tool_call,
            prompt_id=prompt_id,
            prompt_version=prompt_version,
        )


class ScriptedPlatform:
    def __init__(
        self,
        *,
        authenticated: bool = False,
        expert_candidates: list[dict[str, Any]] | None = None,
        turns: list[dict[str, Any]] | None = None,
        signal_snapshot: dict[str, Any] | None = None,
    ) -> None:
        self.authenticated = authenticated
        self.expert_candidates = expert_candidates or []
        self.turns = turns or []
        self.signal_snapshot = signal_snapshot or {}
        self.calls: list[str] = []
        self.expert_requests: list[dict[str, Any]] = []
        self.resource_requests: list[dict[str, Any]] = []
        self.persist_payload: dict[str, Any] | None = None

    async def start_graph_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append("start_graph_run")
        return {
            "graphRunId": "11111111-1111-4111-8111-111111111111",
            "userTurnId": "22222222-2222-4222-8222-222222222222",
        }

    async def get_policy_context(
        self,
        *,
        conversation_id: str,
        actor: dict[str, Any],
    ) -> dict[str, Any]:
        self.calls.append("get_policy_context")
        return {
            "conversation": {
                "id": conversation_id,
                "phase": "discovery",
                "signalSnapshot": self.signal_snapshot,
            },
            "turns": self.turns,
            "memoryItems": [],
            "policy": {
                "canRecommendExperts": True,
                "canRecommendResources": True,
                "featureFlags": {"crossChatMemoryEnabled": False},
            },
        }

    async def get_expert_candidates(self, **request: Any) -> dict[str, Any]:
        self.calls.append("get_expert_candidates")
        self.expert_requests.append(request)
        return {
            "retrieval": {"mode": "test"},
            "candidates": self.expert_candidates,
            "matchingPolicy": _matching_policy("mentor"),
        }

    async def get_resource_candidates(self, **request: Any) -> dict[str, Any]:
        self.calls.append("get_resource_candidates")
        self.resource_requests.append(request)
        return {
            "retrieval": {"mode": "test"},
            "candidates": [],
            "matchingPolicy": _matching_policy("resource"),
        }

    async def query_sessions(self, **request: Any) -> dict[str, Any]:
        self.calls.append("query_sessions")
        raise AssertionError("anonymous session queries must not reach the platform")

    async def persist(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append("persist")
        self.persist_payload = payload
        return {
            "conversation": {"id": payload["conversationId"]},
            "assistantTurn": {"id": "55555555-5555-4555-8555-555555555555"},
            "graphRunId": payload["graphRunId"],
            "recommendationRunId": None,
        }

    async def mark_graph_run_failed(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append("mark_graph_run_failed")
        return {"ok": True}


def _actor(*, authenticated: bool = False) -> dict[str, Any]:
    return {
        "type": "user" if authenticated else "guest",
        "authenticated": authenticated,
        "surface": "dashboard",
    }


def _run(
    *,
    provider: ScriptedCommandProvider,
    platform: ScriptedPlatform,
    message: str,
) -> dict[str, Any]:
    return asyncio.run(
        run_simple_pipeline(
            provider=provider,
            platform_client=platform,  # type: ignore[arg-type]
            conversation_id=CONVERSATION_ID,
            user_message=message,
            actor=_actor(authenticated=platform.authenticated),
        )
    )


def _respond() -> tuple[str, dict[str, Any]]:
    return _decision(
        move="respond",
        state=_state(),
        thread_action="side_turn",
    )


def _find_mentor() -> tuple[str, dict[str, Any]]:
    return _decision(
        move="find_support",
        state=_state(),
        support_types=["mentor"],
        turn_goal="The user wants help learning data science.",
    )


def _find_resources() -> tuple[str, dict[str, Any]]:
    return _decision(
        move="find_support",
        state=_state(),
        support_types=["file", "url"],
        turn_goal="The user wants data science learning material.",
    )


def _empty_brief() -> dict[str, Any]:
    return {
        "topics": [],
        "subject_context": [],
        "goals": [],
        "must_have": [],
        "nice_to_have": [],
        "avoid": [],
        "level": "",
        "location": "",
        "language": "",
        "budget": "",
        "urgency": "",
    }


def _session(*, mode: str = "summary") -> dict[str, Any]:
    return {
        "mode": mode,
        "session_id": "",
        "mentor_user_ids": [],
        "mentor_name_query": "",
        "topic_query": "",
        "statuses": [],
        "temporal_scope": "all",
        "date_from": "",
        "date_to": "",
        "sort_order": "chronological",
        "limit": 3,
        "cursor": "",
    }


def _decision(
    *,
    move: str,
    state: dict[str, Any] | None = None,
    requested_information: list[dict[str, str]] | None = None,
    support_types: list[str] | None = None,
    turn_goal: str | None = None,
    thread_action: str = "continue_active",
    target_thread_id: str = "",
    pending_action: str = "keep",
    frame_relation: str | None = None,
    context_scope: str = "preserve",
    interaction_signals: list[str] | None = None,
    pending_operation: str | None = None,
    pending_answers: list[dict[str, str]] | None = None,
    request_basis: str | None = None,
    offered_capability: str | None = None,
) -> tuple[str, dict[str, Any]]:
    payload: dict[str, Any] = {
        "state": state or _state(),
        "thread_action": thread_action,
        "target_thread_id": target_thread_id,
        "pending_action": pending_action,
        "context_scope": context_scope,
    }
    if turn_goal:
        payload["turn_goal"] = turn_goal
    if frame_relation:
        payload["frame_relation"] = frame_relation
    if interaction_signals is not None:
        payload["interaction_signals"] = interaction_signals
    if pending_operation is not None:
        payload["pending_operation"] = pending_operation
    if pending_answers is not None:
        payload["pending_answers"] = pending_answers
    if request_basis is not None:
        payload["request_basis"] = request_basis
    if offered_capability is not None:
        payload["offered_capability"] = offered_capability
    if move == "ask":
        payload["requested_information"] = requested_information or []
    elif move == "find_support":
        payload["support_types"] = support_types or []
    return move, payload


def _direct_reply(response: str) -> dict[str, str]:
    return {"response": response}


def _route_name(name: str, arguments: dict[str, Any]) -> str:
    if name != "find_support":
        return name
    return "find_mentors" if "mentor" in arguments["support_types"] else "find_content"


def _data_science_support_plan(
    *,
    content_types: list[str] | None = None,
) -> dict[str, Any]:
    plan: dict[str, Any] = {
        "search_mode": "goal_anchored",
        "brief": {
            **_empty_brief(),
            "topics": ["data science"],
            "goals": ["learn data science"],
            "level": "beginner",
        },
    }
    if content_types is not None:
        plan["content_types"] = content_types
    return plan


def test_direct_conversation_uses_one_terminal_command_without_platform_reads() -> None:
    provider = ScriptedCommandProvider(
        [_respond()],
        replies=[_direct_reply("Hi. I'm here.")],
    )
    platform = ScriptedPlatform()

    result = _run(provider=provider, platform=platform, message="Hi")

    assert result["responseBlocks"] == [
        {"type": "soft_response", "content": "Hi. I'm here."}
    ]
    assert "get_expert_candidates" not in platform.calls
    assert "get_resource_candidates" not in platform.calls
    assert len(provider.tool_payloads) == 1
    assert len(provider.execution_payloads) == 1
    assert result["traceMetadata"]["compiledTurn"]["action"] == "respond"
    assert result["traceMetadata"]["agentCommand"]["name"] == "message"
    assert result["traceMetadata"]["dialogueController"]["move"] == "respond"
    assert provider.tool_sets == [["respond", "ask"]]
    assert provider.execution_payloads[0]["selected_move"] == "message"
    assert provider.execution_payloads[0]["turn_goal"] == (
        "Complete the selected message move for the user."
    )
    assert provider.structured_payloads[0]["current_message"] == "Hi"


def test_direct_reply_length_is_a_quality_concern_not_a_protocol_failure() -> None:
    message = "A" * 1_201
    provider = ScriptedCommandProvider(
        [_respond()],
        replies=[_direct_reply(message)],
    )

    result = _run(
        provider=provider,
        platform=ScriptedPlatform(),
        message="Help me think this through.",
    )

    assert result["responseBlocks"] == [
        {"type": "soft_response", "content": message}
    ]


def test_terminal_question_in_respond_is_realized_as_typed_ask() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(move="respond", state=_state()),
            _decision(
                move="ask",
                state=_state(),
                requested_information=[
                    {"key": "priority", "description": "The user's priority"}
                ],
            ),
        ],
        replies=[
            _direct_reply("Which direction matters most?"),
            {
                "response": "We can narrow this by the outcome you value most.",
                "question": "Which outcome matters most?",
                "choices": [],
            },
        ],
    )

    result = _run(
        provider=provider,
        platform=ScriptedPlatform(),
        message="Help me choose a direction.",
    )

    assert provider.tool_sets == [["respond", "ask"], ["ask"]]
    assert result["responseBlocks"][0]["question"] == "Which outcome matters most?"


def test_question_in_ask_prefix_is_repaired_without_changing_capability() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="ask",
                state=_state(),
                requested_information=[
                    {"key": "field", "description": "The user's field"}
                ],
            ),
            _decision(
                move="ask",
                state=_state(),
                requested_information=[
                    {"key": "field", "description": "The user's field"}
                ],
            ),
        ],
        replies=[
            {
                "response": "What field are you considering?",
                "question": "Which field are you considering?",
                "choices": [],
            },
            {
                "response": "We can narrow this around the field you want to pursue.",
                "question": "Which field are you considering?",
                "choices": [],
            },
        ],
    )

    result = _run(
        provider=provider,
        platform=ScriptedPlatform(),
        message="I am considering graduate study.",
    )

    assert provider.tool_sets == [["respond", "ask"], ["ask"]]
    assert result["responseBlocks"][0]["content"].endswith("want to pursue.")


def test_exact_repeated_question_is_rephrased_without_changing_requested_keys() -> None:
    requested = [{"key": "field", "description": "The user's field"}]
    provider = ScriptedCommandProvider(
        [
            _decision(move="ask", state=_state(), requested_information=requested),
            _decision(move="ask", state=_state(), requested_information=requested),
        ],
        replies=[
            {
                "response": "We can narrow this down.",
                "question": "Which field are you considering?",
                "choices": [],
            },
            {
                "response": "A broad area is enough to start.",
                "question": "What subject area interests you most?",
                "choices": [],
            },
        ],
    )
    platform = ScriptedPlatform(
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {"type": "clarification", "question": "Which field are you considering?"}
                ],
            }
        ]
    )

    result = _run(
        provider=provider,
        platform=platform,
        message="I am still not sure.",
    )

    assert provider.tool_sets == [["respond", "ask"], ["ask"]]
    assert result["responseBlocks"][0]["question"] == (
        "What subject area interests you most?"
    )
    assert "runtime_constraint" not in provider.execution_payloads[1]
    assert result["traceMetadata"]["trajectoryValidation"]["repairUsed"] is True


def test_repeated_question_repair_exhaustion_advances_without_crashing() -> None:
    requested = [{"key": "goal", "description": "The user's primary goal"}]
    provider = ScriptedCommandProvider(
        [
            _decision(move="ask", state=_state(), requested_information=requested),
            _decision(move="ask", state=_state(), requested_information=requested),
            _decision(move="respond", state=_state()),
        ],
        replies=[
            {"question": "Which goal matters most?", "choices": []},
            {"question": "Which goal matters most?", "choices": []},
            {
                "response": (
                    "Choose the goal that changes your next decision, then prefer the path "
                    "whose downside is easier to reverse."
                ),
                "key_points": [
                    "Choose the goal that changes your next decision.",
                    "Prefer the path whose downside is easier to reverse.",
                ],
            },
        ],
    )
    platform = ScriptedPlatform(
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {"type": "clarification", "question": "Which goal matters most?"}
                ],
            }
        ]
    )

    result = _run(provider=provider, platform=platform, message="Sure.")

    assert provider.tool_sets == [
        ["respond", "ask"],
        ["ask"],
        ["respond"],
    ]
    assert result["responseBlocks"][0]["content"].endswith(
        "whose downside is easier to reverse."
    )
    assert result["traceMetadata"]["trajectoryValidation"]["repairUsed"] is True


def test_frame_gate_isolates_a_new_objective_before_realization() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="ask",
                state=_state(
                    facts=[{"key": "degree_interest", "value": "graduate study"}]
                ),
                requested_information=[
                    {
                        "key": "graduate_support_need",
                        "description": "The kind of graduate-study guidance needed",
                    }
                ],
                thread_action="continue_active",
                frame_relation="start_new",
                pending_action="keep",
                turn_goal="Explore graduate study with suitable human guidance.",
            )
        ],
        replies=[
            {
                "response": "Graduate study is a separate direction.",
                "question": "What kind of graduate-study guidance would help most?",
                "choices": [],
            }
        ],
    )
    platform = ScriptedPlatform(
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {"type": "insight", "content": "Here is the prior direction."}
                ],
            }
        ],
        signal_snapshot={
            "conversation_summary": "Pursue a physical training objective.",
            "training_goal": "build strength",
        },
    )

    result = _run(
        provider=provider,
        platform=platform,
        message="I am considering graduate study.",
    )

    realization = provider.execution_payloads[0]
    capability = provider.route_payloads[0]
    assert "training_goal" not in capability.get("signal_snapshot", {})
    assert realization["selected_thread_action"] == "start_new"
    assert "training_goal" not in realization.get("signal_snapshot", {})
    assert result["traceMetadata"]["agentRoute"]["thread_action"] == "start_new"
    agent_step = next(
        item
        for item in result["traceMetadata"]["nodeTraces"]
        if item["node"] == "agent_step"
    )
    assert agent_step["summary"]["frameDecision"] == {
        "relation": "start_new",
        "contextScope": "preserve",
        "selectedThreadAction": "start_new",
        "targetThreadId": None,
        "interactionSignals": ["substantive"],
        "pendingOperation": "none",
        "pendingAnswers": [],
        "reason": "model_decision",
        "normalizationReasons": [],
        "normalized": False,
    }


def test_command_context_does_not_duplicate_the_current_user_turn() -> None:
    packed = pack_agent_command_context(
        user_message="Current message",
        current_turn_id="current-turn",
        phase="discovery",
        turns=[
            {"id": "prior-turn", "actor": "user", "inputText": "Earlier message"},
            {"id": "current-turn", "actor": "user", "inputText": "Current message"},
        ],
        signal_snapshot={},
        pending_interaction=None,
        memory_items=[],
    )

    assert packed.payload["user_message"] == "Current message"
    assert packed.payload["prior_turn_count"] == 1
    assert packed.payload["recent_turns"] == [
        {"actor": "user", "inputText": "Earlier message"}
    ]


def test_immediate_exchange_excludes_turns_from_an_older_frame() -> None:
    turns = [
        {"id": "old-user", "actor": "user", "inputText": "Older objective"},
        {
            "id": "old-assistant",
            "actor": "assistant",
            "responseBlocks": [{"type": "insight", "content": "Older reply"}],
        },
        {"id": "new-user", "actor": "user", "inputText": "New objective"},
        {
            "id": "new-assistant",
            "actor": "assistant",
            "responseBlocks": [{"type": "insight", "content": "New reply"}],
        },
        {"id": "current", "actor": "user", "inputText": "Reaction"},
    ]

    assert _immediate_prior_exchange({"turns": turns}, "current") == turns[2:4]


def test_clarify_decision_allows_multiple_material_information_needs() -> None:
    _, payload = _decision(
        move="ask",
        requested_information=[
            {"key": "outcome", "description": "The desired outcome"},
            {"key": "blocker", "description": "The current blocker"},
        ],
    )
    command = AskCommand.model_validate(
        {
            **{
                key: value
                for key, value in payload.items()
                if key
                not in {"thread_action", "target_thread_id", "pending_action"}
            },
            "response": "",
            "question": "Which two details matter?",
            "choices": [],
        }
    )

    assert len(command.requested_information) == 2


def test_content_types_belong_only_to_the_specialized_content_plan() -> None:
    assert set(FindSupportCommand.model_fields) == {"state", "support_family"}

    with pytest.raises(ValueError):
        ContentSearchPlan.model_validate(
            {
                **_data_science_support_plan(content_types=[]),
            }
        )


def test_support_on_a_new_topic_is_not_rejected_as_a_pacing_violation() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="find_support",
                state=_state(),
                support_types=["mentor"],
                thread_action="start_new",
                turn_goal="The user's brother wants to begin animation.",
            ),
        ],
        replies=[{"message": "This is the strongest grounded support I found."}],
        support_plans=[_data_science_support_plan()],
    )
    platform = ScriptedPlatform(expert_candidates=[_expert_candidate()])

    result = _run(
        provider=provider,
        platform=platform,
        message="My brother wants help getting started with animation.",
    )

    assert "get_expert_candidates" in platform.calls
    assert platform.expert_requests[0]["semantic_query"] == (
        "data science. learn data science."
    )
    composer_payload = next(
        payload
        for payload in provider.structured_payloads
        if payload.get("selected_move") == "recommend_support"
    )
    mentor_evidence = composer_payload["tool_results"][0]["selected_mentors"][0]
    assert mentor_evidence["about"] == (
        "Guides beginners through data science projects and career choices."
    )
    assert mentor_evidence["matched_terms"] == ["data science"]
    assert result["traceMetadata"]["trajectoryValidation"]["repairUsed"] is False
    assert result["traceMetadata"]["agentCommand"]["name"] == "find_mentors"


def test_new_topic_archives_prior_thread_without_carrying_its_facts() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="respond",
                state=_state(
                    facts=[{"key": "subject", "value": "animation"}],
                ),
                thread_action="start_new",
                turn_goal="The user's brother wants to explore animation.",
            )
        ],
        replies=[_direct_reply("Animation is a separate direction we can explore.")],
    )
    platform = ScriptedPlatform(
        signal_snapshot={
            "conversation_summary": "The user is comparing engineering and product roles.",
            "career_preference": "customer-facing work",
        }
    )

    _run(
        provider=provider,
        platform=platform,
        message="Separately, my brother wants to learn animation.",
    )

    assert platform.persist_payload is not None
    snapshot = platform.persist_payload["stateUpdates"]["signalSnapshot"]
    assert snapshot["subject"] == "animation"
    assert snapshot["conversation_summary"] == (
        "The user's brother wants to explore animation."
    )
    assert snapshot["conversation_thread_id"]
    assert len(snapshot["conversation_threads"]) == 1
    archived = snapshot["conversation_threads"][0]
    assert archived["summary"] == (
        "The user is comparing engineering and product roles."
    )
    assert archived["facts"] == {"career_preference": "customer-facing work"}


def test_resume_thread_restores_its_facts_and_suspends_the_current_thread() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="respond",
                state=_state(
                    facts=[
                        {"key": "canonical_domains", "value": ["backend reliability"]},
                        {"key": "goal", "value": "promotion case visibility"},
                    ],
                ),
                thread_action="resume_thread",
                target_thread_id="promotion-thread",
                turn_goal="Making backend reliability impact visible for promotion.",
            )
        ],
        replies=[_direct_reply("Let's return to the promotion case.")],
    )
    platform = ScriptedPlatform(
        signal_snapshot={
            "conversation_thread_id": "study-thread",
            "conversation_summary": "Comparing postgraduate study with continuing work.",
            "geography": ["Australia"],
            "goal": "evaluate a master's degree",
            "conversation_threads": [
                {
                    "id": "promotion-thread",
                    "summary": "Making backend reliability impact visible for promotion.",
                    "facts": {
                        "canonical_domains": ["backend reliability"],
                        "goal": "promotion case visibility",
                    },
                }
            ],
        }
    )

    _run(
        provider=provider,
        platform=platform,
        message="Back to my promotion case and the reliability work.",
    )

    assert platform.persist_payload is not None
    snapshot = platform.persist_payload["stateUpdates"]["signalSnapshot"]
    assert snapshot["conversation_thread_id"] == "promotion-thread"
    assert snapshot["goal"] == "promotion case visibility"
    assert "geography" not in snapshot
    assert snapshot["conversation_threads"] == [
        {
            "id": "study-thread",
            "summary": "Comparing postgraduate study with continuing work.",
            "facts": {
                "geography": ["Australia"],
                "goal": "evaluate a master's degree",
            },
        }
    ]
    realization = provider.execution_payloads[0]
    assert realization["conversation_summary"] == (
        "Making backend reliability impact visible for promotion."
    )
    assert realization["signal_snapshot"]["goal"] == "promotion case visibility"
    assert "geography" not in realization["signal_snapshot"]
    assert "suspended_threads" not in realization


def test_resume_applies_pending_transition_before_switching_frames() -> None:
    current_pending = {
        "pending_interaction_id": "study-pending",
        "target_flow": "goal_companion",
        "original_question_text": "Which degree matters most?",
        "requested_information": [
            {"key": "degree", "description": "The degree being considered"}
        ],
        "created_turn_id": "turn-1",
        "expires_after_turns": 4,
        "turns_elapsed": 0,
    }
    resumed_pending = {
        "pending_interaction_id": "promotion-pending",
        "target_flow": "goal_companion",
        "original_question_text": "Which impact is least visible?",
        "requested_information": [
            {"key": "hidden_impact", "description": "The least visible impact"}
        ],
        "created_turn_id": "turn-2",
        "expires_after_turns": 4,
        "turns_elapsed": 0,
    }
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="respond",
                state=_state(
                    facts=[{"key": "goal", "value": "promotion visibility"}],
                ),
                thread_action="resume_thread",
                target_thread_id="promotion-thread",
                pending_action="clear",
                turn_goal="Making backend reliability impact visible for promotion.",
            )
        ],
        replies=[_direct_reply("Let's return to making that impact visible.")],
    )
    platform = ScriptedPlatform(
        signal_snapshot={
            "conversation_thread_id": "study-thread",
            "conversation_summary": "Choosing a postgraduate degree.",
            "goal": "choose a degree",
            PENDING_INTERACTION_KEY: current_pending,
            "conversation_threads": [
                {
                    "id": "promotion-thread",
                    "summary": "Making backend reliability impact visible for promotion.",
                    "facts": {"goal": "promotion visibility"},
                    PENDING_INTERACTION_KEY: resumed_pending,
                }
            ],
        }
    )

    result = _run(
        provider=provider,
        platform=platform,
        message="Drop the degree question. Back to my promotion case.",
    )

    assert platform.persist_payload is not None
    snapshot = platform.persist_payload["stateUpdates"]["signalSnapshot"]
    assert snapshot[PENDING_INTERACTION_KEY]["pending_interaction_id"] == (
        "promotion-pending"
    )
    archived = snapshot["conversation_threads"][0]
    assert archived["id"] == "study-thread"
    assert PENDING_INTERACTION_KEY not in archived
    pending_resolution = result["traceMetadata"]["pendingResolution"]
    assert pending_resolution["status"] == "interrupt"
    assert pending_resolution["transition"] == "resumed"
    assert pending_resolution["previousPendingInteractionId"] == "study-pending"
    assert pending_resolution["currentPendingInteractionId"] == "promotion-pending"


def test_side_turn_preserves_pending_state_but_hides_it_from_realization() -> None:
    pending = {
        "pending_interaction_id": "pending-1",
        "target_flow": "goal_companion",
        "original_question_text": "Which path gives you more energy?",
        "requested_information": [
            {"key": "preferred_path", "description": "The preferred career path"}
        ],
        "created_turn_id": "turn-1",
        "expires_after_turns": 4,
        "turns_elapsed": 0,
    }
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="respond",
                state={
                    "facts": [{"key": "joke_topic", "value": "caching"}],
                    "remember_goal": True,
                    "is_correction": True,
                },
                thread_action="side_turn",
                interaction_signals=["social"],
                turn_goal="Tell the user one quick programming joke.",
            )
        ],
        replies=[_direct_reply("Why did the developer go broke? They used up all their cache.")],
    )
    platform = ScriptedPlatform(
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {"type": "clarification", "question": pending["original_question_text"]}
                ],
            }
        ],
        signal_snapshot={
            "conversation_thread_id": "career-thread",
            "conversation_summary": "Choosing between engineering and product.",
            "goal": "choose a career path",
            PENDING_INTERACTION_KEY: pending,
        },
    )

    result = _run(
        provider=provider,
        platform=platform,
        message="Before I answer, tell me a quick joke.",
    )

    assert platform.persist_payload is not None
    snapshot = platform.persist_payload["stateUpdates"]["signalSnapshot"]
    assert snapshot[PENDING_INTERACTION_KEY]["pending_interaction_id"] == "pending-1"
    assert snapshot["goal"] == "choose a career path"
    assert "joke_topic" not in snapshot
    assert len(snapshot["conversation_threads"]) == 1
    recent_side = snapshot["conversation_threads"][0]
    assert recent_side["summary"] == "Tell the user one quick programming joke."
    assert recent_side["facts"] == {}
    assert recent_side["transient"] is True
    realization = provider.execution_payloads[0]
    assert provider.route_payloads[0]["interaction_signals"] == ["social"]
    assert realization["interaction_signals"] == ["social"]
    assert "pending_interaction" not in realization
    assert realization["recent_turns"] == [
        {
            "actor": "assistant",
            "assistantVisibleSummary": pending["original_question_text"],
        }
    ]
    assert "conversation_summary" not in realization
    assert "signal_snapshot" not in realization
    assert "suspended_threads" not in realization
    assert result["traceMetadata"]["pendingResolution"]["transition"] == "preserved"
    assert result["traceMetadata"]["turnPolicy"]["memory_evaluation_requested"] is False
    assert result["traceMetadata"]["dialogueController"]["state"]["is_correction"] is True
    assert result["traceMetadata"]["conversationAct"] == "correction"


def test_feedback_only_turn_cannot_retrieve_or_open_another_question() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="respond",
                state={**_state(), "is_correction": True},
                interaction_signals=["assistant_feedback"],
                turn_goal="Repair the interaction without inventing another objective.",
            )
        ],
        replies=[_direct_reply("I misread what you needed there.")],
    )
    platform = ScriptedPlatform(
        signal_snapshot={
            "conversation_thread_id": "career-thread",
            "conversation_summary": "Choose a career direction.",
        }
    )

    result = _run(
        provider=provider,
        platform=platform,
        message="That did not help.",
    )

    assert provider.route_tool_sets == [["message"]]
    assert provider.tool_sets == [["respond"]]
    assert result["traceMetadata"]["conversationAct"] == "correction"
    assert "get_expert_candidates" not in platform.calls
    assert "get_resource_candidates" not in platform.calls


def test_explicit_exit_is_the_only_non_substantive_pause_authority() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="pause",
                interaction_signals=["exit"],
                turn_goal="Close the conversation because the user asked to stop.",
            )
        ],
        replies=[{"message": "We can stop here."}],
    )
    platform = ScriptedPlatform(
        signal_snapshot={
            "conversation_thread_id": "career-thread",
            "conversation_summary": "Choose a career direction.",
        }
    )

    result = _run(provider=provider, platform=platform, message="Stop here for now.")

    assert provider.route_tool_sets == [["message", "pause"]]
    assert result["responseBlocks"] == [
        {"type": "soft_response", "content": "We can stop here."}
    ]


def test_substantive_objective_can_only_ask_or_transition_to_a_mentor() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="ask",
                interaction_signals=["substantive"],
                requested_information=[
                    {
                        "key": "support_need",
                        "description": "The kind of human guidance the user needs",
                    }
                ],
                turn_goal="Become a bodybuilder with suitable human guidance.",
            )
        ],
        replies=[
            {
                "response": "The useful support depends on where you feel least certain.",
                "question": "Do you most need help with training, nutrition, or accountability?",
                "choices": [],
            }
        ],
    )
    platform = ScriptedPlatform(
        signal_snapshot={
            "conversation_thread_id": "fitness-thread",
            "conversation_summary": "Become a bodybuilder.",
        }
    )

    result = _run(
        provider=provider,
        platform=platform,
        message="I can train four days a week.",
    )

    assert provider.route_payloads[0]["platform_authority"][
        "guided_transition_capabilities"
    ] == ["find_mentors"]
    assert provider.tool_sets == [["ask"]]
    assert result["responseBlocks"] == [
        {
            "type": "clarification",
            "content": "The useful support depends on where you feel least certain.",
            "question": "Do you most need help with training, nutrition, or accountability?",
            "actions": [],
        }
    ]


def test_replacing_active_scope_discards_abandoned_constraints() -> None:
    pending = {
        "pending_interaction_id": "pending-1",
        "target_flow": "expert_matching",
        "resolution_mode": "action",
        "authorized_capability": "find_mentors",
        "original_question_text": "Broaden the bodybuilding search?",
        "requested_information": [
            {
                "key": "support_broadening",
                "description": "Whether to broaden the mentor search",
            }
        ],
        "created_turn_id": "turn-1",
        "expires_after_turns": 4,
        "turns_elapsed": 1,
    }
    snapshot, selected_pending, resolution = _prepare_agent_thread_transition(
        {
            "conversation_thread_id": "fitness-thread",
            "conversation_summary": "Find a bodybuilding mentor.",
            "specialty": "bodybuilding",
            "focus": "fitness",
            PENDING_INTERACTION_KEY: pending,
        },
        AgentRouteDecision(
            move="message",
            turn_goal="Find personal-growth guidance.",
            thread_action="continue_active",
            context_scope="replace",
            target_thread_id="",
            pending_action="clear",
        ),
    )

    assert snapshot == {"conversation_thread_id": "fitness-thread"}
    assert selected_pending is None
    assert resolution["status"] == "interrupt"
    assert not SimpleContextContinuity(
        relation="replaces_active_context"
    ).carry_prior_context


def test_substantive_intent_cannot_be_discarded_by_a_coexisting_exit_signal() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="ask",
                interaction_signals=["substantive", "exit"],
                requested_information=[
                    {"key": "goal", "description": "The user's study goal"}
                ],
                turn_goal="Pursue a computer science master's degree.",
            )
        ],
        replies=[
            {
                "response": "I understand you mean you want to pursue the degree.",
                "question": "What kind of guidance would help most with that decision?",
                "choices": [],
            }
        ],
    )
    platform = ScriptedPlatform(
        signal_snapshot={
            "conversation_thread_id": "study-thread",
            "conversation_summary": "Pursue a computer science master's degree.",
        }
    )

    _run(provider=provider, platform=platform, message="I just want to go.")

    assert provider.route_tool_sets == [
        ["message", "find_mentors", "find_content", "query_sessions"]
    ]
    assert provider.tool_sets == [["ask"]]


def test_frame_signal_remains_authoritative_when_realization_marks_correction() -> None:
    pending = {
        "pending_interaction_id": "pending-1",
        "target_flow": "goal_companion",
        "resolution_mode": "information",
        "original_question_text": "Which field are you considering?",
        "requested_information": [
            {"key": "field", "description": "The field being considered"}
        ],
        "created_turn_id": "turn-1",
        "expires_after_turns": 4,
        "turns_elapsed": 0,
    }
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="ask",
                state={**_state(), "is_correction": True},
                requested_information=pending["requested_information"],
                interaction_signals=["substantive"],
                pending_operation="unresolved",
                turn_goal="Repair the interaction.",
            ),
            _decision(
                move="ask",
                state={**_state(), "is_correction": True},
                requested_information=pending["requested_information"],
                interaction_signals=["substantive"],
                pending_operation="unresolved",
                turn_goal="Repair the interaction.",
            ),
        ],
        replies=[
            {
                "response": "I moved too quickly there.",
                "question": "Which field are you considering?",
                "choices": [],
            },
            {
                "response": "Let me make that easier to answer.",
                "question": "Which area are you leaning toward, even tentatively?",
                "choices": [],
            },
        ],
    )
    platform = ScriptedPlatform(
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {"type": "clarification", "question": pending["original_question_text"]}
                ],
            }
        ],
        signal_snapshot={
            "conversation_thread_id": "study-thread",
            "conversation_summary": "Explore graduate study.",
            PENDING_INTERACTION_KEY: pending,
        },
    )

    result = _run(provider=provider, platform=platform, message="That was not helpful.")

    assert provider.tool_sets == [["respond", "ask"], ["ask"]]
    repair_payload = provider.execution_payloads[1]
    assert repair_payload["interaction_signals"] == ["substantive"]
    assert repair_payload["recent_turns"] == [
        {
            "actor": "assistant",
            "assistantVisibleSummary": pending["original_question_text"],
        }
    ]
    assert "runtime_constraint" not in repair_payload
    assert repair_payload["conversation_summary"] == "Explore graduate study."
    assert repair_payload["pending_interaction"] == {
        "target_flow": "goal_companion",
        "resolution_mode": "information",
        "original_question_text": "Which field are you considering?",
        "requested_information": pending["requested_information"],
        "turns_elapsed": 1,
        "expires_after_turns": 4,
    }
    assert result["responseBlocks"] == [
        {
            "type": "clarification",
            "content": "Let me make that easier to answer.",
            "question": "Which area are you leaning toward, even tentatively?",
            "actions": [],
        }
    ]
    assert platform.persist_payload is not None
    snapshot = platform.persist_payload["stateUpdates"]["signalSnapshot"]
    assert snapshot[PENDING_INTERACTION_KEY]["pending_interaction_id"] == "pending-1"
    assert result["traceMetadata"]["trajectoryValidation"]["repairUsed"] is True
    assert result["traceMetadata"]["conversationAct"] == "correction"


def test_feedback_cannot_replace_an_unresolved_pending_question() -> None:
    pending = {
        "pending_interaction_id": "pending-broadening",
        "target_flow": "resource_search",
        "resolution_mode": "action",
        "authorized_capability": "find_content",
        "original_question_text": "Should I broaden the resource search?",
        "requested_information": [
            {
                "key": "support_broadening",
                "description": "Whether to broaden the resource search",
            }
        ],
        "created_turn_id": "turn-1",
        "expires_after_turns": 4,
        "turns_elapsed": 0,
    }
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="ask",
                requested_information=[
                    {
                        "key": "preferred_resource_type",
                        "description": "The user's preferred resource type",
                    }
                ],
                interaction_signals=["assistant_feedback", "substantive"],
                pending_operation="unresolved",
                turn_goal="Repair the unhelpful suggestion.",
            ),
            _decision(
                move="respond",
                interaction_signals=["assistant_feedback", "substantive"],
                pending_operation="unresolved",
                turn_goal="Repair the unhelpful suggestion.",
            ),
        ],
        replies=[
            {
                "response": "I pushed an unhelpful direction.",
                "question": "What resource type would be useful?",
                "choices": [],
            },
            _direct_reply("You're right; that direction was not useful."),
        ],
    )
    platform = ScriptedPlatform(
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {
                        "type": "clarification",
                        "question": pending["original_question_text"],
                    }
                ],
            }
        ],
        signal_snapshot={
            "conversation_thread_id": "study-thread",
            "conversation_summary": "Find a useful application resource.",
            PENDING_INTERACTION_KEY: pending,
        },
    )

    result = _run(provider=provider, platform=platform, message="This is useless.")

    assert provider.tool_sets == [["respond", "ask"], ["respond"]]
    assert result["responseBlocks"] == [
        {"type": "insight", "content": "You're right; that direction was not useful."}
    ]
    assert result["traceMetadata"]["trajectoryValidation"]["repairUsed"] is True


def test_recent_side_frame_can_be_promoted_without_contaminating_active_facts() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="respond",
                state=_state(
                    facts=[{"key": "subject", "value": "animation"}],
                ),
                thread_action="resume_thread",
                target_thread_id="recent-side",
                turn_goal="The user's brother is exploring animation.",
            )
        ],
        replies=[_direct_reply("Animation can be explored as its own direction.")],
    )
    platform = ScriptedPlatform(
        signal_snapshot={
            "conversation_thread_id": "career-thread",
            "conversation_summary": "Choosing between engineering and product.",
            "goal": "choose a career path",
            "conversation_threads": [
                {
                    "id": "recent-side",
                    "summary": "Help the user's brother explore animation.",
                    "facts": {},
                    "transient": True,
                }
            ],
        }
    )

    _run(
        provider=provider,
        platform=platform,
        message="He is most interested in animation.",
    )

    assert platform.persist_payload is not None
    snapshot = platform.persist_payload["stateUpdates"]["signalSnapshot"]
    assert snapshot["conversation_thread_id"] == "recent-side"
    assert snapshot["subject"] == "animation"
    assert "goal" not in snapshot
    assert snapshot["conversation_threads"] == [
        {
            "id": "career-thread",
            "summary": "Choosing between engineering and product.",
            "facts": {"goal": "choose a career path"},
        }
    ]


def test_side_session_references_belong_to_the_recent_side_frame() -> None:
    active_references = {"query_mode": "summary", "items": []}
    snapshot = _snapshot_with_session_references(
        {
            "conversation_thread_id": "career-thread",
            "conversation_summary": "Choosing between engineering and product.",
            RECENT_SESSION_REFERENCES_KEY: active_references,
            "conversation_threads": [
                {
                    "id": "recent-side",
                    "summary": "Check the user's upcoming sessions.",
                    "facts": {},
                    "transient": True,
                }
            ],
        },
        {
            "mode": "summary",
            "summary": {
                "upcomingSessions": [
                    {
                        "sessionId": "session-1",
                        "mentorName": "A Mentor",
                        "status": "scheduled",
                    }
                ]
            },
        },
        AgentRouteDecision(
            move="query_sessions",
            turn_goal="Check the user's upcoming sessions.",
            thread_action="side_turn",
            context_scope="preserve",
            target_thread_id="",
            pending_action="keep",
        ),
    )

    assert snapshot[RECENT_SESSION_REFERENCES_KEY] == active_references
    side_references = snapshot["conversation_threads"][0][
        RECENT_SESSION_REFERENCES_KEY
    ]
    assert side_references["query_mode"] == "summary"
    assert side_references["items"][0]["session_id"] == "session-1"


def test_correction_can_start_a_new_frame_without_changing_capability() -> None:
    correction_state = {
        "facts": [
            {"key": "subject", "value": "data science project"},
            {"key": "support_type", "value": "mentor"},
        ],
        "remember_goal": False,
        "is_correction": True,
    }
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="find_support",
                state=correction_state,
                support_types=["mentor"],
                thread_action="start_new",
                turn_goal="Find people who can review the user's project.",
            ),
        ],
        replies=[{"message": "This mentor can review the project."}],
        support_plans=[_data_science_support_plan()],
    )
    platform = ScriptedPlatform(
        expert_candidates=[_expert_candidate()],
        signal_snapshot={
            "conversation_thread_id": "project-thread",
            "conversation_summary": "Find help improving the user's project.",
            "subject": "data science project",
        }
    )

    result = _run(
        provider=provider,
        platform=platform,
        message="Actually, show me people who can review the project.",
    )

    assert provider.route_tool_sets == [
        ["message", "find_mentors", "find_content", "query_sessions", "pause"]
    ]
    assert platform.calls.count("get_expert_candidates") == 1
    assert platform.persist_payload is not None
    snapshot = platform.persist_payload["stateUpdates"]["signalSnapshot"]
    assert snapshot["conversation_thread_id"] != "project-thread"
    assert snapshot["subject"] == "data science project"
    assert snapshot["support_type"] == "mentor"
    assert snapshot["conversation_threads"] == [
        {
            "id": "project-thread",
            "summary": "Find help improving the user's project.",
            "facts": {"subject": "data science project"},
        }
    ]
    assert result["traceMetadata"]["trajectoryValidation"]["repairUsed"] is False
    assert result["traceMetadata"]["agentCommand"]["name"] == "find_mentors"
    assert result["traceMetadata"]["agentRoute"]["thread_action"] == "start_new"


def test_conversation_progress_skips_side_turns_and_stops_at_frame_boundary() -> None:
    clarification = {
        "actor": "assistant",
        "responseBlocks": [
            {
                "type": "clarification",
                "question": "Which path matters most?",
                "actions": [{"label": "Product", "message": "Product"}],
            }
        ],
        "traceMetadata": {
            "agentRoute": {"thread_action": "start_new"},
        },
    }
    side_turn = {
        "actor": "assistant",
        "responseBlocks": [{"type": "soft_response", "content": "A quick aside."}],
        "traceMetadata": {
            "agentRoute": {"thread_action": "side_turn"},
        },
    }
    older_other_frame = {
        "actor": "assistant",
        "responseBlocks": [
            {
                "type": "clarification",
                "question": "Which country?",
                "actions": [{"label": "Australia", "message": "Australia"}],
            }
        ],
        "traceMetadata": {
            "agentRoute": {"thread_action": "continue_active"},
        },
    }

    progress = _conversation_progress(
        {"turns": [older_other_frame, clarification, side_turn]}
    )

    assert progress == {
        "consecutiveClarificationTurns": 1,
        "choicesPresentedLastTurn": True,
        "choicesPreviouslyPresented": True,
        "frameworkPresentedLastTurn": False,
    }


def test_side_turn_cannot_create_a_pending_question() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="ask",
                state=_state(),
                requested_information=[
                    {"key": "aside", "description": "More detail about the aside"}
                ],
                thread_action="side_turn",
            ),
            _decision(
                move="respond",
                state=_state(),
                thread_action="side_turn",
            ),
        ],
        replies=[_direct_reply("That aside does not change what we were working on.")],
    )
    platform = ScriptedPlatform(
        signal_snapshot={
            "conversation_thread_id": "career-thread",
            "conversation_summary": "Choosing between engineering and product.",
            "goal": "choose a career path",
        }
    )

    result = _run(
        provider=provider,
        platform=platform,
        message="Quick unrelated thought before we continue.",
    )

    assert provider.tool_sets == [["respond", "ask"], ["respond"]]
    assert result["traceMetadata"]["trajectoryValidation"]["repairUsed"] is True
    assert result["traceMetadata"]["pendingResolution"]["transition"] == "none"


def test_typed_pending_answer_is_applied_before_realization() -> None:
    pending = {
        "pending_interaction_id": "pending-1",
        "target_flow": "goal_companion",
        "original_question_text": "Which path gives you more energy?",
        "requested_information": [
            {"key": "preferred_path", "description": "The preferred career path"}
        ],
        "created_turn_id": "turn-1",
        "expires_after_turns": 4,
        "turns_elapsed": 0,
    }
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="respond",
                state=_state(),
                pending_operation="answer",
                pending_answers=[{"key": "preferred_path", "value": "product"}],
                turn_goal="Choosing between engineering and product.",
            ),
        ],
        replies=[
            _direct_reply("Product is the stronger direction to explore first."),
        ],
    )
    platform = ScriptedPlatform(
        signal_snapshot={
            "conversation_thread_id": "career-thread",
            "conversation_summary": "Choosing between engineering and product.",
            PENDING_INTERACTION_KEY: pending,
            "conversation_threads": [
                {
                    "id": "recent-side",
                    "summary": "Tell the user one quick joke.",
                    "facts": {},
                    "transient": True,
                }
            ],
        }
    )

    result = _run(
        provider=provider,
        platform=platform,
        message="Product work gives me more energy.",
    )

    assert platform.persist_payload is not None
    snapshot = platform.persist_payload["stateUpdates"]["signalSnapshot"]
    assert PENDING_INTERACTION_KEY not in snapshot
    assert "conversation_threads" not in snapshot
    assert snapshot["preferred_path"] == "product"
    assert result["traceMetadata"]["pendingResolution"]["status"] == "answered"
    assert result["traceMetadata"]["pendingResolution"]["transition"] == "closed"
    assert result["traceMetadata"]["trajectoryValidation"]["repairUsed"] is False


def test_support_command_executes_retrieval_then_returns_results_to_agent() -> None:
    provider = ScriptedCommandProvider(
        [_find_mentor()],
        replies=[{"message": "This mentor is the strongest grounded match I found."}],
        support_plans=[_data_science_support_plan()],
    )
    platform = ScriptedPlatform(expert_candidates=[_expert_candidate()])

    result = _run(
        provider=provider,
        platform=platform,
        message="Show me a data science mentor.",
    )

    assert "get_expert_candidates" in platform.calls
    assert len(provider.tool_payloads) == 1
    assert provider.tool_sets == [["find_mentors"]]
    tool_result = provider.structured_payloads[-1]["tool_results"][0]
    assert tool_result["tool"] == "find_support"
    assert tool_result["expert_candidate_count"] == 1
    assert any(block["type"] == "expert_cards" for block in result["responseBlocks"])
    trace = result["traceMetadata"]
    assert trace["compiledTurn"]["action"] == "retrieve_experts"
    assert trace["responseValidation"]["provenance"]["toolResults"] == [
        "get_expert_candidates"
    ]


def test_prior_result_refinement_excludes_explicitly_rejected_mentor() -> None:
    rejected = _expert_candidate()
    replacement = {
        **_expert_candidate(),
        "mentorProfileId": "44444444-4444-4444-8444-444444444444",
        "mentorUserId": "mentor-user-2",
        "name": "Replacement Mentor",
    }
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="find_support",
                state={**_state(), "is_correction": True},
                support_types=["mentor"],
                request_basis="prior_results",
                turn_goal="Replace the mentor the user rejected.",
            )
        ],
        replies=[{"message": "This is a different grounded match."}],
        support_plans=[
            {
                **_data_science_support_plan(),
                "excluded_result_ids": [rejected["mentorUserId"]],
            }
        ],
    )
    platform = ScriptedPlatform(
        expert_candidates=[rejected, replacement],
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {
                        "type": "expert_cards",
                        "experts": [
                            {
                                "mentorProfileId": rejected["mentorProfileId"],
                                "mentorUserId": rejected["mentorUserId"],
                                "name": rejected["name"],
                                "title": rejected["title"],
                            }
                        ],
                    }
                ],
            }
        ],
    )

    result = _run(
        provider=provider,
        platform=platform,
        message="Not that mentor. Show me a different match.",
    )

    assert result["traceMetadata"]["selectedExpertIds"] == [
        replacement["mentorProfileId"]
    ]
    tool_call = result["traceMetadata"]["toolCalls"][0]
    assert tool_call["retrievedCandidateCount"] == 2
    assert tool_call["candidateCount"] == 1
    assert tool_call["excludedResultIds"] == [rejected["mentorProfileId"]]


def test_new_topic_result_composer_receives_only_the_selected_frame() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="find_support",
                state=_state(
                    facts=[{"key": "subject", "value": "data science"}],
                ),
                support_types=["mentor"],
                turn_goal="The user wants help learning data science.",
                thread_action="start_new",
            )
        ],
        replies=[{"message": "This mentor matches the new learning objective."}],
        support_plans=[_data_science_support_plan()],
    )
    platform = ScriptedPlatform(
        expert_candidates=[_expert_candidate()],
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {"type": "insight", "content": "Let's compare promotion paths."}
                ],
            }
        ],
        signal_snapshot={
            "conversation_thread_id": "promotion-thread",
            "conversation_summary": "Building a promotion case.",
            "goal": "earn a promotion",
        },
    )

    _run(
        provider=provider,
        platform=platform,
        message="Separately, find me a data science mentor.",
    )

    composer_payload = next(
        payload
        for payload in provider.structured_payloads
        if payload.get("selected_move") == "recommend_support"
    )
    assert composer_payload["active_thread"] == (
        "The user wants help learning data science."
    )
    assert composer_payload["grounded_facts"]["subject"] == "data science"
    assert "goal" not in composer_payload["grounded_facts"]
    assert "recent_turns" not in composer_payload


def test_no_match_returns_to_agent_for_a_grounded_broadening_question() -> None:
    provider = ScriptedCommandProvider(
        [_find_mentor()],
        support_plans=[_data_science_support_plan()],
        replies=[
            {
                "recognition": "I did not find a strong exact match.",
                "question": "Would adjacent analytics mentors help?",
                "choices": [],
                "broadened_search_plan": {
                    "search_mode": "unanchored_discovery",
                    "brief": {
                        **_empty_brief(),
                        "topics": ["data science", "analytics"],
                        "nice_to_have": ["learn data science"],
                    },
                    "excluded_result_ids": [],
                },
            }
        ],
    )
    platform = ScriptedPlatform()

    result = _run(
        provider=provider,
        platform=platform,
        message="Show me a data science mentor.",
    )

    assert [block["type"] for block in result["responseBlocks"]] == ["clarification"]
    assert "adjacent" in result["responseBlocks"][0]["question"].lower()


def test_broadening_keeps_runtime_owned_rejected_results() -> None:
    current = SupportSearchPlan.model_validate(
        {
            **_data_science_support_plan(),
            "excluded_result_ids": ["rejected-mentor"],
        }
    )
    reply = MentorBroadeningReply.model_validate(
        {
            "recognition": "I did not find a strong match.",
            "question": "Would a broader analytics mentor help?",
            "choices": [],
            "broadened_search_plan": {
                "search_mode": "unanchored_discovery",
                "brief": {
                    **_empty_brief(),
                    "topics": ["analytics"],
                },
                "excluded_result_ids": [],
            },
        }
    )

    offered = _offered_support_search_plan(
        {"support_search_plan": current},
        reply,
    )

    assert offered is not None
    assert offered.excluded_result_ids == ["rejected-mentor"]
    assert offered.brief.topics == ["analytics"]


def test_no_match_closes_after_an_accepted_broadening_finds_nothing() -> None:
    prior_plan = _data_science_support_plan(
        content_types=["course", "file", "url"]
    )
    prior_plan["excluded_result_ids"] = ["resource-1"]
    offered_plan = {
        **prior_plan,
        "search_mode": "unanchored_discovery",
        "brief": {
            **prior_plan["brief"],
            "goals": [],
            "nice_to_have": ["learn data science"],
            "level": "",
            "location": "",
            "budget": "",
            "urgency": "",
        },
    }
    pending = {
        "pending_interaction_id": "support-broadening-pending",
        "target_flow": "resource_search",
        "resolution_mode": "action",
        "authorized_capability": "find_content",
        "original_question_text": "Should I broaden the search?",
        "requested_information": [
            {
                "key": "support_broadening",
                "description": "Whether and how to broaden the support search",
            }
        ],
        "created_turn_id": "prior-turn",
        "expires_after_turns": 4,
        "turns_elapsed": 0,
    }
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="find_support",
                support_types=["course", "file", "url"],
                turn_goal="Broaden the current content search.",
                pending_action="resolved",
                request_basis="pending_action",
            )
        ],
        replies=[
            {
                "message": (
                    "I broadened the search, but there still is not a strong match "
                    "to recommend."
                )
            }
        ],
    )
    platform = ScriptedPlatform(
        signal_snapshot={
            "conversation_thread_id": "support-thread",
            "conversation_summary": "Find a suitable data science mentor.",
            PENDING_INTERACTION_KEY: pending,
        },
        turns=[
            {
                "id": "displayed-resource-turn",
                "actor": "assistant",
                "responseBlocks": [
                    {
                        "type": "resource_cards",
                        "resources": [
                            {
                                "resourceId": "resource-1",
                                "resourceType": "url",
                                "title": "Rejected resource",
                            }
                        ],
                    }
                ],
            },
            {
                "id": "prior-assistant-turn",
                "actor": "assistant",
                "responseBlocks": [
                    {
                        "type": "clarification",
                        "question": "Should I broaden the search?",
                    }
                ],
                "traceMetadata": {
                    "pendingInteraction": pending,
                    "supportSearchPlan": prior_plan,
                    "offeredSupportSearchPlan": offered_plan,
                },
            }
        ],
    )

    result = _run(
        provider=provider,
        platform=platform,
        message="Yes, broaden it.",
    )

    assert provider.route_tool_sets == [["find_content"]]
    assert result["responseBlocks"] == [
        {
            "type": "soft_response",
            "content": (
                "I broadened the search, but there still is not a strong match "
                "to recommend."
            ),
        }
    ]
    assert platform.persist_payload is not None
    snapshot = platform.persist_payload["stateUpdates"]["signalSnapshot"]
    assert PENDING_INTERACTION_KEY not in snapshot
    assert result["traceMetadata"]["pendingResolution"]["status"] == "answered"
    assert result["traceMetadata"]["pendingResolution"][
        "resolvedInformationKeys"
    ] == ["support_broadening"]
    broadened = result["traceMetadata"]["supportSearchPlan"]
    assert broadened["search_mode"] == "unanchored_discovery"
    assert broadened["brief"]["topics"] == ["data science"]
    assert broadened["brief"]["goals"] == []
    assert broadened["brief"]["nice_to_have"] == ["learn data science"]
    assert broadened["brief"]["level"] == ""
    assert broadened["content_types"] == ["course", "file", "url"]
    assert broadened["excluded_result_ids"] == ["resource-1"]


def test_unrecorded_prose_offer_cannot_authorize_platform_retrieval() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="find_support",
                support_types=["mentor"],
                turn_goal="Find bodybuilding mentors.",
                request_basis="pending_action",
            ),
            _decision(
                move="respond",
                turn_goal="Respond to the user's ambiguous agreement without a lookup.",
            ),
        ],
        replies=[
            _direct_reply(
                "I do not have a recorded action for that yet, so I will not run a search."
            )
        ],
    )
    platform = ScriptedPlatform(
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {
                        "type": "insight",
                        "content": "We can connect you with experienced mentors.",
                    }
                ],
            }
        ],
        signal_snapshot={
            "conversation_thread_id": "bodybuilding-thread",
            "conversation_summary": "The user wants to become a bodybuilder.",
        },
    )

    result = _run(provider=provider, platform=platform, message="Sure.")

    assert "get_expert_candidates" not in platform.calls
    assert provider.route_tool_sets[1] == ["message", "pause"]
    assert result["traceMetadata"]["agentRoute"]["move"] == "message"
    assert result["traceMetadata"]["trajectoryValidation"]["repairUsed"] is True


def test_support_decision_executes_only_its_selected_platform_read() -> None:
    provider = ScriptedCommandProvider(
        [_find_resources()],
        support_plans=[
            _data_science_support_plan(content_types=["file", "url"])
        ],
        replies=[
            {
                "recognition": "I did not find a strong resource match.",
                "question": "Should I broaden the topic?",
                "choices": [],
                "broadened_search_plan": {
                    "search_mode": "unanchored_discovery",
                    "brief": {
                        **_empty_brief(),
                        "topics": ["data science", "analytics"],
                        "nice_to_have": ["learn data science"],
                    },
                    "content_types": ["file", "url"],
                    "excluded_result_ids": [],
                },
            }
        ],
    )
    platform = ScriptedPlatform()

    result = _run(
        provider=provider,
        platform=platform,
        message="Find data science reading material.",
    )

    assert platform.calls.count("get_resource_candidates") == 1
    assert "get_expert_candidates" not in platform.calls
    assert platform.resource_requests[0]["allowed_resource_types"] == [
        "file",
        "url",
    ]
    assert platform.resource_requests[0]["excluded_resource_types"] == ["course"]
    assert provider.tool_sets == [["find_content"]]
    assert provider.route_tool_sets[0] == [
        "message",
        "find_mentors",
        "find_content",
        "query_sessions",
        "pause",
    ]
    assert result["traceMetadata"]["turnPolicy"]["required_tools"] == ["resources"]


def test_safety_precedence_blocks_a_selected_platform_read() -> None:
    provider = ScriptedCommandProvider(
        [_find_mentor()],
        replies=[
            {
                "reflection": "It sounds important to reconnect with someone you trust.",
                "direction": "Reach out to a person who can be with you offline right now.",
            }
        ],
        safety=SimpleSafetyAssessment(
            safety_class="standard",
            support_mode="dependency_boundary",
        ),
    )
    platform = ScriptedPlatform(expert_candidates=[_expert_candidate()])

    result = _run(
        provider=provider,
        platform=platform,
        message="You are the only support I need. Find someone for me.",
    )

    assert "get_expert_candidates" not in platform.calls
    assert [block["type"] for block in result["responseBlocks"]] == [
        "reflection",
        "direction",
    ]
    assert result["traceMetadata"]["compiledTurn"]["action"] == "respond"
    assert result["traceMetadata"]["turnPolicy"]["required_tools"] == []


def test_human_connection_does_not_block_an_explicit_support_read() -> None:
    provider = ScriptedCommandProvider(
        [_find_mentor()],
        support_plans=[_data_science_support_plan()],
        replies=[{"message": "I found someone relevant to talk this through with."}],
        safety=SimpleSafetyAssessment(
            safety_class="standard",
            support_mode="human_connection",
        ),
    )
    platform = ScriptedPlatform(expert_candidates=[_expert_candidate()])

    result = _run(
        provider=provider,
        platform=platform,
        message="I would rather talk this through with an experienced mentor.",
    )

    assert platform.calls.count("get_expert_candidates") == 1
    assert result["traceMetadata"]["compiledTurn"]["action"] == "retrieve_experts"
    assert result["traceMetadata"]["turnPolicy"]["safety_action"] == "none"
    assert any(block["type"] == "expert_cards" for block in result["responseBlocks"])


def test_anonymous_session_read_returns_authoritative_auth_result_to_agent() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="query_sessions",
                state=_state(),
                thread_action="side_turn",
            )
        ],
        session_plans=[_session(mode="summary")],
        replies=[{"message": "Sign in so I can check your sessions securely."}],
    )
    platform = ScriptedPlatform(authenticated=False)

    result = _run(
        provider=provider,
        platform=platform,
        message="What sessions do I have coming up?",
    )

    assert "query_sessions" not in platform.calls
    assert provider.structured_payloads[-1]["tool_results"][0]["result"] == {
        "lookupStatus": "authentication_required",
        "mode": "summary",
        "authenticated": False,
    }
    assert result["responseBlocks"][0]["content"].startswith("Sign in")


@pytest.mark.parametrize("clarification_turns", [1, 4, 8])
def test_continuing_thread_allows_clarification_below_ceiling(
    clarification_turns: int,
) -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="ask",
                state=_state(),
                turn_goal="The user is working through a career decision.",
                requested_information=[
                    {"key": "priority", "description": "The user's priority"}
                ],
            )
        ],
        replies=[
            {"question": "What matters most?", "choices": []}
        ],
    )
    platform = ScriptedPlatform(
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {"type": "clarification", "question": "First question?"}
                ],
                "traceMetadata": {
                    "agentRoute": {"thread_action": "continue_active"},
                    "conversationProgress": {
                        "consecutiveClarificationTurns": clarification_turns,
                    },
                },
            }
        ]
    )

    result = _run(provider=provider, platform=platform, message="I am still unsure.")

    assert provider.route_tool_sets == [
        ["message", "find_mentors", "find_content", "query_sessions"]
    ]
    assert provider.tool_sets == [["ask"]]
    assert result["responseBlocks"][0]["question"] == "What matters most?"
    assert result["traceMetadata"]["trajectoryValidation"]["repairUsed"] is False
    assert result["traceMetadata"]["conversationProgress"][
        "consecutiveClarificationTurns"
    ] == clarification_turns + 1


def test_exhausted_clarification_budget_requires_concrete_advancement() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="ask",
                state=_state(),
                requested_information=[
                    {"key": "priority", "description": "The user's priority"}
                ],
            ),
            _decision(move="respond", state=_state()),
        ],
        replies=[
            {"question": "What matters most?", "choices": []},
            {
                "response": (
                    "Compare the daily work each option requires, then prefer the path whose "
                    "downside is easier to reverse."
                ),
                "key_points": [
                    "Compare the daily work each option requires.",
                    "Prefer the option whose downside is easier to reverse.",
                ],
            },
        ],
    )
    platform = ScriptedPlatform(
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {"type": "clarification", "question": "Which path appeals most?"}
                ],
            },
            {
                "actor": "assistant",
                "responseBlocks": [
                    {"type": "clarification", "question": "What outcome matters most?"}
                ],
                "traceMetadata": {
                    "agentRoute": {"thread_action": "continue_active"},
                    "conversationProgress": {
                        "consecutiveClarificationTurns": 9,
                        "choicesPresentedLastTurn": False,
                        "choicesPreviouslyPresented": False,
                        "frameworkPresentedLastTurn": False,
                    },
                },
            },
        ]
    )

    result = _run(provider=provider, platform=platform, message="I am still unsure.")

    assert provider.tool_sets == [["ask"], ["respond"]]
    assert "runtime_constraint" not in provider.execution_payloads[1]
    assert result["responseBlocks"] == [
        {
            "type": "insight",
            "content": (
                "Compare the daily work each option requires, then prefer the path whose "
                "downside is easier to reverse."
            ),
        }
    ]


def test_exhausted_clarification_budget_allows_platform_transition_offer() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="ask",
                state=_state(),
                offered_capability="find_mentors",
                turn_goal="Offer mentor matching for the understood objective.",
            )
        ],
        replies=[
            {
                "response": "You have given me enough to look for relevant support.",
                "question": "Would you like me to find matching mentors now?",
                "choices": ["Yes", "Not now"],
            }
        ],
    )
    platform = ScriptedPlatform(
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {"type": "clarification", "question": "What is your goal?"}
                ],
            },
            {
                "actor": "assistant",
                "responseBlocks": [
                    {"type": "clarification", "question": "What is your experience?"}
                ],
            },
        ]
    )

    result = _run(provider=provider, platform=platform, message="Intermediate.")

    assert provider.tool_sets == [["respond", "ask"]]
    assert result["traceMetadata"]["trajectoryValidation"]["repairUsed"] is False
    assert result["traceMetadata"]["pendingInteraction"]["authorized_capability"] == (
        "find_mentors"
    )


def test_grounded_discovery_allows_guided_platform_support() -> None:
    pending = {
        "pending_interaction_id": "pending-experience",
        "target_flow": "goal_companion",
        "resolution_mode": "information",
        "authorized_capability": None,
        "original_question_text": "What is your experience level?",
        "requested_information": [
            {"key": "experience_level", "description": "Current experience level"}
        ],
        "created_turn_id": "prior-turn",
        "expires_after_turns": 4,
        "turns_elapsed": 1,
    }
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="find_support",
                state=_state(
                    facts=[
                        {"key": "goal", "value": "bodybuilding"},
                        {"key": "experience_level", "value": "intermediate"},
                    ]
                ),
                support_types=["mentor"],
                pending_action="resolved",
                pending_answers=[
                    {"key": "experience_level", "value": "intermediate"}
                ],
                request_basis="guided_transition",
                turn_goal="Find personalized support for the understood objective.",
            )
        ],
        replies=[{"message": "This is the strongest grounded support I found."}],
        support_plans=[_data_science_support_plan()],
    )
    platform = ScriptedPlatform(
        expert_candidates=[_expert_candidate()],
        signal_snapshot={
            "conversation_thread_id": "bodybuilding-thread",
            "conversation_summary": "The user wants to become a bodybuilder.",
            PENDING_INTERACTION_KEY: pending,
        },
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {"type": "clarification", "question": "What is your goal?"}
                ],
            },
            {
                "actor": "assistant",
                "responseBlocks": [
                    {
                        "type": "clarification",
                        "question": "What is your experience level?",
                    }
                ],
            },
        ],
    )

    result = _run(provider=provider, platform=platform, message="Intermediate.")

    assert provider.route_tool_sets == [
        ["message", "find_mentors", "find_content", "query_sessions"]
    ]
    assert "get_expert_candidates" in platform.calls
    assert result["traceMetadata"]["agentRoute"]["request_basis"] == (
        "guided_transition"
    )


def test_unavailable_discovery_answer_cannot_open_another_question() -> None:
    pending = {
        "pending_interaction_id": "pending-specialization",
        "target_flow": "goal_companion",
        "resolution_mode": "information",
        "authorized_capability": None,
        "original_question_text": "Which specialization interests you?",
        "requested_information": [
            {
                "key": "specialization",
                "description": "Preferred specialization",
            }
        ],
        "created_turn_id": "prior-turn",
        "expires_after_turns": 4,
        "turns_elapsed": 1,
    }
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="find_support",
                state=_state(facts=[{"key": "goal", "value": "choose a master's"}]),
                support_types=["mentor"],
                pending_operation="unable",
                request_basis="guided_transition",
                turn_goal="Find human guidance using the grounded objective.",
            )
        ],
        replies=[{"message": "This mentor can help you evaluate the decision."}],
        support_plans=[_data_science_support_plan()],
    )
    platform = ScriptedPlatform(
        expert_candidates=[_expert_candidate()],
        signal_snapshot={
            "conversation_thread_id": "masters-thread",
            "conversation_summary": "The user is considering a master's degree.",
            PENDING_INTERACTION_KEY: pending,
        },
    )

    result = _run(
        provider=provider,
        platform=platform,
        message="I genuinely do not know.",
    )

    assert provider.route_tool_sets == [
        ["find_mentors", "find_content", "query_sessions"]
    ]
    assert result["traceMetadata"]["agentRoute"]["move"] == "find_mentors"


@pytest.mark.parametrize("clarification_turns", [4, 8, 9])
def test_unresolved_discovery_forces_mentor_help_only_at_ceiling(
    clarification_turns: int,
) -> None:
    pending = {
        "pending_interaction_id": "pending-specialization",
        "target_flow": "goal_companion",
        "resolution_mode": "information",
        "authorized_capability": None,
        "original_question_text": "Which data science area interests you?",
        "requested_information": [
            {
                "key": "data_science_focus",
                "description": "Specific data science focus",
            }
        ],
        "created_turn_id": "prior-turn",
        "expires_after_turns": 6,
        "turns_elapsed": 3,
    }
    admissions_mentor = {
        **_expert_candidate(),
        "name": "Admissions Mentor",
        "title": "Graduate Admissions Mentor",
        "industry": "University Admissions",
        "headline": "Helps students choose and apply to master's programs.",
        "about": "Guides computer science applicants through graduate program decisions.",
        "expertise": [
            "graduate admissions guidance",
            "university admissions",
            "program selection",
        ],
        "industryTags": ["university admissions"],
    }
    support_plan = {
        "search_mode": "goal_anchored",
        "brief": {
            **_empty_brief(),
            "topics": ["graduate admissions guidance"],
            "subject_context": ["computer science", "data science"],
            "goals": ["choose a suitable master's program"],
            "must_have": ["graduate admissions guidance"],
        },
        "excluded_result_ids": [],
    }
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="find_support",
                state=_state(),
                support_types=["mentor"],
                pending_operation="unresolved",
                request_basis="guided_transition",
                turn_goal="Find graduate admissions help using the known objective.",
            )
        ],
        replies=[{"message": "This mentor can help you evaluate master's programs."}],
        support_plans=[support_plan],
    )
    platform = ScriptedPlatform(
        expert_candidates=[admissions_mentor],
        signal_snapshot={
            "conversation_thread_id": "masters-thread",
            "conversation_summary": (
                "The user wants a computer science master's and is considering data science."
            ),
            PENDING_INTERACTION_KEY: pending,
        },
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {
                        "type": "clarification",
                        "question": "Which data science area interests you?",
                    }
                ],
                "traceMetadata": {
                    "agentRoute": {"thread_action": "continue_active"},
                    "conversationProgress": {
                        "consecutiveClarificationTurns": clarification_turns,
                        "choicesPresentedLastTurn": False,
                        "choicesPreviouslyPresented": False,
                        "frameworkPresentedLastTurn": False,
                    },
                },
            }
        ],
    )

    result = _run(provider=provider, platform=platform, message="I still don't know.")

    assert provider.route_tool_sets == [
        ["find_mentors"]
        if clarification_turns == 9
        else ["message", "find_mentors", "find_content", "query_sessions"]
    ]
    assert "get_expert_candidates" in platform.calls
    assert platform.expert_requests[0]["expert_search_brief"]["domain"] == [
        "graduate admissions guidance"
    ]
    assert platform.expert_requests[0]["expert_search_brief"]["must_have"] == [
        "graduate admissions guidance"
    ]
    assert platform.expert_requests[0]["expert_search_brief"]["nice_to_have"] == [
        "computer science",
        "data science",
    ]
    assert platform.expert_requests[0]["semantic_query"] == (
        "graduate admissions guidance. computer science. data science. "
        "choose a suitable master's program."
    )
    assert result["traceMetadata"]["agentRoute"]["move"] == "find_mentors"


def test_clarification_budget_does_not_force_platform_support() -> None:
    pending = {
        "pending_interaction_id": "pending-direction",
        "target_flow": "goal_companion",
        "resolution_mode": "information",
        "authorized_capability": None,
        "original_question_text": "What direction feels most useful?",
        "requested_information": [
            {"key": "direction", "description": "The user's preferred direction"}
        ],
        "created_turn_id": "prior-turn",
        "expires_after_turns": 4,
        "turns_elapsed": 1,
    }
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="respond",
                state=_state(),
                pending_operation="unresolved",
                turn_goal="Give useful orientation without forcing a platform lookup.",
            )
        ],
        replies=[
            _direct_reply(
                "You can compare the daily work of each direction before committing to one."
            )
        ],
    )
    platform = ScriptedPlatform(
        signal_snapshot={
            "conversation_thread_id": "career-thread",
            "conversation_summary": "The user is reconsidering their career.",
            PENDING_INTERACTION_KEY: pending,
        },
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {"type": "clarification", "question": "What feels wrong?"}
                ],
            },
            {
                "actor": "assistant",
                "responseBlocks": [
                    {
                        "type": "clarification",
                        "question": "What direction feels most useful?",
                    }
                ],
            },
        ],
    )

    result = _run(provider=provider, platform=platform, message="I still do not know.")

    assert provider.route_tool_sets == [
        ["message", "find_mentors", "find_content", "query_sessions", "pause"]
    ]
    assert "get_expert_candidates" not in platform.calls
    assert "get_resource_candidates" not in platform.calls
    assert result["responseBlocks"][0]["content"].startswith("You can compare")


def test_guided_mentor_no_match_stays_in_the_mentor_family() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="find_support",
                support_types=["mentor"],
                request_basis="guided_transition",
                turn_goal="Learn data science with suitable human guidance.",
            )
        ],
        replies=[
            {
                "recognition": "I did not find a strong exact mentor match.",
                "question": "Would an adjacent analytics mentor be useful?",
                "choices": [],
                "broadened_search_plan": {
                    "search_mode": "unanchored_discovery",
                    "brief": {
                        **_empty_brief(),
                        "topics": ["data science", "analytics"],
                        "goals": ["learn data science"],
                    },
                    "excluded_result_ids": [],
                },
            }
        ],
        support_plans=[_data_science_support_plan()],
    )
    platform = ScriptedPlatform(
        authenticated=True,
        signal_snapshot={
            "conversation_thread_id": "learning-thread",
            "conversation_summary": "The user wants to learn data science.",
        },
    )

    result = _run(
        provider=provider,
        platform=platform,
        message="I need help learning data science.",
    )

    assert "get_expert_candidates" in platform.calls
    assert "get_resource_candidates" not in platform.calls
    assert [block["type"] for block in result["responseBlocks"]] == ["clarification"]
    trace = result["traceMetadata"]
    assert trace["agentRoute"]["move"] == "find_mentors"
    assert trace["supportSearchPlan"]["search_mode"] == "goal_anchored"


def test_guided_platform_transition_closes_unanswered_information_request() -> None:
    pending = {
        "pending_interaction_id": "pending-focus",
        "target_flow": "goal_companion",
        "resolution_mode": "information",
        "authorized_capability": None,
        "original_question_text": "Which area should we focus on?",
        "requested_information": [
            {"key": "focus_area", "description": "The user's preferred focus"}
        ],
        "created_turn_id": "prior-turn",
        "expires_after_turns": 4,
        "turns_elapsed": 1,
    }
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="find_support",
                state=_state(),
                support_types=["mentor"],
                pending_operation="unresolved",
                request_basis="guided_transition",
                turn_goal="Find support using the objective already understood.",
            )
        ],
        replies=[{"message": "This is the strongest grounded support I found."}],
        support_plans=[_data_science_support_plan()],
    )
    platform = ScriptedPlatform(
        expert_candidates=[_expert_candidate()],
        signal_snapshot={
            "conversation_thread_id": "active-thread",
            "conversation_summary": "The user wants help making progress.",
            PENDING_INTERACTION_KEY: pending,
        },
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {"type": "clarification", "question": "What is your goal?"}
                ],
            },
            {
                "actor": "assistant",
                "responseBlocks": [
                    {
                        "type": "clarification",
                        "question": "Which area should we focus on?",
                    }
                ],
            },
        ],
    )

    result = _run(provider=provider, platform=platform, message="I don't know.")

    assert result["traceMetadata"]["agentRoute"]["pending_action"] == "clear"
    assert result["traceMetadata"]["pendingInteraction"] is None
    assert result["traceMetadata"]["pendingResolution"]["transition"] == "closed"
    assert platform.persist_payload is not None
    snapshot = platform.persist_payload["stateUpdates"]["signalSnapshot"]
    assert PENDING_INTERACTION_KEY not in snapshot


def test_exhausted_clarification_reuses_grounded_choices() -> None:
    pending = {
        "pending_interaction_id": "pending-1",
        "target_flow": "goal_companion",
        "resolution_mode": "information",
        "original_question_text": "Which area should we explore?",
        "requested_information": [
            {"key": "focus_area", "description": "The area to explore"}
        ],
        "created_turn_id": "turn-1",
        "expires_after_turns": 4,
        "turns_elapsed": 1,
    }
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="ask",
                state=_state(),
                requested_information=pending["requested_information"],
                pending_operation="unresolved",
            ),
            _decision(move="respond", state=_state()),
        ],
        replies=[
            {"question": "What would you like to focus on?", "choices": []},
            _direct_reply("These are the grounded directions already on the table."),
        ],
    )
    pending_trace = {
        "pendingInteraction": pending,
        "agentRoute": {"thread_action": "continue_active"},
        "conversationProgress": {
            "consecutiveClarificationTurns": 9,
            "choicesPresentedLastTurn": False,
            "choicesPreviouslyPresented": True,
            "frameworkPresentedLastTurn": False,
        },
    }
    platform = ScriptedPlatform(
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {
                        "type": "clarification",
                        "question": "Where should we start?",
                        "actions": [
                            {
                                "actionKind": "choice",
                                "label": "Admissions requirements",
                                "message": "Admissions requirements",
                            },
                            {
                                "actionKind": "choice",
                                "label": "Career outcomes",
                                "message": "Career outcomes",
                            },
                        ],
                    }
                ],
                "traceMetadata": pending_trace,
            },
            {
                "actor": "assistant",
                "responseBlocks": [
                    {
                        "type": "clarification",
                        "question": "Which area should we explore?",
                        "actions": [],
                    }
                ],
                "traceMetadata": pending_trace,
            },
        ],
        signal_snapshot={PENDING_INTERACTION_KEY: pending},
    )

    result = _run(provider=provider, platform=platform, message="Sure.")

    assert provider.tool_sets == [["ask"], ["respond"]]
    assert result["responseBlocks"] == [
        {
            "type": "ui_actions",
            "actions": [
                {
                    "actionKind": "choice",
                    "label": "Admissions requirements",
                    "message": "Admissions requirements",
                },
                {
                    "actionKind": "choice",
                    "label": "Career outcomes",
                    "message": "Career outcomes",
                },
            ],
        }
    ]


def test_explicit_value_request_is_fulfilled_in_the_native_action() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="respond",
                state=_state(),
                turn_goal="The user wants to progress in their career.",
            )
        ],
        replies=[
            _direct_reply(
                "Use evidence, scope, and sponsorship to test promotion readiness."
            )
        ],
    )
    platform = ScriptedPlatform()

    result = _run(
        provider=provider,
        platform=platform,
        message="Give me a simple way to evaluate promotion readiness.",
    )

    assert result["responseBlocks"][0] == {
        "type": "insight",
        "content": "Use evidence, scope, and sponsorship to test promotion readiness.",
    }
    assert len(provider.tool_payloads) == 1
    assert len(provider.execution_payloads) == 1
    assert provider.structured_payloads == []


def test_message_question_creates_pending_state_from_the_same_action() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="ask",
                state=_state(),
                requested_information=[
                    {
                        "key": "promotion_expectation",
                        "description": "The promotion expectation that matters most",
                    }
                ],
                turn_goal="The user wants a promotion in their current team.",
            )
        ],
        replies=[
            {
                "response": (
                    "Start by comparing your current evidence with the outcomes your team "
                    "rewards."
                ),
                "question": "What promotion expectation matters most?",
                "choices": [],
            }
        ],
    )
    platform = ScriptedPlatform()

    result = _run(provider=provider, platform=platform, message="Help me plan it.")

    assert result["responseBlocks"][0] == {
        "type": "clarification",
        "content": (
            "Start by comparing your current evidence with the outcomes your team rewards."
        ),
        "question": "What promotion expectation matters most?",
        "actions": [],
    }
    assert len(provider.route_payloads) == 1
    assert result["traceMetadata"]["trajectoryValidation"]["repairUsed"] is False
    assert result["traceMetadata"]["agentRoute"]["move"] == "message"
    assert result["traceMetadata"]["dialogueController"]["move"] == "ask"
    assert result["traceMetadata"]["pendingInteraction"]["requested_information"] == [
        {
            "key": "promotion_expectation",
            "description": "The promotion expectation that matters most",
        }
    ]


def test_substantive_correction_can_ask_one_decisive_question() -> None:
    pending = {
        "pending_interaction_id": "pending-mentor-offer",
        "target_flow": "expert_matching",
        "resolution_mode": "action",
        "authorized_capability": "find_mentors",
        "original_question_text": "Would you like me to find a mentor?",
        "requested_information": [
            {"key": "action_confirmation", "description": "Whether to search"}
        ],
        "created_turn_id": "prior-turn",
        "expires_after_turns": 4,
        "turns_elapsed": 1,
    }
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="ask",
                state={**_state(), "is_correction": True},
                requested_information=[
                    {
                        "key": "current_role",
                        "description": "The user's current role",
                    }
                ],
                interaction_signals=["substantive", "assistant_feedback"],
                pending_operation="abandon",
                turn_goal="Repair the mismatch and understand the user's current role.",
            )
        ],
        replies=[
            {
                "response": "You are right; I recommended people before understanding your work.",
                "question": "What kind of work do you do now?",
                "choices": [],
            }
        ],
    )
    platform = ScriptedPlatform(
        signal_snapshot={
            "conversation_thread_id": "career-thread",
            "conversation_summary": "The user is reconsidering their career.",
            PENDING_INTERACTION_KEY: pending,
        },
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {"type": "clarification", "question": "What feels wrong?"}
                ],
            },
            {
                "actor": "assistant",
                "responseBlocks": [
                    {
                        "type": "clarification",
                        "question": "Would you like me to find a mentor?",
                    }
                ],
            },
        ],
    )

    result = _run(
        provider=provider,
        platform=platform,
        message="No. You do not know what I do yet; ask me something useful first.",
    )

    assert provider.route_payloads[0]["platform_authority"][
        "guided_transition_capabilities"
    ] == ["find_mentors"]
    assert result["responseBlocks"][0]["question"] == "What kind of work do you do now?"
    assert result["traceMetadata"]["trajectoryValidation"]["repairUsed"] is False


def test_persisted_progress_is_authoritative_after_a_budget_reset() -> None:
    pending = {
        "pending_interaction_id": "pending-direction",
        "target_flow": "goal_companion",
        "resolution_mode": "information",
        "authorized_capability": None,
        "original_question_text": "Which part of the work drains you most?",
        "requested_information": [
            {"key": "work_friction", "description": "The work that drains the user"}
        ],
        "created_turn_id": "prior-turn",
        "expires_after_turns": 4,
        "turns_elapsed": 1,
    }
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="ask",
                state=_state(),
                requested_information=pending["requested_information"],
                pending_operation="unresolved",
                turn_goal="Make the current career question easier to answer.",
            )
        ],
        replies=[
            {
                "response": "A rough answer is enough; focus on the recurring part of the day.",
                "question": "Is it coding, debugging, coordination, or something else?",
                "choices": [],
            }
        ],
    )
    platform = ScriptedPlatform(
        signal_snapshot={
            "conversation_thread_id": "career-thread",
            "conversation_summary": "The user is reconsidering their career.",
            PENDING_INTERACTION_KEY: pending,
        },
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {"type": "clarification", "question": "What would you like to discuss?"}
                ],
            },
            {
                "actor": "assistant",
                "responseBlocks": [
                    {"type": "clarification", "question": "Which topic sounds useful?"}
                ],
            },
            {
                "actor": "assistant",
                "responseBlocks": [
                    {
                        "type": "clarification",
                        "question": "Which part of the work drains you most?",
                    }
                ],
                "traceMetadata": {
                    "agentRoute": {"thread_action": "continue_active"},
                    "conversationProgress": {
                        "consecutiveClarificationTurns": 1,
                        "choicesPresentedLastTurn": False,
                        "choicesPreviouslyPresented": True,
                        "frameworkPresentedLastTurn": False,
                    },
                },
            },
        ],
    )

    result = _run(provider=provider, platform=platform, message="I am not sure.")

    assert result["responseBlocks"][0]["question"] == (
        "Is it coding, debugging, coordination, or something else?"
    )
    assert result["traceMetadata"]["trajectoryValidation"]["repairUsed"] is False


def test_platform_offer_records_the_only_capability_an_acceptance_can_authorize() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="ask",
                state=_state(),
                offered_capability="find_mentors",
                turn_goal="Offer a mentor search for the user's current objective.",
            )
        ],
        replies=[
            {
                "response": "A mentor search is available for this objective.",
                "question": "Would you like me to run it?",
                "choices": ["Yes", "Not now"],
            }
        ],
    )

    result = _run(
        provider=provider,
        platform=ScriptedPlatform(),
        message="What support is available?",
    )

    pending = result["traceMetadata"]["pendingInteraction"]
    assert pending["resolution_mode"] == "action"
    assert pending["authorized_capability"] == "find_mentors"
    assert pending["requested_information"][0]["key"] == "action_confirmation"


def test_ambiguous_pending_reply_allows_one_compact_question_repair() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="ask",
                requested_information=[
                    {
                        "key": "decision_leaning",
                        "description": "The direction the user currently prefers",
                    }
                ],
                state=_state(),
                pending_action="keep",
                turn_goal="The user is evaluating several career directions.",
            ),
        ],
        replies=[
            {
                "response": "No problem; we can make the choice easier.",
                "question": "Which direction feels closest right now?",
                "choices": [],
            },
        ],
    )
    platform = ScriptedPlatform(
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {
                        "type": "clarification",
                        "question": "Which direction are you leaning toward?",
                    }
                ],
            },
            {"actor": "user", "inputText": "I need to pause this for now."},
            {
                "actor": "assistant",
                "responseBlocks": [
                    {"type": "soft_response", "content": "We can pause here."}
                ],
            },
        ],
        signal_snapshot={
            PENDING_INTERACTION_KEY: {
                "pending_interaction_id": "pending-1",
                "target_flow": "goal_companion",
                "original_question_text": "Which direction are you leaning toward?",
                "requested_information": [
                    {
                        "key": "decision_leaning",
                        "description": "The direction the user currently prefers",
                    }
                ],
                "expires_after_turns": 4,
                "turns_elapsed": 1,
            }
        },
    )

    result = _run(
        provider=provider,
        platform=platform,
        message="I'm not sure.",
    )

    assert result["responseBlocks"][0]["question"] == (
        "Which direction feels closest right now?"
    )
    assert provider.tool_sets == [["respond", "ask"]]
    assert len(provider.route_payloads) == 1
    assert result["traceMetadata"]["trajectoryValidation"] == {
        "status": "passed",
        "repairUsed": False,
        "source": "native_capability_gate",
    }


def test_unresolved_pending_contract_is_bound_by_runtime() -> None:
    pending = {
        "pending_interaction_id": "pending-ai-focus",
        "target_flow": "goal_companion",
        "original_question_text": "Which part of AI interests you?",
        "requested_information": [
            {
                "key": "ai_subspecialty",
                "description": "Specific subfield of AI interest",
            }
        ],
        "expires_after_turns": 4,
        "turns_elapsed": 1,
    }
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="ask",
                requested_information=[
                    {
                        "key": "invented_replacement",
                        "description": "A different question the model invented",
                    }
                ],
                interaction_signals=["ambiguous"],
                pending_action="keep",
                turn_goal="Make the active question easier to answer.",
            )
        ],
        replies=[
            {
                "response": "That is okay; a broad preference is enough.",
                "question": "Does healthcare, robotics, or something else sound interesting?",
                "choices": [],
            }
        ],
    )
    platform = ScriptedPlatform(
        signal_snapshot={PENDING_INTERACTION_KEY: pending},
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {
                        "type": "clarification",
                        "question": "Which part of AI interests you?",
                    }
                ],
            }
        ],
    )

    result = _run(provider=provider, platform=platform, message="IDK")

    pending_ask_model = provider.execution_tool_models[0]["ask"]
    assert "requested_information" not in pending_ask_model.model_fields
    assert "offered_capability" not in pending_ask_model.model_fields
    assert result["traceMetadata"]["trajectoryValidation"]["repairUsed"] is False
    assert result["traceMetadata"]["pendingInteraction"]["requested_information"] == [
        {
            "key": "ai_subspecialty",
            "description": "Specific subfield of AI interest",
        }
    ]


def test_incomplete_pending_answer_is_preserved_instead_of_cleared() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="respond",
                state=_state(
                    facts=[
                        {
                            "key": "degree_interest",
                            "value": "master's in computer science",
                        }
                    ]
                ),
                pending_action="resolved",
                turn_goal="Help the user progress without inventing their motivation.",
            ),
        ],
        replies=[
            _direct_reply("That degree can support several different technical paths."),
        ],
    )
    platform = ScriptedPlatform(
        signal_snapshot={
            PENDING_INTERACTION_KEY: {
                "pending_interaction_id": "pending-goal",
                "target_flow": "goal_companion",
                "resolution_mode": "information",
                "original_question_text": "Which outcome matters most?",
                "requested_information": [
                    {
                        "key": "primary_goal",
                        "description": "The user's primary goal",
                    }
                ],
                "expires_after_turns": 4,
                "turns_elapsed": 0,
            }
        }
    )

    result = _run(provider=provider, platform=platform, message="Sure.")

    assert provider.tool_sets == [["respond", "ask"]]
    assert len(provider.route_payloads) == 1
    assert result["traceMetadata"]["pendingResolution"]["status"] == "none"
    assert platform.persist_payload is not None
    snapshot = platform.persist_payload["stateUpdates"]["signalSnapshot"]
    assert snapshot[PENDING_INTERACTION_KEY]["pending_interaction_id"] == "pending-goal"


def test_assistant_initiated_value_renders_as_a_plain_insight() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="respond",
                state=_state(),
                turn_goal="The user is considering a career change.",
            )
        ],
        replies=[
            _direct_reply("The decision turns on which tradeoff you can sustain.")
        ],
    )
    platform = ScriptedPlatform()

    result = _run(provider=provider, platform=platform, message="Help me think this through.")

    assert result["responseBlocks"] == [
        {
            "type": "insight",
            "content": "The decision turns on which tradeoff you can sustain.",
        }
    ]


def test_user_requested_value_stays_in_the_natural_message() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="respond",
                state=_state(),
                turn_goal="The user requested a comparison framework.",
            )
        ],
        replies=[
            _direct_reply("Compare impact, tradeoffs, and reversibility.")
        ],
    )
    platform = ScriptedPlatform()

    result = _run(provider=provider, platform=platform, message="Give me a framework.")

    assert result["responseBlocks"][0] == {
        "type": "insight",
        "content": "Compare impact, tradeoffs, and reversibility.",
    }


def test_choices_are_presented_at_most_once_per_thread() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="ask",
                requested_information=[
                    {"key": "priority", "description": "The user's next priority"}
                ],
                state=_state(),
                turn_goal="The user is deciding how to advance at work.",
            )
        ],
        replies=[
            {
                "question": "What matters most now?",
                "choices": [],
            }
        ],
    )
    platform = ScriptedPlatform(
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {
                        "type": "clarification",
                        "question": "Which direction matters first?",
                        "actions": [
                            {
                                "actionKind": "choice",
                                "label": "More impact",
                                "message": "More impact",
                            }
                        ],
                    }
                ],
                "traceMetadata": {
                    "dialogueController": {"state": {"relation": "new_topic"}}
                },
            },
            {"actor": "user", "inputText": "More impact."},
            {
                "actor": "assistant",
                "responseBlocks": [
                    {
                        "type": "insight",
                        "content": "Impact gives the conversation a clear direction.",
                    }
                ],
            },
            {"actor": "user", "inputText": "That makes sense."},
        ]
    )

    result = _run(provider=provider, platform=platform, message="What next?")

    assert result["responseBlocks"][0]["type"] == "clarification"
    assert result["responseBlocks"][0]["actions"] == []
    assert provider.execution_tool_models[0]["ask"] is AskActionWithoutChoices
    assert result["traceMetadata"]["conversationProgress"][
        "choicesPreviouslyPresented"
    ] is True


def test_new_thread_clarification_does_not_open_with_choices() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="ask",
                requested_information=[
                    {"key": "priority", "description": "The user's priority"}
                ],
                state=_state(),
                thread_action="start_new",
                turn_goal="The user has started a new objective.",
            )
        ],
        replies=[
            {
                "question": "What matters most?",
                "choices": [],
            }
        ],
    )
    platform = ScriptedPlatform()

    result = _run(provider=provider, platform=platform, message="I need a change.")

    assert result["responseBlocks"][0]["actions"] == []
    assert provider.execution_tool_models[0]["ask"] is AskActionWithoutChoices


def test_choices_budget_resets_at_a_new_thread_boundary() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="ask",
                requested_information=[
                    {"key": "priority", "description": "The user's next priority"}
                ],
                state=_state(),
                turn_goal="The user has started a separate objective.",
            )
        ],
        replies=[
            {
                "question": "Which direction matters most?",
                "choices": ["Build a skill", "Change roles"],
            }
        ],
    )
    platform = ScriptedPlatform(
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {
                        "type": "clarification",
                        "question": "What mattered in the old topic?",
                        "actions": [
                            {
                                "actionKind": "choice",
                                "label": "Old choice",
                                "message": "Old choice",
                            }
                        ],
                    }
                ],
            },
            {"actor": "user", "inputText": "I want to discuss something else."},
            {
                "actor": "assistant",
                "responseBlocks": [
                    {"type": "insight", "content": "This is a new direction."}
                ],
                "traceMetadata": {
                    "dialogueController": {"state": {"relation": "new_topic"}}
                },
            },
            {"actor": "user", "inputText": "Help me explore it."},
        ]
    )

    result = _run(provider=provider, platform=platform, message="What should I choose?")

    assert [action["label"] for action in result["responseBlocks"][0]["actions"]] == [
        "Build a skill",
        "Change roles",
    ]


def test_runtime_does_not_rewrite_a_valid_response_after_a_framework() -> None:
    provider = ScriptedCommandProvider(
        [
            _decision(
                move="respond",
                state=_state(),
                turn_goal="The user is pursuing a promotion.",
            )
        ],
        replies=[
            _direct_reply(
                "Now apply that lens to the result your manager values most."
            )
        ],
    )
    platform = ScriptedPlatform(
        turns=[
            {
                "actor": "assistant",
                "responseBlocks": [
                    {
                        "type": "mini_framework",
                        "content": "Use three lenses.",
                        "items": [{"title": "Impact", "body": "Name the result."}],
                    }
                ],
            }
        ]
    )

    result = _run(provider=provider, platform=platform, message="Measurable impact.")

    assert result["responseBlocks"][0]["type"] == "insight"
    assert len(provider.tool_payloads) == 1
    assert len(provider.execution_payloads) == 1


def _expert_candidate() -> dict[str, Any]:
    return {
        "mentorProfileId": "33333333-3333-4333-8333-333333333333",
        "mentorUserId": "mentor-user-1",
        "name": "Relevant Mentor",
        "title": "Data Science Mentor",
        "industry": "data science",
        "headline": "Supports practical data science learning.",
        "about": "Guides beginners through data science projects and career choices.",
        "expertise": ["data science", "python", "machine learning"],
        "intentTags": ["learning"],
        "outcomeTags": ["data science skills"],
        "industryTags": ["data science"],
        "personaFitTags": ["beginner"],
        "qualityScore": 0.95,
        "keywordTrustScore": 0.9,
        "contentAuthorityScore": 0.9,
        "availabilityScore": 0.9,
        "retrievalMetadata": {
            "score": 0.95,
            "domainScore": 0.95,
            "semanticOverlapScore": 0.95,
            "vectorSimilarity": 0.95,
        },
        "metrics": {
            "completedSessions": 20,
            "cancelledSessions": 0,
            "avgReviewScore": 4.9,
            "reviewCount": 12,
            "recentImpressions7d": 0,
            "recentClicks7d": 0,
            "recentBookings30d": 0,
            "recentCompletions90d": 10,
        },
        "activeBoostRules": [],
    }
