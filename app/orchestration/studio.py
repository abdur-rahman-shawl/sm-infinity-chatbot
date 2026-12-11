from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from app.adapters.platform_client import PlatformClient
from app.core.config import get_settings
from app.llm import build_provider
from app.orchestration.simple_pipeline import (
    GRAPH_VERSION,
    SimplePipelineState,
    build_simple_graph,
)


def _required_text(state: SimplePipelineState, key: str) -> str:
    raw = state.get(key)
    if not isinstance(raw, str):
        raise ValueError(f"LangGraph Studio input requires string {key}")
    value = raw.strip()
    if not value:
        raise ValueError(f"LangGraph Studio input requires {key}")
    return value


async def _initialize_runtime(state: SimplePipelineState) -> dict[str, Any]:
    conversation_id = _required_text(state, "conversation_id")
    user_message = _required_text(state, "user_message")
    platform_base_url = _required_text(state, "platform_base_url")
    platform_url = urlsplit(platform_base_url)
    if platform_url.scheme != "http" or platform_url.hostname not in {
        "127.0.0.1",
        "localhost",
        "::1",
    }:
        raise ValueError("LangGraph Studio platform_base_url must be a local HTTP URL")
    actor = state.get("actor")
    if not isinstance(actor, dict):
        raise ValueError("LangGraph Studio input requires actor")

    settings = get_settings()
    provider = build_provider()
    platform_client = PlatformClient(
        base_url=platform_base_url,
        internal_secret=settings.internal_secret,
    )
    trace_id = str(uuid4())
    graph_run = await platform_client.start_graph_run(
        {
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
                "harness": "dialogue_controller_composer",
            },
        }
    )
    return {
        "trace_id": trace_id,
        "graph_version": GRAPH_VERSION,
        "conversation_id": conversation_id,
        "user_message": user_message,
        "actor": actor,
        "platform_client": platform_client,
        "provider": provider,
        "graph_run_id": graph_run["graphRunId"],
        "user_turn_id": graph_run["userTurnId"],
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
        "session_query_plan": None,
    }


graph = build_simple_graph(initializer=_initialize_runtime)
