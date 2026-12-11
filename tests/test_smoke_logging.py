from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from app.core.errors import ProviderUnavailableError
from app.observability.smoke_log import (
    append_smoke_record,
    build_completed_turn_record,
    build_failed_turn_record,
    redact_secrets,
)


def test_redact_secrets_removes_tokens_headers_cookies_and_api_keys():
    payload = {
        "Authorization": "Bearer abcdefghijklmnopqrstuvwxyz123456",
        "access_token": "access-token-secret",
        "cookie": "session=private; other=value",
        "nested": {
            "api_key": "AIzaxxxxxxxxxxxxxxxxxxxxxxxx",
            "refreshToken": "refresh-token-secret",
            "serviceRoleKey": "service-role-secret-value",
            "text": (
                "use bearer zyxwvutsrqponmlkjihgfedcba987654 and "
                "sk-or-v1-xxxxxxxxxxxxxxxxxxxxxxxx"
            ),
        },
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
            "cached_tokens": 0,
            "prompt_tokens": 8,
            "completion_tokens": 7,
            "totalTokens": 15,
            "cachedTokens": 0,
        },
    }

    redacted = redact_secrets(payload)

    serialized = json.dumps(redacted)
    assert "abcdefghijklmnopqrstuvwxyz123456" not in serialized
    assert "AIzaxxxxxxxxxxxxxxxxxxxxxxxx" not in serialized
    assert "sk-or-v1-xxxxxxxxxxxxxxxxxxxxxxxx" not in serialized
    assert "service-role-secret-value" not in serialized
    assert "access-token-secret" not in serialized
    assert "refresh-token-secret" not in serialized
    assert redacted["Authorization"] == "[REDACTED]"
    assert redacted["access_token"] == "[REDACTED]"
    assert redacted["cookie"] == "[REDACTED]"
    assert redacted["nested"]["api_key"] == "[REDACTED]"
    assert redacted["nested"]["refreshToken"] == "[REDACTED]"
    assert redacted["nested"]["serviceRoleKey"] == "[REDACTED]"
    assert redacted["usage"]["input_tokens"] == 10
    assert redacted["usage"]["output_tokens"] == 5
    assert redacted["usage"]["total_tokens"] == 15
    assert redacted["usage"]["cached_tokens"] == 0
    assert redacted["usage"]["prompt_tokens"] == 8
    assert redacted["usage"]["completion_tokens"] == 7
    assert redacted["usage"]["totalTokens"] == 15
    assert redacted["usage"]["cachedTokens"] == 0


def test_completed_record_contains_review_fields_without_private_actor_tokens():
    state = {
        "conversation_id": "conversation-1",
        "graph_run_id": "graph-1",
        "user_turn_id": "turn-1",
        "actor": {
            "authenticated": True,
            "Authorization": "Bearer abcdefghijklmnopqrstuvwxyz123456",
        },
        "user_message": "hello with gsk_xxxxxxxxxxxxxxxxxxxxxxxx",
        "response_blocks": [{"type": "soft_response", "content": "model text"}],
        "model_calls": [
            {
                "promptId": "simple_turn_plan",
                "promptVersion": "v1",
                "provider": "gemini",
                "model": "gemini-2.5-flash-lite",
                "schemaName": "ConversationSupervisorDecision",
                "responseId": "response-1",
                "finishReason": "stop",
                "inputTokens": 10,
                "outputTokens": 5,
                "totalTokens": 15,
                "cachedTokens": 0,
                "latencyMs": 123,
                "retryCount": 0,
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                    "cached_tokens": 0,
                    "_infinity_ai_router": {
                        "attemptedProviderModels": [
                            {
                                "provider": "gemini",
                                "model": "gemini-2.5-flash-lite",
                                "attempt": 0,
                                "status": "completed",
                            }
                        ]
                    }
                },
            }
        ],
        "node_traces": [{"node": "load_context", "status": "completed"}],
        "conversation_act": "chitchat",
        "active_flow": "soft_response",
        "turn_policy": {"required_tools": [], "authorized_tools": []},
        "signal_updates": [],
        "memory_updates": [],
        "recommendation_run": None,
        "trace_metadata": {"traceId": "trace-1"},
    }
    record = build_completed_turn_record(
        final_state=state,
        persisted={"assistantTurn": {"id": "assistant-1"}},
    )

    assert record["outcome"] == "completed"
    assert record["final_http_status"] == 200
    assert record["actor_type"] == "authenticated"
    assert "actor" not in record
    assert record["assistant_turn_id"] == "assistant-1"
    assert record["llm_call_count"] == 1
    assert record["llm_calls"][0]["input_tokens"] == 10
    assert record["llm_calls"][0]["output_tokens"] == 5
    assert record["llm_calls"][0]["total_tokens"] == 15
    assert record["llm_calls"][0]["cached_tokens"] == 0
    assert record["llm_calls"][0]["usage"]["prompt_tokens"] == 10
    assert record["llm_calls"][0]["usage"]["completion_tokens"] == 5
    assert record["llm_calls"][0]["usage"]["total_tokens"] == 15
    assert record["llm_calls"][0]["usage"]["cached_tokens"] == 0
    assert record["provider_model_attempts"] == [
        {
            "prompt_id": "simple_turn_plan",
            "provider": "gemini",
            "model": "gemini-2.5-flash-lite",
            "attempt": 0,
            "status": "completed",
            "error_type": None,
        }
    ]
    assert "gsk_xxxxxxxxxxxxxxxxxxxxxxxx" not in json.dumps(record)


def test_completed_record_includes_selected_candidate_score_breakdowns():
    selected_expert = SimpleNamespace(
        candidate=SimpleNamespace(
            mentorProfileId="mentor-profile-1",
            mentorUserId="mentor-user-1",
            name="Data Mentor",
            title="Data Scientist",
            industry="Data Science",
            headline="Helps with data projects.",
            expertise=["python", "statistics", "machine learning"],
            isExpert=True,
            qualityScore=0.8,
            keywordTrustScore=0.7,
            contentAuthorityScore=0.6,
            conversionScore=0.5,
            profileCompletenessScore=0.9,
            availabilityScore=1.0,
            businessPriorityScore=0.2,
            metadataQualityStatus="derived_v1",
            metrics=SimpleNamespace(
                completedSessions=4,
                cancelledSessions=0,
                avgReviewScore=4.8,
                reviewCount=3,
                recentImpressions7d=2,
                recentClicks7d=1,
                recentBookings30d=1,
                recentCompletions90d=1,
                lastShownAt=None,
            ),
            retrievalMetadata={"domainMatches": ["data science"]},
            activeBoostRules=[],
        ),
        slot_type="best_overall",
        selected=True,
        final_score=0.81,
        intent_match_score=0.7,
        outcome_match_score=0.6,
        persona_match_score=0.5,
        expertise_relevance_score=0.9,
        conversion_probability_score=0.4,
        admin_priority_score=0.2,
        exposure_balancing_score=0.3,
        score_explanation={
            "algorithmVersion": "infinity-matchmaking-v1",
            "moduleScores": {"relevance": 0.9, "qualityTrust": 0.8},
            "slotReason": "Highest traceable score.",
        },
    )
    selected_resource = SimpleNamespace(
        candidate=SimpleNamespace(
            resourceId="resource-1",
            resourceType="course",
            title="Data Science Starter",
            href="/courses/resource-1",
            source="courses",
            visibility="public",
            providerName="Platform",
            category="data",
            difficulty="beginner",
            durationMinutes=60,
            price=0,
            currency="USD",
            tags=["python"],
            learningOutcomes=["build a project"],
            avgRating=4.5,
            reviewCount=2,
            enrollmentCount=20,
        ),
        slot_type="best_resource",
        selected=True,
        final_score=0.51,
        intent_match_score=0.6,
        outcome_match_score=0.5,
        context_relevance_score=0.7,
        quality_score=0.4,
        accessibility_score=1.0,
        score_explanation={"matched_intents": ["data science"]},
    )

    record = build_completed_turn_record(
        final_state={
            "conversation_id": "conversation-1",
            "graph_run_id": "graph-1",
            "user_turn_id": "turn-1",
            "actor": {"authenticated": True},
            "user_message": "show data science mentors",
            "response_blocks": [],
            "model_calls": [],
            "node_traces": [],
            "signal_updates": [],
            "memory_updates": [],
            "selected_candidates": [selected_expert],
            "selected_resource_candidates": [selected_resource],
            "trace_metadata": {"traceId": "trace-1"},
        },
        persisted={"assistantTurn": {"id": "assistant-1"}},
    )

    breakdowns = record["selected_candidate_score_breakdowns"]
    assert breakdowns["experts"][0]["mentorProfileId"] == "mentor-profile-1"
    assert breakdowns["experts"][0]["rawScores"]["expertiseRelevanceScore"] == 0.9
    assert breakdowns["experts"][0]["candidateSignals"]["retrievalMetadata"] == {
        "domainMatches": ["data science"]
    }
    assert breakdowns["experts"][0]["scoreExplanation"]["moduleScores"]["relevance"] == 0.9
    assert breakdowns["resources"][0]["resourceId"] == "resource-1"
    assert breakdowns["resources"][0]["rawScores"]["contextRelevanceScore"] == 0.7
    assert breakdowns["resources"][0]["scoreExplanation"]["matched_intents"] == ["data science"]


def test_failed_record_includes_failure_context_and_redacted_error():
    error = ProviderUnavailableError(
        "Gemini failed with Authorization: Bearer abcdefghijklmnopqrstuvwxyz123456"
    )
    record = build_failed_turn_record(
        conversation_id="conversation-1",
        user_message="hi",
        actor={"authenticated": False},
        graph_run_id="graph-1",
        user_turn_id="turn-1",
        failed_node="generate_strategy",
        error=error,
        node_traces=[{"node": "generate_strategy", "status": "failed"}],
        model_calls=[
            {
                "promptId": "strategy_bundle",
                "provider": "gemini",
                "model": "gemini-2.5-flash-lite",
                "inputTokens": 12,
                "outputTokens": 3,
                "totalTokens": 15,
                "cachedTokens": 1,
                "latencyMs": 98,
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 3,
                    "total_tokens": 15,
                    "cached_tokens": 1,
                },
            }
        ],
        state={"conversation_act": "goal_help", "active_flow": "goal_companion"},
        http_status=503,
    )

    assert record["outcome"] == "failed"
    assert record["final_http_status"] == 503
    assert record["actor_type"] == "guest"
    assert record["failed_node"] == "generate_strategy"
    assert record["error_type"] == "ProviderUnavailableError"
    assert record["llm_calls"][0]["input_tokens"] == 12
    assert record["llm_calls"][0]["output_tokens"] == 3
    assert record["llm_calls"][0]["total_tokens"] == 15
    assert record["llm_calls"][0]["cached_tokens"] == 1
    assert record["llm_calls"][0]["usage"]["prompt_tokens"] == 12
    assert record["llm_calls"][0]["usage"]["completion_tokens"] == 3
    assert record["llm_calls"][0]["usage"]["total_tokens"] == 15
    assert record["llm_calls"][0]["usage"]["cached_tokens"] == 1
    assert "Bearer abcdefghijklmnopqrstuvwxyz123456" not in record["error_message"]
    assert "Authorization: [REDACTED]" in record["error_message"]


def test_append_smoke_record_writes_one_json_file_per_run(tmp_path: Path):
    target = tmp_path / "logs" / "smoke-runs"

    assert append_smoke_record(
        {
            "ok": True,
            "timestamp": "2026-06-18T19:10:00.123456+00:00",
            "outcome": "completed",
            "trace_id": "trace-1",
            "api_key": "secret",
            "llm_calls": [
                {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": 15,
                    "cached_tokens": 0,
                }
            ],
        },
        log_path=target,
    )
    assert append_smoke_record(
        {
            "ok": True,
            "timestamp": "2026-06-18T19:11:00.123456+00:00",
            "outcome": "failed",
            "trace_id": "trace-2",
        },
        log_path=target,
    )

    files = sorted(target.glob("*.json"))
    assert len(files) == 2
    assert files[0].name == "smoke-run-2026-06-18t19-10-00-123456-00-00-completed-trace-1.json"
    assert files[1].name == "smoke-run-2026-06-18t19-11-00-123456-00-00-failed-trace-2.json"
    parsed = json.loads(files[0].read_text(encoding="utf-8"))
    assert parsed == {
        "ok": True,
        "timestamp": "2026-06-18T19:10:00.123456+00:00",
        "outcome": "completed",
        "trace_id": "trace-1",
        "api_key": "[REDACTED]",
        "llm_calls": [
            {
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "cached_tokens": 0,
            }
        ],
    }
    assert isinstance(parsed["llm_calls"][0]["total_tokens"], int)


def test_smoke_json_files_are_gitignored():
    ignore_file = Path(__file__).resolve().parents[1] / ".gitignore"
    patterns = ignore_file.read_text(encoding="utf-8")

    assert "logs/" in patterns.splitlines()
