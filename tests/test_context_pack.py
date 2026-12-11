import json

from app.llm.schemas import PendingInteraction
from app.orchestration.context_pack import (
    AGENT_COMMAND_TOKEN_BUDGET,
    CHARS_PER_TOKEN,
    pack_agent_command_context,
)


def test_turn_plan_context_is_bounded_and_preserves_displayed_mentor_ids():
    turns = [
        {
            "actor": "user",
            "inputText": f"prior user turn {index} " + ("x" * 2_000),
            "traceMetadata": {"blob": "y" * 20_000},
        }
        for index in range(8)
    ]
    turns.append(
        {
            "actor": "assistant",
            "responseBlocks": [
                {"type": "insight", "content": "A concise visible response."},
                {
                    "type": "expert_cards",
                    "experts": [
                        {
                            "mentorUserId": "mentor-user-1",
                            "mentorProfileId": "mentor-profile-1",
                            "name": "Displayed Mentor",
                            "title": "Data Mentor",
                            "privateMetadata": "z" * 20_000,
                        }
                    ],
                },
            ],
        }
    )
    signal_snapshot = {
        "canonical_domains": ["data science"],
        "recent_session_references": {
            "query_mode": "search",
            "captured_at": "2026-08-05T11:00:00Z",
            "items": [
                {
                    "position": 1,
                    "session_id": "33333333-3333-4333-8333-333333333333",
                    "mentor_user_id": "mentor-user-1",
                    "mentor_name": "Displayed Mentor",
                    "title": "Career planning session",
                    "status": "completed",
                    "scheduled_at": "2026-07-10T10:00:00Z",
                    "privateMetadata": "s" * 20_000,
                }
            ],
        },
        "raw_provenance_blob": "q" * 50_000,
    }

    packed = pack_agent_command_context(
        user_message="Do I have a booking with the displayed mentor?",
        current_turn_id=None,
        phase="continuity",
        turns=turns,
        signal_snapshot=signal_snapshot,
        pending_interaction=None,
        memory_items=[
            {"memoryType": "goal", "content": "memory " + ("m" * 2_000)}
            for _ in range(6)
        ],
    )

    payload_text = json.dumps(packed.payload, ensure_ascii=True, sort_keys=True)
    assert len(payload_text) <= AGENT_COMMAND_TOKEN_BUDGET * CHARS_PER_TOKEN
    assert "raw_provenance_blob" not in payload_text
    assert "privateMetadata" not in payload_text
    assert "responseBlocks" not in payload_text
    assert packed.payload["recent_turns"][-1]["displayedExperts"] == [
        {
            "resultId": "mentor-profile-1",
            "mentorUserId": "mentor-user-1",
            "mentorProfileId": "mentor-profile-1",
            "name": "Displayed Mentor",
            "title": "Data Mentor",
        }
    ]
    assert packed.payload["signal_snapshot"]["recent_session_references"]["items"][
        0
    ]["session_id"] == "33333333-3333-4333-8333-333333333333"
    assert "privateMetadata" not in payload_text
    assert packed.trace.contextPackName == "agent_command"
    assert packed.trace.packedCharCount == len(payload_text)


def test_pending_context_contains_semantics_without_runtime_bookkeeping_targets():
    pending = PendingInteraction(
        pending_interaction_id="pending-1",
        target_flow="goal_companion",
        original_question_text="What outcome would feel useful?",
        requested_information=[
            {
                "key": "outcome",
                "description": "The outcome that would feel useful",
            }
        ],
        turns_elapsed=1,
    )

    packed = pack_agent_command_context(
        user_message="I want a clearer direction.",
        current_turn_id=None,
        phase="clarifying",
        turns=[],
        signal_snapshot={},
        pending_interaction=pending,
        memory_items=[],
    )

    assert packed.payload["pending_interaction"] == {
        "target_flow": "goal_companion",
        "original_question_text": "What outcome would feel useful?",
        "requested_information": [
            {
                "key": "outcome",
                "description": "The outcome that would feel useful",
            }
        ],
        "turns_elapsed": 1,
        "expires_after_turns": 4,
    }


def test_agent_context_includes_only_bounded_inactive_thread_summaries():
    packed = pack_agent_command_context(
        user_message="Back to my original career question.",
        current_turn_id=None,
        phase="continuity",
        turns=[],
        signal_snapshot={
            "conversation_summary": "The user is exploring animation.",
            "conversation_threads": [
                {"id": "old", "summary": "An old discarded topic.", "facts": {}},
                {
                    "id": "career",
                    "summary": "The user is comparing engineering and product roles.",
                    "facts": {},
                },
                {
                    "id": "study",
                    "summary": "The user is considering postgraduate study.",
                    "facts": {},
                },
                {
                    "id": "promotion",
                    "summary": "The user is planning a promotion case.",
                    "facts": {},
                },
                {
                    "id": "recent-side",
                    "summary": "Help the user's brother explore animation.",
                    "facts": {},
                    "transient": True,
                },
            ],
        },
        pending_interaction=None,
        memory_items=[],
    )

    assert packed.payload["suspended_threads"] == [
        {
            "id": "career",
            "summary": "The user is comparing engineering and product roles.",
        },
        {"id": "study", "summary": "The user is considering postgraduate study."},
        {"id": "promotion", "summary": "The user is planning a promotion case."},
        {
            "id": "recent-side",
            "summary": "Help the user's brother explore animation.",
            "kind": "recent_side",
        },
    ]
    assert "conversation_threads" not in packed.payload.get("signal_snapshot", {})
