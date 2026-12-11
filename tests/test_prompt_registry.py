from app.llm.prompts import PROMPTS
from app.llm.router import task_for_prompt


def test_prompt_registry_contains_only_active_runtime_prompts() -> None:
    expected = {
        "agent_command": ("SelectedCapabilityAction", "v30"),
        "agent_frame_gate": ("AgentFrameDecision", "v6"),
        "agent_move_gate": ("NativeAgentCapability", "v14"),
        "support_search_plan": ("SupportSearchPlanForSelectedFamily", "v7"),
        "session_query_plan": ("SessionQueryPlan", "v1"),
        "response_composer": ("MoveSpecificReply", "v6"),
        "simple_goal_memory": ("SimpleGoalMemoryDecision", "v2"),
        "conversation_trajectory_evaluation": (
            "ConversationTrajectoryAssessment",
            "v2",
        ),
        "conversation_request_fulfillment_evaluation": (
            "ConversationRequestFulfillmentAssessment",
            "v2",
        ),
    }

    assert set(PROMPTS) == set(expected)
    for prompt_id, (schema_name, version) in expected.items():
        spec = PROMPTS[prompt_id]
        assert spec.prompt_id == prompt_id
        assert spec.version == version
        assert spec.output_schema_name == schema_name
        assert spec.system_prompt
        assert spec.quality_gates


def test_active_prompts_use_their_intended_model_tasks() -> None:
    assert task_for_prompt("agent_command") == "planner"
    assert task_for_prompt("agent_frame_gate") == "planner"
    assert task_for_prompt("agent_move_gate") == "planner"
    assert task_for_prompt("support_search_plan") == "planner"
    assert task_for_prompt("session_query_plan") == "planner"
    assert task_for_prompt("response_composer") == "composer"
    assert task_for_prompt("simple_goal_memory") == "summarizer"
    assert task_for_prompt("conversation_trajectory_evaluation") == "summarizer"
    assert (
        task_for_prompt("conversation_request_fulfillment_evaluation")
        == "summarizer"
    )
