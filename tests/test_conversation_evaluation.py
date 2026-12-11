from __future__ import annotations

import asyncio
from typing import Any

from app.api import evaluations
from app.llm.provider import LlmCallResult
from app.llm.schemas import (
    ConversationRequestFulfillmentAssessment,
    ConversationTrajectoryAssessment,
)


class EvaluationProvider:
    async def generate_structured(
        self,
        *,
        response_model: type,
        prompt_id: str,
        prompt_version: str,
        **_: Any,
    ) -> LlmCallResult[Any]:
        if response_model is ConversationTrajectoryAssessment:
            parsed = response_model(
                understanding=4,
                naturalness=4,
                forward_motion=4,
                restraint=4,
                outcome_alignment=4,
                issues=[],
                evidence=["The conversation advanced."],
                summary="The overall trajectory is strong.",
            )
        else:
            parsed = ConversationRequestFulfillmentAssessment(
                request_fulfillment=2,
                clarification_discipline=3,
                issues=["One explicit request was not fulfilled."],
                evidence=["The assistant asked another question."],
                summary="Request fulfillment needs correction.",
            )
        return LlmCallResult(
            parsed=parsed,
            provider="scripted",
            model="scripted-model",
            prompt_id=prompt_id,
            prompt_version=prompt_version,
            prompt_hash="hash",
            schema_name=type(parsed).__name__,
            latency_ms=1,
            usage={},
        )


def test_focused_request_failure_blocks_an_otherwise_strong_trajectory(
    monkeypatch,
) -> None:
    monkeypatch.setattr(evaluations, "build_provider", EvaluationProvider)
    payload = evaluations.ConversationTrajectoryEvaluationRequest(
        scenarioId="request-fulfillment",
        objective="Fulfill the explicit request without another discovery question.",
        scenarioRequirements={"minAskUserTurns": 0, "maxAskUserTurns": 0},
        turns=[
            evaluations.ConversationTrajectoryTurn(
                userMessage="Give me a simple framework.",
                assistantText="What outcome matters most?",
                action="ask_user",
                blockTypes=["clarification"],
            )
        ],
    )

    result = asyncio.run(evaluations.evaluate_conversation(payload))

    assert result["passed"] is False
    assert result["scores"]["requestFulfillment"] == 2
    assert "One explicit request was not fulfilled." in result["issues"]
    assert payload.model_dump()["scenarioRequirements"] == {
        "minAskUserTurns": 0,
        "maxAskUserTurns": 0,
    }
