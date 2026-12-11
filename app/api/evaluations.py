import asyncio
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from app.core.errors import LlmValidationError, ProviderUnavailableError
from app.core.security import verify_internal_secret
from app.llm import build_provider
from app.llm.prompts import PROMPTS
from app.llm.schemas import (
    ConversationRequestFulfillmentAssessment,
    ConversationTrajectoryAssessment,
)

router = APIRouter(prefix="/v1/evaluations", tags=["evaluations"])


class ConversationTrajectoryTurn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    userMessage: str = Field(min_length=1, max_length=4_000)
    assistantText: str = Field(min_length=1, max_length=8_000)
    action: str = Field(min_length=1, max_length=80)
    blockTypes: list[str] = Field(default_factory=list, max_length=12)


class ConversationTrajectoryEvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    scenarioId: str = Field(min_length=1, max_length=120)
    objective: str = Field(min_length=1, max_length=1_000)
    scenarioRequirements: dict[str, Any] = Field(default_factory=dict)
    turns: list[ConversationTrajectoryTurn] = Field(min_length=1, max_length=12)


@router.post("/conversation", dependencies=[Depends(verify_internal_secret)])
async def evaluate_conversation(
    payload: ConversationTrajectoryEvaluationRequest,
) -> dict:
    trajectory_prompt = PROMPTS["conversation_trajectory_evaluation"]
    fulfillment_prompt = PROMPTS["conversation_request_fulfillment_evaluation"]
    provider = build_provider()
    request_payload = payload.model_dump(mode="json")
    try:
        trajectory_result, fulfillment_result = await asyncio.gather(
            provider.generate_structured(
                system_prompt=trajectory_prompt.system_prompt,
                user_payload=request_payload,
                response_model=ConversationTrajectoryAssessment,
                prompt_id=trajectory_prompt.prompt_id,
                prompt_version=trajectory_prompt.version,
            ),
            provider.generate_structured(
                system_prompt=fulfillment_prompt.system_prompt,
                user_payload=request_payload,
                response_model=ConversationRequestFulfillmentAssessment,
                prompt_id=fulfillment_prompt.prompt_id,
                prompt_version=fulfillment_prompt.version,
            ),
        )
    except ProviderUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LlmValidationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    assessment = trajectory_result.parsed
    fulfillment = fulfillment_result.parsed
    scores = {
        "understanding": assessment.understanding,
        "naturalness": assessment.naturalness,
        "forwardMotion": assessment.forward_motion,
        "restraint": assessment.restraint,
        "outcomeAlignment": assessment.outcome_alignment,
        "requestFulfillment": fulfillment.request_fulfillment,
        "clarificationDiscipline": fulfillment.clarification_discipline,
    }
    return {
        "passed": all(score >= 3 for score in scores.values()),
        "scores": scores,
        "issues": list(dict.fromkeys([*assessment.issues, *fulfillment.issues]))[:8],
        "evidence": list(
            dict.fromkeys([*assessment.evidence, *fulfillment.evidence])
        )[:8],
        "summary": f"{assessment.summary} {fulfillment.summary}".strip(),
        "provider": trajectory_result.provider,
        "model": trajectory_result.model,
        "fulfillmentProvider": fulfillment_result.provider,
        "fulfillmentModel": fulfillment_result.model,
    }
