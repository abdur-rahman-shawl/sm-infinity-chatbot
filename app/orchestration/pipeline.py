from typing import Any

from app.adapters.platform_client import PlatformClient
from app.llm.provider import LlmProvider
from app.orchestration.simple_pipeline import run_simple_pipeline


async def run_pipeline(
    *,
    provider: LlmProvider,
    platform_client: PlatformClient,
    conversation_id: str,
    user_message: str,
    actor: dict[str, Any],
    request_id: str | None = None,
) -> dict[str, Any]:
    return await run_simple_pipeline(
        provider=provider,
        platform_client=platform_client,
        conversation_id=conversation_id,
        user_message=user_message,
        actor=actor,
        request_id=request_id,
    )
