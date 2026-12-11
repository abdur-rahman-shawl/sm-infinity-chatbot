from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.errors import LlmValidationError, ProviderUnavailableError
from app.llm.openai_compatible_provider import OpenAICompatibleStructuredProvider
from app.llm.provider import LlmToolDefinition

GROQ_STRICT_STRUCTURED_OUTPUT_MODELS = {
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
}


class GroqProvider(OpenAICompatibleStructuredProvider):
    provider_name = "groq"
    base_url = "https://api.groq.com/openai/v1"

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        model: str | None = None,
        api_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        resolved_settings = settings or get_settings()
        resolved_model = model or resolved_settings.model_for_task(
            provider="groq",
            task="composer",
        )
        resolved_api_key = (
            api_key if api_key is not None else resolved_settings.api_key_for_provider("groq")
        )
        super().__init__(
            settings=resolved_settings,
            model=resolved_model,
            api_key=resolved_api_key,
            client=client,
        )

    def _completion_payload(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, Any],
        response_model: type[BaseModel],
    ) -> dict[str, Any]:
        payload = super()._completion_payload(
            system_prompt=system_prompt,
            user_payload=user_payload,
            response_model=response_model,
        )
        if self._model in GROQ_STRICT_STRUCTURED_OUTPUT_MODELS:
            payload["reasoning_effort"] = self._settings.groq_reasoning_effort
        return payload

    def _tool_completion_payload(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, Any],
        tools: list[LlmToolDefinition],
        tool_choice: str = "required",
    ) -> dict[str, Any]:
        payload = super()._tool_completion_payload(
            system_prompt=system_prompt,
            user_payload=user_payload,
            tools=tools,
            tool_choice=tool_choice,
        )
        if self._model in GROQ_STRICT_STRUCTURED_OUTPUT_MODELS:
            payload["reasoning_effort"] = self._settings.groq_reasoning_effort
        return payload

    def _metadata_from_completion(self, completion: Any) -> dict[str, Any]:
        metadata = super()._metadata_from_completion(completion)
        if self._model in GROQ_STRICT_STRUCTURED_OUTPUT_MODELS:
            metadata["reasoningEffort"] = self._settings.groq_reasoning_effort
        return metadata

    def _raise_provider_error(self, exc: Exception) -> None:
        body = getattr(exc, "body", None)
        error = body.get("error", body) if isinstance(body, Mapping) else None
        if (
            getattr(exc, "status_code", None) == 400
            and isinstance(error, Mapping)
            and "failed_generation" in error
        ):
            message = str(error.get("message") or "Structured output was invalid")
            failed_generation = error.get("failed_generation")
            raise LlmValidationError(
                "groq structured response failed provider-side schema validation",
                validation_errors=[
                    {
                        "type": "provider_schema_validation",
                        "loc": [],
                        "msg": message[:500],
                    }
                ],
                rejected_output=(
                    failed_generation
                    if isinstance(failed_generation, str)
                    else None
                ),
            ) from exc
        super()._raise_provider_error(exc)

    def _ensure_model_supports_structured_output(self) -> None:
        if not self._settings.llm_strict_structured_output:
            return
        if self._model in GROQ_STRICT_STRUCTURED_OUTPUT_MODELS:
            return
        raise ProviderUnavailableError(
            f"Groq model {self._model} is not approved for strict structured output"
        )
