from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.errors import ProviderUnavailableError
from app.llm.openai_compatible_provider import OpenAICompatibleStructuredProvider
from app.llm.provider import LlmToolDefinition


class CodexLbProvider(OpenAICompatibleStructuredProvider):
    provider_name = "codex_lb"

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        model: str | None = None,
        api_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        resolved_settings = settings or get_settings()
        base_url = resolved_settings.codex_lb_base_url.strip().rstrip("/")
        parsed_url = urlparse(base_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ProviderUnavailableError(
                "INFINITY_AI_CODEX_LB_BASE_URL must be an absolute HTTP(S) URL"
            )

        self.base_url = base_url
        super().__init__(
            settings=resolved_settings,
            model=model
            or resolved_settings.model_for_task(
                provider="codex_lb",
                task="composer",
            ),
            api_key=(
                api_key
                if api_key is not None
                else resolved_settings.api_key_for_provider("codex_lb")
            ),
            client=client,
        )

    def _metadata_from_completion(self, completion: Any) -> dict[str, Any]:
        return {
            **super()._metadata_from_completion(completion),
            "configuredModel": self._model,
            "gatewayBaseUrl": self.base_url,
            "reasoningEffort": self._settings.codex_lb_reasoning_effort,
        }

    def _completion_payload(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, Any],
        response_model: type[BaseModel],
    ) -> dict[str, Any]:
        return {
            **super()._completion_payload(
                system_prompt=system_prompt,
                user_payload=user_payload,
                response_model=response_model,
            ),
            "reasoning_effort": self._settings.codex_lb_reasoning_effort,
        }

    def _tool_completion_payload(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, Any],
        tools: list[LlmToolDefinition],
        tool_choice: str = "required",
    ) -> dict[str, Any]:
        return {
            **super()._tool_completion_payload(
                system_prompt=system_prompt,
                user_payload=user_payload,
                tools=tools,
                tool_choice=tool_choice,
            ),
            "reasoning_effort": self._settings.codex_lb_reasoning_effort,
        }
