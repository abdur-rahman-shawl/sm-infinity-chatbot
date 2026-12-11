from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

from app.core.config import Settings, get_settings
from app.core.errors import ProviderUnavailableError
from app.llm.openai_compatible_provider import OpenAICompatibleStructuredProvider


class FreeLlmProvider(OpenAICompatibleStructuredProvider):
    provider_name = "freellm"

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        model: str | None = None,
        api_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        resolved_settings = settings or get_settings()
        base_url = resolved_settings.freellm_base_url.strip().rstrip("/")
        parsed_url = urlparse(base_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ProviderUnavailableError(
                "INFINITY_AI_FREELLM_BASE_URL must be an absolute HTTP(S) URL"
            )

        self.base_url = base_url
        super().__init__(
            settings=resolved_settings,
            model=model
            or resolved_settings.model_for_task(
                provider="freellm",
                task="composer",
            ),
            api_key=(
                api_key
                if api_key is not None
                else resolved_settings.api_key_for_provider("freellm")
            ),
            client=client,
        )

    def _metadata_from_completion(self, completion: Any) -> dict[str, Any]:
        return {
            **super()._metadata_from_completion(completion),
            "configuredModel": self._model,
        }
