from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from pydantic import BaseModel, Field

from app.core.config import Settings
from app.core.errors import (
    LlmValidationError,
    ProviderRequestError,
    ProviderRateLimitError,
    ProviderUnavailableError,
)
from app.llm.commands import agent_command_tools
from app.llm.azure_provider import AzureFoundryProvider
from app.llm.codex_lb_provider import CodexLbProvider
from app.llm.freellm_provider import FreeLlmProvider
from app.llm.gemini_provider import GeminiProvider, _gemini_response_schema
from app.llm.groq_provider import GroqProvider
from app.llm.openai_compatible_provider import (
    _json_safe_validation_errors,
    _strict_json_schema,
)
from app.llm.openrouter_provider import OpenRouterProvider
from app.llm.provider import (
    LlmAgentTurn,
    LlmCallResult,
    LlmProvider,
    LlmToolCall,
    LlmToolDefinition,
    validate_structured_json,
    validate_tool_call,
)
from app.llm.router import (
    InfinityLlmRouter,
    ProviderRegistration,
    _is_incomplete_finish_reason,
    default_provider_registry,
)
from app.llm.schemas import (
    SessionQueryRequest,
    SimpleGoalMemoryDecision,
    SimplePendingResolution,
    SimpleTurnPlan,
    ContextValueEntry,
)


class SimplePayload(BaseModel):
    answer: str


class NestedPayload(BaseModel):
    label: str | None = None
    tags: list[str] = Field(default_factory=list)


class StrictSchemaPayload(BaseModel):
    answer: str
    nested: NestedPayload = Field(default_factory=NestedPayload)


class MetadataPayload(BaseModel):
    answer: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConstrainedPayload(BaseModel):
    score: float = Field(ge=0, le=1)
    labels: list[str] = Field(min_length=1, max_length=3)
    code: str = Field(min_length=2, max_length=20, pattern=r"^[a-z]+$")


class ScriptedProvider(LlmProvider):
    def __init__(
        self,
        *,
        provider_name: str,
        model: str,
        calls: list[str],
        error: Exception | None = None,
        finish_reason: str = "stop",
    ) -> None:
        self.provider_name = provider_name
        self._model = model
        self._calls = calls
        self._error = error
        self._finish_reason = finish_reason

    async def generate_structured(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, Any],
        response_model: type,
        prompt_id: str,
        prompt_version: str = "v1",
    ) -> LlmCallResult:
        self._calls.append(f"{self.provider_name}:{self._model}")
        if self._error:
            raise self._error
        return LlmCallResult(
            parsed=response_model(answer=f"{self.provider_name}:{self._model} ok"),
            provider=self.provider_name,
            model=self._model,
            prompt_id=prompt_id,
            prompt_version=prompt_version,
            prompt_hash="hash",
            schema_name=response_model.__name__,
            latency_ms=2,
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            response_id=f"{self.provider_name}-response",
            finish_reason=self._finish_reason,
        )


async def _no_sleep(seconds: float) -> None:
    return None


def _settings(**overrides: Any) -> Settings:
    defaults = {
        "llm_provider": "gemini",
        "require_llm": True,
        "llm_provider_order_raw": "gemini,groq",
        "gemini_api_key": "gemini-key",
        "groq_api_key": "groq-key",
        "azure_api_key": "",
        "azure_endpoint": "",
        "azure_api_version": "2024-05-01-preview",
        "llm_model": None,
        "llm_planner_model": None,
        "llm_composer_model": None,
        "llm_summarizer_model": None,
        "gemini_planner_model": None,
        "gemini_composer_model": None,
        "gemini_summarizer_model": None,
        "groq_planner_model": None,
        "groq_composer_model": None,
        "groq_summarizer_model": None,
        "azure_model": None,
        "azure_planner_model": None,
        "azure_composer_model": None,
        "azure_summarizer_model": None,
        "freellm_api_key": "",
        "freellm_base_url": "",
        "freellm_model": None,
        "freellm_planner_model": None,
        "freellm_composer_model": None,
        "freellm_summarizer_model": None,
        "llm_allowed_fallback_models_raw": "",
        "llm_max_retries": 0,
        "llm_rate_limit_backoff_seconds": 0,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def assert_no_arbitrary_maps(value: Any) -> None:
    if isinstance(value, list):
        for item in value:
            assert_no_arbitrary_maps(item)
        return
    if not isinstance(value, dict):
        return
    if "additionalProperties" in value:
        assert value["additionalProperties"] is False
    for item in value.values():
        assert_no_arbitrary_maps(item)


def assert_no_json_integer_type(value: Any) -> None:
    if isinstance(value, list):
        for item in value:
            assert_no_json_integer_type(item)
        return
    if not isinstance(value, dict):
        return
    assert value.get("type") != "integer"
    for item in value.values():
        assert_no_json_integer_type(item)


def _registry(
    *,
    calls: list[str],
    gemini_error: Exception | None = None,
    groq_error: Exception | None = None,
    gemini_errors_by_model: dict[str, Exception] | None = None,
    gemini_structured: bool = True,
    gemini_finish_reason: str = "stop",
) -> dict[str, ProviderRegistration]:
    def factory(
        provider_name: str,
        error: Exception | None,
        errors_by_model: dict[str, Exception] | None = None,
        finish_reason: str = "stop",
    ):
        return lambda config: ScriptedProvider(
            provider_name=provider_name,
            model=config.model,
            calls=calls,
            error=(errors_by_model or {}).get(config.model) or error,
            finish_reason=finish_reason,
        )

    return {
        "gemini": ProviderRegistration(
            name="gemini",
            factory=factory(
                "gemini",
                gemini_error,
                gemini_errors_by_model,
                gemini_finish_reason,
            ),
            supports_structured_output=gemini_structured,
        ),
        "groq": ProviderRegistration(
            name="groq",
            factory=factory("groq", groq_error),
        ),
    }


def test_router_chooses_first_healthy_configured_provider():
    calls: list[str] = []
    router = InfinityLlmRouter(
        settings=_settings(),
        registry=_registry(calls=calls),
        sleep=_no_sleep,
    )

    result = asyncio.run(
        router.generate_structured(
            system_prompt="Return JSON.",
            user_payload={"message": "hello"},
            response_model=SimplePayload,
            prompt_id="simple_final_response",
        )
    )

    assert result.provider == "gemini"
    assert result.parsed.answer == "gemini:gemini-3.6-flash ok"
    assert calls == ["gemini:gemini-3.6-flash"]


def test_router_skips_rate_limited_provider_and_uses_next_configured_provider():
    calls: list[str] = []
    router = InfinityLlmRouter(
        settings=_settings(),
        registry=_registry(
            calls=calls,
            gemini_error=ProviderRateLimitError("limited"),
        ),
        sleep=_no_sleep,
    )

    result = asyncio.run(
        router.generate_structured(
            system_prompt="Return JSON.",
            user_payload={"message": "hello"},
            response_model=SimplePayload,
            prompt_id="simple_final_response",
        )
    )

    assert result.provider == "groq"
    assert calls == ["gemini:gemini-3.6-flash", "groq:openai/gpt-oss-20b"]
    assert result.usage["_infinity_ai_router"]["priorErrors"][0]["errorType"] == "ProviderRateLimitError"


def test_router_does_not_retry_rate_limited_provider_before_next_provider():
    calls: list[str] = []
    router = InfinityLlmRouter(
        settings=_settings(llm_max_retries=2),
        registry=_registry(
            calls=calls,
            gemini_error=ProviderRateLimitError("limited"),
        ),
        sleep=_no_sleep,
    )

    result = asyncio.run(
        router.generate_structured(
            system_prompt="Return JSON.",
            user_payload={"message": "hello"},
            response_model=SimplePayload,
            prompt_id="simple_final_response",
        )
    )

    assert result.provider == "groq"
    assert calls == ["gemini:gemini-3.6-flash", "groq:openai/gpt-oss-20b"]


def test_router_does_not_retry_bad_request_provider_before_next_provider():
    calls: list[str] = []
    router = InfinityLlmRouter(
        settings=_settings(llm_max_retries=2),
        registry=_registry(
            calls=calls,
            gemini_error=ProviderRequestError("schema rejected"),
        ),
        sleep=_no_sleep,
    )

    result = asyncio.run(
        router.generate_structured(
            system_prompt="Return JSON.",
            user_payload={"message": "hello"},
            response_model=SimplePayload,
            prompt_id="simple_final_response",
        )
    )

    assert result.provider == "groq"
    assert calls == ["gemini:gemini-3.6-flash", "groq:openai/gpt-oss-20b"]


@pytest.mark.parametrize(
    "finish_reason",
    ["length", "MAX_TOKENS", "FinishReason.MAX_TOKENS", "incomplete"],
)
def test_router_recognizes_incomplete_provider_finishes(finish_reason: str):
    assert _is_incomplete_finish_reason(finish_reason) is True
    assert _is_incomplete_finish_reason("stop") is False


def test_router_falls_through_after_an_incomplete_structured_response():
    calls: list[str] = []
    router = InfinityLlmRouter(
        settings=_settings(),
        registry=_registry(calls=calls, gemini_finish_reason="MAX_TOKENS"),
        sleep=_no_sleep,
    )

    result = asyncio.run(
        router.generate_structured(
            system_prompt="Return JSON.",
            user_payload={"message": "hello"},
            response_model=SimplePayload,
            prompt_id="simple_final_response",
        )
    )

    assert result.provider == "groq"
    assert calls == ["gemini:gemini-3.6-flash", "groq:openai/gpt-oss-20b"]
    assert result.usage["_infinity_ai_router"]["priorErrors"][0]["errorType"] == (
        "LlmValidationError"
    )


@pytest.mark.parametrize("prompt_id", ["simple_turn_plan", "simple_final_response"])
def test_router_replans_once_after_validation_failure_then_falls_back(
    prompt_id: str,
):
    calls: list[str] = []
    router = InfinityLlmRouter(
        settings=_settings(llm_max_retries=2),
        registry=_registry(
            calls=calls,
            gemini_error=LlmValidationError(
                "invalid structured output",
                validation_errors=[
                    {
                        "type": "string_too_long",
                        "loc": ["response"],
                        "msg": "String exceeded the protocol constraint",
                    }
                ],
                rejected_output="private model output",
            ),
        ),
        sleep=_no_sleep,
    )

    result = asyncio.run(
        router.generate_structured(
            system_prompt="Return JSON.",
            user_payload={"message": "hello"},
            response_model=SimplePayload,
            prompt_id=prompt_id,
        )
    )

    assert result.provider == "groq"
    assert calls == [
        "gemini:gemini-3.6-flash",
        "gemini:gemini-3.6-flash",
        "groq:openai/gpt-oss-20b",
    ]
    router_usage = result.usage["_infinity_ai_router"]
    assert router_usage["priorErrors"][0]["errorType"] == "LlmValidationError"
    assert router_usage["priorErrors"][0]["validationErrors"] == [
        {
            "type": "string_too_long",
            "loc": ["response"],
            "msg": "String exceeded the protocol constraint",
        }
    ]
    assert "rejectedOutput" not in router_usage["priorErrors"][0]
    assert [
        attempt["status"] for attempt in router_usage["attemptedProviderModels"]
    ] == ["failed", "failed", "completed"]
    assert [
        attempt.get("attemptKind", "initial")
        for attempt in router_usage["attemptedProviderModels"]
    ] == ["initial", "validation_replan", "initial"]


def test_router_fails_closed_if_structured_output_is_unavailable():
    calls: list[str] = []
    router = InfinityLlmRouter(
        settings=_settings(llm_provider_order_raw="gemini"),
        registry=_registry(calls=calls, gemini_structured=False),
        sleep=_no_sleep,
    )

    with pytest.raises(ProviderUnavailableError):
        asyncio.run(
            router.generate_structured(
                system_prompt="Return JSON.",
                user_payload={"message": "hello"},
                response_model=SimplePayload,
                prompt_id="simple_final_response",
            )
        )

    assert calls == []


def test_router_does_not_fallback_to_deterministic_or_mock_without_provider_key():
    calls: list[str] = []
    router = InfinityLlmRouter(
        settings=_settings(
            llm_provider_order_raw="gemini",
            gemini_api_key="",
            groq_api_key="",
            llm_api_key="",
        ),
        registry=_registry(calls=calls),
        sleep=_no_sleep,
    )

    with pytest.raises(ProviderUnavailableError):
        asyncio.run(
            router.generate_structured(
                system_prompt="Return JSON.",
                user_payload={"message": "hello"},
                response_model=SimplePayload,
                prompt_id="simple_final_response",
            )
        )

    assert calls == []


def test_router_normalizes_provider_metadata():
    calls: list[str] = []
    settings = _settings()
    router = InfinityLlmRouter(
        settings=settings,
        registry=_registry(calls=calls),
        sleep=_no_sleep,
    )

    result = asyncio.run(
        router.generate_structured(
            system_prompt="Return JSON.",
            user_payload={"message": "hello"},
            response_model=SimplePayload,
            prompt_id="agent_move_gate",
        )
    )

    router_usage = result.usage["_infinity_ai_router"]
    assert router_usage["task"] == "planner"
    assert router_usage["selectedProvider"] == "gemini"
    assert router_usage["selectedModel"] == settings.model_for_task(
        provider="gemini",
        task="planner",
    )
    assert router_usage["attemptedProviderModels"] == [
        {
            "provider": "gemini",
            "model": settings.model_for_task(provider="gemini", task="planner"),
            "attempt": 0,
            "status": "completed",
        }
    ]
    assert router_usage["routerLatencyMs"] >= 0
    assert result.metadata is not None
    assert result.metadata["router"] == router_usage


def test_default_gemini_model_is_current_stable_flash():
    settings = _settings(llm_provider_order_raw="gemini")

    assert settings.resolved_model == "gemini-3.6-flash"
    assert settings.model_for_task(provider="gemini", task="composer") == (
        "gemini-3.6-flash"
    )


def test_codex_lb_primary_with_freellm_as_only_provider_fallback():
    settings = _settings(
        llm_provider="router",
        llm_provider_order_raw="codex_lb,freellm",
        codex_lb_api_key="codex-lb-key",
        codex_lb_model="gpt-5.6-luna",
        freellm_api_key="free-key",
        freellm_model="auto",
    )

    assert settings.provider_order == ["codex_lb", "freellm"]
    assert settings.model_for_task(provider="codex_lb", task="planner") == (
        "gpt-5.6-luna"
    )
    assert settings.model_for_task(provider="freellm", task="planner") == "auto"


def test_router_uses_explicit_ordered_model_fallback():
    calls: list[str] = []
    router = InfinityLlmRouter(
        settings=_settings(
            llm_provider_order_raw="gemini",
            gemini_composer_model="gemini-primary",
            llm_allowed_fallback_models_raw="gemini:gemini-2.5-flash",
        ),
        registry=_registry(
            calls=calls,
            gemini_errors_by_model={
                "gemini-primary": ProviderUnavailableError("primary unavailable")
            },
        ),
        sleep=_no_sleep,
    )

    result = asyncio.run(
        router.generate_structured(
            system_prompt="Return JSON.",
            user_payload={"message": "hello"},
            response_model=SimplePayload,
            prompt_id="simple_final_response",
        )
    )

    assert result.provider == "gemini"
    assert result.model == "gemini-2.5-flash"
    assert calls == ["gemini:gemini-primary", "gemini:gemini-2.5-flash"]
    router_usage = result.usage["_infinity_ai_router"]
    assert router_usage["selectedModel"] == "gemini-2.5-flash"
    assert router_usage["attemptedProviderModels"] == [
        {
            "provider": "gemini",
            "model": "gemini-primary",
            "attempt": 0,
            "status": "failed",
            "errorType": "ProviderUnavailableError",
            "error": "primary unavailable",
        },
        {
            "provider": "gemini",
            "model": "gemini-2.5-flash",
            "attempt": 0,
            "status": "completed",
        },
    ]


def test_router_does_not_use_unallowlisted_model_fallback():
    calls: list[str] = []
    router = InfinityLlmRouter(
        settings=_settings(
            llm_provider_order_raw="gemini",
            gemini_composer_model="gemini-primary",
            llm_allowed_fallback_models_raw="",
        ),
        registry=_registry(
            calls=calls,
            gemini_errors_by_model={
                "gemini-primary": ProviderUnavailableError("primary unavailable")
            },
        ),
        sleep=_no_sleep,
    )

    with pytest.raises(ProviderUnavailableError):
        asyncio.run(
            router.generate_structured(
                system_prompt="Return JSON.",
                user_payload={"message": "hello"},
                response_model=SimplePayload,
                prompt_id="simple_final_response",
            )
        )

    assert calls == ["gemini:gemini-primary"]


class FakeOpenAiCompatibleCompletions:
    def __init__(
        self,
        *,
        content: str,
        model: str = "test-model",
        error: Exception | None = None,
        tool_call: dict[str, Any] | None = None,
    ) -> None:
        self.content = content
        self.model = model
        self.error = error
        self.tool_call = tool_call
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        message: dict[str, Any] = {"content": self.content}
        if self.tool_call is not None:
            message["tool_calls"] = [self.tool_call]
        return {
            "id": "completion-1",
            "model": self.model,
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": message,
                }
            ],
            "usage": {
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18,
            },
        }


class FakeOpenAiCompatibleClient:
    def __init__(self, completions: FakeOpenAiCompatibleCompletions) -> None:
        self.completions = completions
        self.chat = type("Chat", (), {"completions": completions})()


class FakeAzureResponsesResponse:
    def __init__(
        self,
        *,
        payload: dict[str, Any],
        status_code: int = 200,
    ) -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = str(payload)

    def json(self) -> dict[str, Any]:
        return self._payload


class FakeAzureResponsesClient:
    def __init__(
        self,
        *,
        payload: dict[str, Any] | None = None,
        status_code: int = 200,
    ) -> None:
        self.payload = payload or {
            "id": "response-1",
            "model": "gpt-5.5-1",
            "status": "completed",
            "output_text": '{"answer":"structured"}',
            "usage": {
                "input_tokens": 13,
                "output_tokens": 5,
                "total_tokens": 18,
            },
        }
        self.status_code = status_code
        self.calls: list[dict[str, Any]] = []

    async def post(self, url: str, **kwargs: Any) -> FakeAzureResponsesResponse:
        self.calls.append({"url": url, **kwargs})
        return FakeAzureResponsesResponse(
            payload=self.payload,
            status_code=self.status_code,
        )


class FakeProviderBadRequest(Exception):
    status_code = 400
    body = {"error": {"message": "schema is invalid: additionalProperties is required"}}


class FakeProviderGeneratedJsonError(Exception):
    status_code = 400
    body = {
        "message": "Generated JSON does not match the expected schema",
        "type": "invalid_request_error",
        "failed_generation": '{"wrong":"field"}',
    }


class FakeProviderRequestTooLarge(Exception):
    status_code = 413
    body = {"error": {"message": "request exceeds the provider token budget"}}


class FakeGeminiModels:
    def __init__(
        self,
        error: Exception | None = None,
        usage_metadata: Any | None = None,
        function_call: Any | None = None,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self.error = error
        self.usage_metadata = usage_metadata
        self.function_call = function_call

    async def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        parts = (
            [type("FakeGeminiPart", (), {"function_call": self.function_call})()]
            if self.function_call is not None
            else []
        )
        candidates = (
            [
                type(
                    "FakeGeminiCandidate",
                    (),
                    {
                        "content": type(
                            "FakeGeminiContent",
                            (),
                            {"parts": parts},
                        )(),
                        "finish_reason": "STOP",
                    },
                )()
            ]
            if parts
            else []
        )
        return type(
            "FakeGeminiResponse",
            (),
            {
                "text": '{"answer":"structured"}',
                "usage_metadata": self.usage_metadata,
                "candidates": candidates,
            },
        )()


class FakeGeminiClient:
    def __init__(self, models: FakeGeminiModels) -> None:
        self.aio = type("Aio", (), {"models": models})()


AGENT_COMMAND_NAMES = {
    "respond",
    "ask",
    "find_mentors",
    "find_content",
    "query_sessions",
    "pause",
}


def _native_ask_arguments() -> dict[str, Any]:
    return {
        "state": {
            "facts": [],
            "remember_goal": False,
            "is_correction": False,
        },
        "safety": {
            "safety_class": "standard",
            "support_mode": "standard",
        },
        "response": "",
        "question": "What would help most right now?",
        "choices": [],
        "requested_information": [
            {"key": "priority", "description": "The user's immediate priority"}
        ],
    }


def test_openai_compatible_agent_turn_allows_plain_assistant_text() -> None:
    completions = FakeOpenAiCompatibleCompletions(
        content="Hi. I'm here.",
    )
    provider = GroqProvider(
        settings=_settings(),
        model="openai/gpt-oss-20b",
        api_key="groq-key",
        client=FakeOpenAiCompatibleClient(completions),
    )

    result = asyncio.run(
        provider.generate_agent_turn(
            system_prompt="Choose one command.",
            user_payload={"user_message": "Hi"},
            tools=agent_command_tools(),
            prompt_id="agent_command",
        )
    )

    payload = completions.calls[0]
    assert payload["tool_choice"] == "auto"
    assert payload["parallel_tool_calls"] is False
    assert {item["function"]["name"] for item in payload["tools"]} == AGENT_COMMAND_NAMES
    assert result.parsed.message == "Hi. I'm here."
    assert result.parsed.tool_call is None


def test_gemini_agent_turn_uses_auto_native_function_calling() -> None:
    function_call = type(
        "FakeGeminiFunctionCall",
        (),
        {
            "id": "call-1",
            "name": "ask",
            "args": _native_ask_arguments(),
        },
    )()
    models = FakeGeminiModels(function_call=function_call)
    provider = GeminiProvider(
        settings=_settings(llm_provider_order_raw="gemini"),
        model="gemini-2.5-flash-lite",
        api_key="gemini-key",
        client=FakeGeminiClient(models),
    )

    result = asyncio.run(
        provider.generate_agent_turn(
            system_prompt="Choose one command.",
            user_payload={"user_message": "Hi"},
            tools=agent_command_tools(),
            prompt_id="agent_command",
        )
    )

    config = models.calls[0]["config"]
    declarations = config.tools[0].function_declarations
    assert config.tool_config.function_calling_config.mode.value == "AUTO"
    assert not config.tool_config.function_calling_config.allowed_function_names
    assert {declaration.name for declaration in declarations} == AGENT_COMMAND_NAMES
    assert result.parsed.tool_call is not None
    assert result.parsed.tool_call.name == "ask"


def test_azure_responses_agent_turn_uses_auto_native_function_calling() -> None:
    responses_client = FakeAzureResponsesClient(
        payload={
            "id": "response-1",
            "model": "gpt-5.4-mini",
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "id": "item-1",
                    "call_id": "call-1",
                    "name": "ask",
                    "arguments": json.dumps(_native_ask_arguments()),
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        }
    )
    provider = AzureFoundryProvider(
        settings=_settings(
            llm_provider_order_raw="azure",
            azure_api_key="azure-key",
            azure_endpoint=(
                "https://example.cognitiveservices.azure.com/openai/responses"
                "?api-version=2025-04-01-preview"
            ),
            azure_model="gpt-5.4-mini",
        ),
        model="gpt-5.4-mini",
        api_key="azure-key",
        responses_client=responses_client,
    )

    result = asyncio.run(
        provider.generate_agent_turn(
            system_prompt="Choose one command.",
            user_payload={"user_message": "Hi"},
            tools=agent_command_tools(),
            prompt_id="agent_command",
        )
    )

    payload = responses_client.calls[0]["json"]
    assert payload["tool_choice"] == "auto"
    assert payload["parallel_tool_calls"] is False
    assert {tool["name"] for tool in payload["tools"]} == AGENT_COMMAND_NAMES
    assert result.parsed.tool_call is not None
    assert result.parsed.tool_call.name == "ask"


def test_router_repairs_agent_action_arguments_without_changing_the_action() -> None:
    class RepairingProvider(LlmProvider):
        provider_name = "gemini"

        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def generate_structured(self, **kwargs: Any) -> LlmCallResult[Any]:
            raise AssertionError("structured generation is not used")

        async def generate_agent_turn(
            self,
            *,
            system_prompt: str,
            user_payload: dict[str, Any],
            tools: list[LlmToolDefinition],
            prompt_id: str,
            prompt_version: str = "v1",
        ) -> LlmCallResult[LlmAgentTurn]:
            self.calls.append(
                {
                    "payload": user_payload,
                    "tools": [tool.name for tool in tools],
                }
            )
            if len(self.calls) == 1:
                raise LlmValidationError(
                    "ask arguments were invalid",
                    validation_errors=[
                        {
                            "type": "missing",
                            "loc": ["message"],
                            "msg": "Field required",
                        }
                    ],
                    rejected_output='{"name":"ask","arguments":{}}',
                    selected_tool_name="ask",
                )
            parsed, schema_name = validate_tool_call(
                tools=tools,
                name="ask",
                arguments=_native_ask_arguments(),
                call_id="call-2",
            )
            return LlmCallResult(
                parsed=LlmAgentTurn(tool_call=parsed),
                provider=self.provider_name,
                model="gemini-test",
                prompt_id=prompt_id,
                prompt_version=prompt_version,
                prompt_hash="hash",
                schema_name=schema_name,
                latency_ms=1,
                usage={"total_tokens": 1},
                finish_reason="stop",
                tool_calls=[parsed.model_dump(mode="json")],
            )

    provider = RepairingProvider()
    router = InfinityLlmRouter(
        settings=_settings(
            llm_provider_order_raw="gemini",
            gemini_planner_model="gemini-test",
        ),
        registry={
            "gemini": ProviderRegistration(
                name="gemini",
                factory=lambda config: provider,
            )
        },
        sleep=_no_sleep,
    )

    result = asyncio.run(
        router.generate_agent_turn(
            system_prompt="Choose one command.",
            user_payload={"user_message": "Hi"},
            tools=agent_command_tools(),
            prompt_id="agent_command",
        )
    )

    assert set(provider.calls[0]["tools"]) == AGENT_COMMAND_NAMES
    assert provider.calls[1]["tools"] == ["ask"]
    assert "validation_replan" in provider.calls[1]["payload"]
    assert result.parsed.tool_call is not None
    assert result.parsed.tool_call.name == "ask"


class FakeGeminiServerError(Exception):
    code = 503
    body = {"error": {"message": "model capacity is temporarily unavailable"}}


class FakeGeminiClientError(Exception):
    code = 400
    body = {"error": {"message": "response schema is not accepted"}}


def test_gemini_flash_lite_uses_thinking_budget_and_default_sampling():
    models = FakeGeminiModels()
    provider = GeminiProvider(
        settings=_settings(llm_provider_order_raw="gemini"),
        model="gemini-2.5-flash-lite",
        api_key="gemini-key",
        client=FakeGeminiClient(models),
    )

    result = asyncio.run(
        provider.generate_structured(
            system_prompt="Return JSON.",
            user_payload={"message": "hello"},
            response_model=SimplePayload,
            prompt_id="simple_final_response",
        )
    )

    assert result.provider == "gemini"
    assert result.model == "gemini-2.5-flash-lite"
    config = models.calls[0]["config"]
    assert config.thinking_config.thinking_budget == 0
    assert config.thinking_config.thinking_level is None
    assert config.temperature is None
    assert config.max_output_tokens == provider._settings.max_output_tokens_for_provider(
        "gemini"
    )
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema["title"] == "SimplePayload"
    assert "Match this JSON schema" not in config.system_instruction


def test_gemini_3_uses_thinking_level():
    models = FakeGeminiModels()
    provider = GeminiProvider(
        settings=_settings(llm_provider_order_raw="gemini"),
        model="gemini-3.6-flash",
        api_key="gemini-key",
        client=FakeGeminiClient(models),
    )

    asyncio.run(
        provider.generate_structured(
            system_prompt="Return JSON.",
            user_payload={"message": "hello"},
            response_model=SimplePayload,
            prompt_id="simple_final_response",
        )
    )

    config = models.calls[0]["config"]
    assert config.thinking_config.thinking_level == "MEDIUM"
    assert config.thinking_config.thinking_budget is None


def test_gemma_omits_unsupported_thinking_config():
    models = FakeGeminiModels()
    provider = GeminiProvider(
        settings=_settings(llm_provider_order_raw="gemini"),
        model="gemma-4-31b-it",
        api_key="gemini-key",
        client=FakeGeminiClient(models),
    )

    asyncio.run(
        provider.generate_structured(
            system_prompt="Return JSON.",
            user_payload={"message": "hello"},
            response_model=SimplePayload,
            prompt_id="simple_final_response",
        )
    )

    assert models.calls[0]["config"].thinking_config is None


def test_gemini_provider_uses_native_response_schema_not_prompt_schema():
    models = FakeGeminiModels()
    provider = GeminiProvider(
        settings=_settings(llm_provider_order_raw="gemini"),
        model="gemini-2.5-flash-lite",
        api_key="gemini-key",
        client=FakeGeminiClient(models),
    )

    asyncio.run(
        provider.generate_structured(
            system_prompt="You are a structured planner.",
            user_payload={"message": "hello"},
            response_model=StrictSchemaPayload,
            prompt_id="simple_final_response",
        )
    )

    request = models.calls[0]
    config = request["config"]
    assert request["contents"] == '{"message": "hello"}'
    assert config.system_instruction == "You are a structured planner."
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema["title"] == "StrictSchemaPayload"
    assert config.response_json_schema["properties"]["nested"]["$ref"] == "#/$defs/NestedPayload"
    assert "StrictSchemaPayload" not in config.system_instruction
    assert "JSON schema" not in config.system_instruction


def test_gemini_schema_keeps_supported_array_bounds_and_defers_value_bounds():
    raw_schema = ConstrainedPayload.model_json_schema()
    provider_schema = _gemini_response_schema(raw_schema)
    provider_schema_text = json.dumps(provider_schema)

    assert provider_schema["properties"].keys() == raw_schema["properties"].keys()
    assert provider_schema["required"] == raw_schema["required"]
    assert provider_schema["properties"]["labels"]["minItems"] == 1
    assert provider_schema["properties"]["labels"]["maxItems"] == 3
    for constraint in ("maximum", "minimum", "maxLength", "minLength", "pattern"):
        assert f'"{constraint}"' not in provider_schema_text
    with pytest.raises(ValueError):
        ConstrainedPayload(score=2, labels=[], code="INVALID")


def test_gemini_provider_normalizes_usage_metadata():
    usage_metadata = type(
        "FakeGeminiUsageMetadata",
        (),
        {
            "model_dump": lambda self: {
                "prompt_token_count": 11,
                "candidates_token_count": 7,
                "thoughts_token_count": 3,
                "tool_use_prompt_token_count": 2,
                "total_token_count": 23,
                "cached_content_token_count": 5,
            }
        },
    )()
    provider = GeminiProvider(
        settings=_settings(llm_provider_order_raw="gemini"),
        model="gemini-3.5-flash-lite",
        api_key="gemini-key",
        client=FakeGeminiClient(FakeGeminiModels(usage_metadata=usage_metadata)),
    )

    result = asyncio.run(
        provider.generate_structured(
            system_prompt="Return JSON.",
            user_payload={"message": "hello"},
            response_model=SimplePayload,
            prompt_id="simple_final_response",
        )
    )

    assert result.usage["prompt_tokens"] == 13
    assert result.usage["completion_tokens"] == 10
    assert result.usage["total_tokens"] == 23
    assert result.usage["cached_tokens"] == 5


def test_gemini_provider_preserves_server_status_and_safe_error_detail():
    provider = GeminiProvider(
        settings=_settings(llm_provider_order_raw="gemini"),
        model="gemini-2.5-flash-lite",
        api_key="gemini-key",
        client=FakeGeminiClient(FakeGeminiModels(FakeGeminiServerError())),
    )

    with pytest.raises(ProviderUnavailableError) as exc_info:
        asyncio.run(
            provider.generate_structured(
                system_prompt="Return JSON.",
                user_payload={"message": "hello"},
                response_model=SimplePayload,
                prompt_id="simple_final_response",
            )
        )

    assert "status 503" in str(exc_info.value)
    assert "model capacity is temporarily unavailable" in str(exc_info.value)


def test_gemini_provider_classifies_client_errors_without_hiding_detail():
    provider = GeminiProvider(
        settings=_settings(llm_provider_order_raw="gemini"),
        model="gemini-2.5-flash-lite",
        api_key="gemini-key",
        client=FakeGeminiClient(FakeGeminiModels(FakeGeminiClientError())),
    )

    with pytest.raises(ProviderRequestError) as exc_info:
        asyncio.run(
            provider.generate_structured(
                system_prompt="Return JSON.",
                user_payload={"message": "hello"},
                response_model=SimplePayload,
                prompt_id="simple_final_response",
            )
        )

    assert "status 400" in str(exc_info.value)
    assert "response schema is not accepted" in str(exc_info.value)


def test_groq_provider_mocked_structured_output_success():
    completions = FakeOpenAiCompatibleCompletions(
        content='{"answer":"structured"}',
        model="openai/gpt-oss-20b",
    )
    provider = GroqProvider(
        settings=_settings(),
        model="openai/gpt-oss-20b",
        api_key="groq-key",
        client=FakeOpenAiCompatibleClient(completions),
    )

    result = asyncio.run(
        provider.generate_structured(
            system_prompt="Return JSON.",
            user_payload={"message": "hello"},
            response_model=SimplePayload,
            prompt_id="simple_final_response",
        )
    )

    assert result.parsed.answer == "structured"
    assert result.provider == "groq"
    assert result.model == "openai/gpt-oss-20b"
    request = completions.calls[0]
    assert request["model"] == "openai/gpt-oss-20b"
    assert request["response_format"]["type"] == "json_schema"
    assert request["response_format"]["json_schema"]["strict"] is True
    assert request["response_format"]["json_schema"]["schema"]["title"] == "SimplePayload"
    assert request["max_completion_tokens"] == 1024
    assert request["reasoning_effort"] == "low"
    assert result.metadata is not None
    assert result.metadata["reasoningEffort"] == "low"


def test_freellm_provider_mocked_structured_output_success():
    completions = FakeOpenAiCompatibleCompletions(
        content='{"answer":"structured"}',
        model="resolved-upstream-model",
    )
    provider = FreeLlmProvider(
        settings=_settings(
            llm_provider="freellm",
            llm_provider_order_raw="freellm",
            freellm_api_key="local-key",
            freellm_base_url="http://127.0.0.1:31415/v1",
            freellm_model="auto",
        ),
        model="auto",
        api_key="local-key",
        client=FakeOpenAiCompatibleClient(completions),
    )

    result = asyncio.run(
        provider.generate_structured(
            system_prompt="Return JSON.",
            user_payload={"message": "hello"},
            response_model=SimplePayload,
            prompt_id="simple_final_response",
        )
    )

    request = completions.calls[0]
    assert result.provider == "freellm"
    assert result.model == "resolved-upstream-model"
    assert result.parsed.answer == "structured"
    assert request["model"] == "auto"
    assert request["response_format"]["json_schema"]["strict"] is True
    assert result.metadata == {
        "actualModel": "resolved-upstream-model",
        "actualProvider": "freellm",
        "configuredModel": "auto",
    }


def test_codex_lb_provider_uses_luna_and_strict_structured_output():
    completions = FakeOpenAiCompatibleCompletions(
        content='{"answer":"structured"}',
        model="gpt-5.6-luna",
    )
    provider = CodexLbProvider(
        settings=_settings(
            llm_provider="router",
            llm_provider_order_raw="codex_lb,freellm",
            codex_lb_api_key="codex-lb-key",
            codex_lb_base_url="http://127.0.0.1:2455/v1",
            codex_lb_model="gpt-5.6-luna",
            codex_lb_reasoning_effort="medium",
        ),
        model="gpt-5.6-luna",
        api_key="codex-lb-key",
        client=FakeOpenAiCompatibleClient(completions),
    )

    result = asyncio.run(
        provider.generate_structured(
            system_prompt="Return JSON.",
            user_payload={"message": "hello"},
            response_model=SimplePayload,
            prompt_id="simple_final_response",
        )
    )

    request = completions.calls[0]
    assert result.provider == "codex_lb"
    assert result.model == "gpt-5.6-luna"
    assert result.parsed.answer == "structured"
    assert request["model"] == "gpt-5.6-luna"
    assert request["reasoning_effort"] == "medium"
    assert request["response_format"]["json_schema"]["strict"] is True
    assert result.metadata == {
        "actualModel": "gpt-5.6-luna",
        "actualProvider": "codex_lb",
        "configuredModel": "gpt-5.6-luna",
        "gatewayBaseUrl": "http://127.0.0.1:2455/v1",
        "reasoningEffort": "medium",
    }


def test_groq_provider_uses_configured_reasoning_effort():
    completions = FakeOpenAiCompatibleCompletions(
        content='{"answer":"structured"}',
        model="openai/gpt-oss-20b",
    )
    provider = GroqProvider(
        settings=_settings(groq_reasoning_effort="high"),
        model="openai/gpt-oss-20b",
        api_key="groq-key",
        client=FakeOpenAiCompatibleClient(completions),
    )

    asyncio.run(
        provider.generate_structured(
            system_prompt="Return JSON.",
            user_payload={"message": "hello"},
            response_model=SimplePayload,
            prompt_id="simple_final_response",
        )
    )

    assert completions.calls[0]["reasoning_effort"] == "high"


def test_groq_provider_disables_sdk_retries_so_router_controls_backoff():
    provider = GroqProvider(
        settings=_settings(),
        model="openai/gpt-oss-20b",
        api_key="groq-key",
    )

    assert provider._client.max_retries == 0


def test_groq_provider_sends_strict_json_schema_subset():
    completions = FakeOpenAiCompatibleCompletions(
        content='{"answer":"structured","nested":{"label":null,"tags":[]}}',
        model="openai/gpt-oss-20b",
    )
    provider = GroqProvider(
        settings=_settings(),
        model="openai/gpt-oss-20b",
        api_key="groq-key",
        client=FakeOpenAiCompatibleClient(completions),
    )

    asyncio.run(
        provider.generate_structured(
            system_prompt="Return JSON.",
            user_payload={"message": "hello"},
            response_model=StrictSchemaPayload,
            prompt_id="simple_final_response",
        )
    )

    schema = completions.calls[0]["response_format"]["json_schema"]["schema"]
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["answer", "nested"]
    assert schema["$defs"]["NestedPayload"]["additionalProperties"] is False
    assert schema["$defs"]["NestedPayload"]["required"] == ["label", "tags"]
    assert "default" not in str(schema)


def test_strict_schema_prunes_optional_arbitrary_metadata_objects():
    completions = FakeOpenAiCompatibleCompletions(
        content='{"answer":"structured","metadata":{}}',
        model="openai/gpt-oss-20b",
    )
    provider = GroqProvider(
        settings=_settings(),
        model="openai/gpt-oss-20b",
        api_key="groq-key",
        client=FakeOpenAiCompatibleClient(completions),
    )

    asyncio.run(
        provider.generate_structured(
            system_prompt="Return JSON.",
            user_payload={"message": "hello"},
            response_model=MetadataPayload,
            prompt_id="simple_final_response",
        )
    )

    schema = completions.calls[0]["response_format"]["json_schema"]["schema"]
    assert "metadata" not in schema["properties"]
    assert "metadata" not in schema["required"]
    assert "default" not in str(schema)


def test_groq_provider_bad_request_includes_safe_provider_detail():
    completions = FakeOpenAiCompatibleCompletions(
        content="",
        error=FakeProviderBadRequest(),
    )
    provider = GroqProvider(
        settings=_settings(),
        model="openai/gpt-oss-20b",
        api_key="groq-key",
        client=FakeOpenAiCompatibleClient(completions),
    )

    with pytest.raises(ProviderRequestError, match="schema is invalid"):
        asyncio.run(
            provider.generate_structured(
                system_prompt="Return JSON.",
                user_payload={"message": "hello"},
                response_model=SimplePayload,
                prompt_id="simple_final_response",
            )
        )


def test_groq_generated_json_rejection_is_a_retryable_validation_error():
    completions = FakeOpenAiCompatibleCompletions(
        content="",
        error=FakeProviderGeneratedJsonError(),
    )
    provider = GroqProvider(
        settings=_settings(),
        model="openai/gpt-oss-20b",
        api_key="groq-key",
        client=FakeOpenAiCompatibleClient(completions),
    )

    with pytest.raises(LlmValidationError) as exc_info:
        asyncio.run(
            provider.generate_structured(
                system_prompt="Return JSON.",
                user_payload={"message": "hello"},
                response_model=SimplePayload,
                prompt_id="simple_turn_plan",
            )
        )

    assert exc_info.value.rejected_output == '{"wrong":"field"}'


def test_groq_provider_treats_oversized_request_as_non_retryable_request_error():
    completions = FakeOpenAiCompatibleCompletions(
        content="",
        error=FakeProviderRequestTooLarge(),
    )
    provider = GroqProvider(
        settings=_settings(),
        model="openai/gpt-oss-20b",
        api_key="groq-key",
        client=FakeOpenAiCompatibleClient(completions),
    )

    with pytest.raises(ProviderRequestError, match="provider token budget"):
        asyncio.run(
            provider.generate_structured(
                system_prompt="Return JSON.",
                user_payload={"message": "hello"},
                response_model=SimplePayload,
                prompt_id="simple_final_response",
            )
        )


def test_groq_provider_invalid_json_or_schema_fails_loudly():
    completions = FakeOpenAiCompatibleCompletions(content='{"wrong":"field"}')
    provider = GroqProvider(
        settings=_settings(),
        model="openai/gpt-oss-20b",
        api_key="groq-key",
        client=FakeOpenAiCompatibleClient(completions),
    )

    with pytest.raises(LlmValidationError) as exc_info:
        asyncio.run(
            provider.generate_structured(
                system_prompt="Return JSON.",
                user_payload={"message": "hello"},
                response_model=SimplePayload,
                prompt_id="simple_final_response",
            )
        )
    error_text = str(exc_info.value)
    assert "answer" in error_text
    assert "Field required" in error_text


def test_azure_responses_validation_error_includes_field_detail():
    responses_client = FakeAzureResponsesClient(
        payload={
            "id": "response-1",
            "model": "gpt-5.4-mini",
            "status": "completed",
            "output_text": '{"conversation_act":"goal_help"}',
            "usage": {
                "input_tokens": 13,
                "output_tokens": 5,
                "total_tokens": 18,
            },
        }
    )
    api_url = (
        "https://aimodel-advista.cognitiveservices.azure.com/openai/responses"
        "?api-version=2025-04-01-preview"
    )
    provider = AzureFoundryProvider(
        settings=_settings(
            llm_provider_order_raw="azure",
            azure_api_key="azure-key",
            azure_endpoint=api_url,
            azure_model="gpt-5.4-mini",
        ),
        model="gpt-5.4-mini",
        api_key="azure-key",
        responses_client=responses_client,
    )

    with pytest.raises(LlmValidationError) as exc_info:
        asyncio.run(
            provider.generate_structured(
                system_prompt="Return JSON.",
                user_payload={"message": "hello"},
                response_model=SimpleTurnPlan,
                prompt_id="simple_turn_plan",
            )
        )
    error_text = str(exc_info.value)
    assert "action_payload" in error_text
    assert "decision" in error_text
    assert "Field required" in error_text


def test_validation_error_detail_serializes_value_error_context():
    errors = [
        {
            "type": "value_error",
            "loc": ("response_plan",),
            "msg": "Value error",
            "ctx": {"error": ValueError("ask_user decisions require a question response block")},
        }
    ]

    safe_errors = _json_safe_validation_errors(errors)

    encoded = json.dumps(safe_errors)
    assert "ask_user decisions require a question response block" in encoded


def test_openrouter_request_includes_strict_routing_and_schema_controls():
    completions = FakeOpenAiCompatibleCompletions(
        content='{"answer":"structured"}',
        model="openai/gpt-oss-20b",
    )
    provider = OpenRouterProvider(
        settings=_settings(
            llm_provider_order_raw="openrouter",
            openrouter_api_key="openrouter-key",
            openrouter_model="openai/gpt-oss-20b",
            openrouter_provider_order_raw="groq",
        ),
        model="openai/gpt-oss-20b",
        api_key="openrouter-key",
        client=FakeOpenAiCompatibleClient(completions),
    )

    result = asyncio.run(
        provider.generate_structured(
            system_prompt="Return JSON.",
            user_payload={"message": "hello"},
            response_model=SimplePayload,
            prompt_id="simple_final_response",
        )
    )

    assert result.provider == "openrouter"
    request = completions.calls[0]
    assert request["response_format"]["json_schema"]["strict"] is True
    assert request["extra_body"]["provider"] == {
        "order": ["groq"],
        "allow_fallbacks": False,
        "require_parameters": True,
    }
    assert result.metadata is not None
    assert result.metadata["openrouterRequireParameters"] is True


def test_default_provider_registry_includes_strict_providers():
    registry = default_provider_registry(_settings())

    assert "azure" in registry
    assert registry["azure"].supports_strict_structured_output is True
    assert "codex_lb" in registry
    assert registry["codex_lb"].supports_strict_structured_output is True
    assert "freellm" in registry
    assert registry["freellm"].supports_strict_structured_output is True


def test_azure_provider_uses_foundry_models_endpoint_and_strict_schema():
    completions = FakeOpenAiCompatibleCompletions(
        content='{"answer":"structured"}',
        model="gpt-4o",
    )
    provider = AzureFoundryProvider(
        settings=_settings(
            llm_provider_order_raw="azure",
            azure_api_key="azure-key",
            azure_endpoint="https://foundry-resource.services.ai.azure.com",
            azure_model="gpt-4o",
        ),
        model="gpt-4o",
        api_key="azure-key",
        client=FakeOpenAiCompatibleClient(completions),
    )

    result = asyncio.run(
        provider.generate_structured(
            system_prompt="Return JSON.",
            user_payload={"message": "hello"},
            response_model=SimplePayload,
            prompt_id="simple_final_response",
        )
    )

    assert provider.base_url == "https://foundry-resource.services.ai.azure.com/models"
    assert result.provider == "azure"
    assert result.model == "gpt-4o"
    request = completions.calls[0]
    assert request["model"] == "gpt-4o"
    assert request["response_format"]["type"] == "json_schema"
    assert request["response_format"]["json_schema"]["strict"] is True
    assert result.metadata is not None
    assert result.metadata["azureEndpointMode"] == "foundry_models"
    assert result.metadata["azureApiVersion"] == "2024-05-01-preview"


def test_azure_provider_supports_explicit_openai_v1_endpoint():
    provider = AzureFoundryProvider(
        settings=_settings(
            llm_provider_order_raw="azure",
            azure_api_key="azure-key",
            azure_endpoint="https://aoai-resource.openai.azure.com",
            azure_model="gpt-4o-mini",
        ),
        model="gpt-4o-mini",
        api_key="azure-key",
        client=FakeOpenAiCompatibleClient(
            FakeOpenAiCompatibleCompletions(content='{"answer":"structured"}')
        ),
    )

    assert provider.base_url == "https://aoai-resource.openai.azure.com/openai/v1"


def test_azure_provider_fails_closed_without_endpoint():
    provider = AzureFoundryProvider(
        settings=_settings(
            llm_provider_order_raw="azure",
            azure_api_key="azure-key",
            azure_endpoint="",
            azure_model="gpt-4o",
        ),
        model="gpt-4o",
        api_key="azure-key",
        client=FakeOpenAiCompatibleClient(
            FakeOpenAiCompatibleCompletions(content='{"answer":"structured"}')
        ),
    )

    with pytest.raises(ProviderUnavailableError, match="INFINITY_AI_AZURE_ENDPOINT"):
        asyncio.run(
            provider.generate_structured(
                system_prompt="Return JSON.",
                user_payload={"message": "hello"},
                response_model=SimplePayload,
                prompt_id="simple_final_response",
            )
        )


def test_azure_provider_fails_closed_without_model():
    provider = AzureFoundryProvider(
        settings=_settings(
            llm_provider_order_raw="azure",
            azure_api_key="azure-key",
            azure_endpoint="https://foundry-resource.services.ai.azure.com",
            azure_model=None,
        ),
        model="",
        api_key="azure-key",
        client=FakeOpenAiCompatibleClient(
            FakeOpenAiCompatibleCompletions(content='{"answer":"structured"}')
        ),
    )

    with pytest.raises(ProviderUnavailableError, match="INFINITY_AI_AZURE_MODEL"):
        asyncio.run(
            provider.generate_structured(
                system_prompt="Return JSON.",
                user_payload={"message": "hello"},
                response_model=SimplePayload,
                prompt_id="simple_final_response",
            )
        )


def test_azure_provider_supports_full_responses_api_url_with_strict_schema():
    responses_client = FakeAzureResponsesClient()
    api_url = (
        "https://aimodel-advista.cognitiveservices.azure.com/openai/responses"
        "?api-version=2025-04-01-preview"
    )
    provider = AzureFoundryProvider(
        settings=_settings(
            llm_provider_order_raw="azure",
            azure_api_key="azure-key",
            azure_endpoint=api_url,
            azure_model="gpt-5.5-1",
        ),
        model="gpt-5.5-1",
        api_key="azure-key",
        responses_client=responses_client,
    )

    result = asyncio.run(
        provider.generate_structured(
            system_prompt="Return JSON.",
            user_payload={"message": "hello"},
            response_model=SimplePayload,
            prompt_id="simple_final_response",
        )
    )

    assert result.provider == "azure"
    assert result.model == "gpt-5.5-1"
    assert result.parsed.answer == "structured"
    assert result.usage["input_tokens"] == 13
    assert result.usage["prompt_tokens"] == 13
    assert result.metadata["azureEndpointMode"] == "responses_api"
    request = responses_client.calls[0]
    assert request["url"] == api_url
    assert request["headers"]["Authorization"] == "Bearer azure-key"
    assert request["json"]["model"] == "gpt-5.5-1"
    assert request["json"]["max_output_tokens"] == (
        provider._settings.max_output_tokens_for_provider("azure")
    )
    assert request["json"]["input"][0]["role"] == "system"
    assert request["json"]["input"][1]["role"] == "user"
    assert "SimplePayload" not in request["json"]["input"][0]["content"][0]["text"]
    assert "SimplePayload" not in request["json"]["input"][1]["content"][0]["text"]
    response_format = request["json"]["text"]["format"]
    assert response_format["type"] == "json_schema"
    assert response_format["name"] == "simplepayload"
    assert response_format["strict"] is True
    assert response_format["schema"]["additionalProperties"] is False


def test_azure_responses_uses_valid_structured_part_when_output_text_has_trailing_text():
    responses_client = FakeAzureResponsesClient(
        payload={
            "id": "response-1",
            "model": "gpt-5.4-mini",
            "status": "completed",
            "output_text": '{"answer":"structured"}\nextra trailing text',
            "output": [
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": '{"answer":"structured"}',
                        }
                    ],
                }
            ],
            "usage": {
                "input_tokens": 13,
                "output_tokens": 5,
                "total_tokens": 18,
            },
        }
    )
    api_url = (
        "https://aimodel-advista.cognitiveservices.azure.com/openai/responses"
        "?api-version=2025-04-01-preview"
    )
    provider = AzureFoundryProvider(
        settings=_settings(
            llm_provider_order_raw="azure",
            azure_api_key="azure-key",
            azure_endpoint=api_url,
            azure_model="gpt-5.4-mini",
        ),
        model="gpt-5.4-mini",
        api_key="azure-key",
        responses_client=responses_client,
    )

    result = asyncio.run(
        provider.generate_structured(
            system_prompt="Return JSON.",
            user_payload={"message": "hello"},
            response_model=SimplePayload,
            prompt_id="simple_final_response",
        )
    )

    assert result.parsed.answer == "structured"


def test_azure_responses_trailing_text_without_valid_structured_part_fails_loudly():
    responses_client = FakeAzureResponsesClient(
        payload={
            "id": "response-1",
            "model": "gpt-5.4-mini",
            "status": "completed",
            "output_text": '{"answer":"structured"}\nextra trailing text',
            "usage": {
                "input_tokens": 13,
                "output_tokens": 5,
                "total_tokens": 18,
            },
        }
    )
    api_url = (
        "https://aimodel-advista.cognitiveservices.azure.com/openai/responses"
        "?api-version=2025-04-01-preview"
    )
    provider = AzureFoundryProvider(
        settings=_settings(
            llm_provider_order_raw="azure",
            azure_api_key="azure-key",
            azure_endpoint=api_url,
            azure_model="gpt-5.4-mini",
        ),
        model="gpt-5.4-mini",
        api_key="azure-key",
        responses_client=responses_client,
    )

    with pytest.raises(LlmValidationError) as exc_info:
        asyncio.run(
            provider.generate_structured(
                system_prompt="Return JSON.",
                user_payload={"message": "hello"},
                response_model=SimplePayload,
                prompt_id="simple_final_response",
            )
        )

    assert "trailing characters" in str(exc_info.value)


def test_azure_responses_simple_turn_plan_schema_has_typed_context_values():
    turn_plan_payload = {
        "action_payload": {
            "action": "respond",
            "active_flow": "goal_companion",
            "governance": {
                "user_class": "exploring",
                "depth_mode": "standard",
                "exit_mode": "none",
                "request_memory_evaluation": False,
            },
            "response_blocks": [
                {"type": "insight", "content": "A grounded response."}
            ],
        },
        "decision": {
            "conversation_act": "goal_help",
            "engagement_state": "active_request",
            "user_feedback": "none",
            "phase": "mini_clarity",
        },
        "context": {
            "context_updates": [
                {"key": "timeline", "value": "this year"},
                {"key": "constraints", "value": ["budget", 25, True, None]},
            ],
        },
    }
    responses_client = FakeAzureResponsesClient(
        payload={
            "id": "response-1",
            "model": "gpt-5.4-mini",
            "status": "completed",
            "output_text": json.dumps(turn_plan_payload),
            "usage": {
                "input_tokens": 13,
                "output_tokens": 5,
                "total_tokens": 18,
            },
        }
    )
    api_url = (
        "https://aimodel-advista.cognitiveservices.azure.com/openai/responses"
        "?api-version=2025-04-01-preview"
    )
    provider = AzureFoundryProvider(
        settings=_settings(
            llm_provider_order_raw="azure",
            azure_api_key="azure-key",
            azure_endpoint=api_url,
            azure_model="gpt-5.4-mini",
        ),
        model="gpt-5.4-mini",
        api_key="azure-key",
        responses_client=responses_client,
    )

    result = asyncio.run(
        provider.generate_structured(
            system_prompt="Return a turn plan.",
            user_payload={"message": "this year"},
            response_model=SimpleTurnPlan,
            prompt_id="simple_turn_plan",
        )
    )

    assert result.parsed.context.context_updates[0].value == "this year"
    schema = responses_client.calls[0]["json"]["text"]["format"]["schema"]
    payload_schema = schema["$defs"]["ContextValueEntry"]["properties"]["value"]
    payload_value_schema = schema["$defs"]["ContextValueEntry"]["properties"]["value"]
    assert "anyOf" in payload_value_schema
    assert all("type" in branch for branch in payload_value_schema["anyOf"])
    assert_no_json_integer_type(payload_schema)
    assert_no_arbitrary_maps(schema)


def test_active_simple_runtime_schemas_do_not_require_hidden_rationale_fields():
    for response_model in (
        SimpleTurnPlan,
        SimpleGoalMemoryDecision,
    ):
        schema_text = json.dumps(response_model.model_json_schema())
        assert "internal_rationale" not in schema_text


def test_simple_turn_plan_keeps_runtime_bookkeeping_out_of_main_schema():
    plan_schema = SimpleTurnPlan.model_json_schema()
    strict_plan_schema = _strict_json_schema(plan_schema)

    assert set(plan_schema["properties"]) == {
        "action_payload",
        "decision",
        "context",
    }
    assert set(plan_schema["$defs"]["SimpleTurnGovernance"]["properties"]) == {
        "user_class",
        "depth_mode",
        "exit_mode",
        "request_memory_evaluation",
        "support_mode",
    }
    assert set(plan_schema["$defs"]["SimpleContextContinuity"]["properties"]) == {
        "relation",
    }
    assert set(plan_schema["$defs"]["SimplePendingResolution"]["properties"]) == {
        "status"
    }
    assert "context_updates" in plan_schema["$defs"]["SimpleTurnContext"][
        "properties"
    ]
    assert "signal_context" not in plan_schema["$defs"]["SimpleTurnContext"][
        "properties"
    ]
    assert "memory_proposals" not in strict_plan_schema["required"]
    schema_text = json.dumps(plan_schema)
    for runtime_field in (
        "required_tools",
        "authorized_tools",
        "denied_tools",
        "memory_evaluation_authorized",
    ):
        assert runtime_field not in schema_text
    assert "memory_proposals" in SimpleGoalMemoryDecision.model_json_schema()["properties"]
    assert set(SessionQueryRequest.model_json_schema()["properties"]) == {"query"}


def test_session_query_accepts_provider_null_for_unused_collections():
    request = SessionQueryRequest(
        mode="search",
        mentor_user_ids=None,
        statuses=None,
        temporal_scope="upcoming",
    )
    schema = _strict_json_schema(SessionQueryRequest.model_json_schema())

    assert request.mentor_user_ids == []
    assert request.statuses == []
    mentor_ids_schema = schema["$defs"]["SessionSearchQuery"]["properties"][
        "mentor_user_ids"
    ]
    assert {branch.get("type") for branch in mentor_ids_schema["anyOf"]} == {
        "array",
        "null",
    }


def test_context_value_entry_normalizes_integers_to_schema_safe_numbers() -> None:
    entry = ContextValueEntry(key="budget", value=22)
    list_entry = ContextValueEntry(key="scores", value=[1, 2.5, True, "kept"])

    assert entry.value == 22.0
    assert list_entry.value == [1.0, 2.5, True, "kept"]
    assert_no_json_integer_type(
        ContextValueEntry.model_json_schema()["properties"]["value"]
    )


def test_simple_pending_resolution_contains_only_semantic_status() -> None:
    resolution = SimplePendingResolution(status="answered")

    assert resolution.model_dump() == {"status": "answered"}


def test_structured_json_strips_unsafe_control_characters() -> None:
    parsed = validate_structured_json(
        SimplePayload,
        '{"answer":"safe\\u0000text\\nkept"}',
    )

    assert parsed.answer == "safetext\nkept"
