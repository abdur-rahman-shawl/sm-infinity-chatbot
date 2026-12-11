import json
from typing import Any, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

from app.core.config import Settings, get_settings
from app.core.errors import (
    LlmValidationError,
    ProviderRequestError,
    ProviderRateLimitError,
    ProviderUnavailableError,
)
from app.llm.provider import (
    LlmAgentTurn,
    LlmCallResult,
    LlmProvider,
    LlmToolCall,
    LlmToolDefinition,
    elapsed_ms,
    prompt_hash,
    timed,
    validate_agent_message,
    validate_structured_json,
    validate_tool_call,
)
from app.llm.openai_compatible_provider import (
    _json_safe_validation_errors,
    _provider_error_detail,
    _validation_error_detail,
)

T = TypeVar("T", bound=BaseModel)


class GeminiProvider(LlmProvider):
    provider_name = "gemini"

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        model: str | None = None,
        api_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._api_key = api_key if api_key is not None else self._settings.api_key_for_provider("gemini")
        self._client = client or genai.Client(api_key=self._api_key)
        self._model = model or self._settings.model_for_task(provider="gemini", task="composer")

    async def generate_structured(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, Any],
        response_model: type[T],
        prompt_id: str,
        prompt_version: str = "v1",
    ) -> LlmCallResult[T]:
        if self._settings.require_llm and not self._api_key:
            raise ProviderUnavailableError("Gemini API key is required")
        started_at = timed()
        try:
            response = await self._client.aio.models.generate_content(
                model=self._model,
                contents=json.dumps(user_payload, ensure_ascii=True),
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.2,
                    max_output_tokens=self._settings.max_output_tokens_for_provider(
                        self.provider_name
                    ),
                    response_mime_type="application/json",
                    response_json_schema=_gemini_response_schema(
                        response_model.model_json_schema()
                    ),
                    thinking_config=_gemini_thinking_config(
                        model=self._model,
                        settings=self._settings,
                    ),
                ),
            )
        except Exception as exc:
            _raise_gemini_provider_error(exc)
        try:
            parsed = validate_structured_json(response_model, response.text)
        except ValidationError as exc:
            raise LlmValidationError(
                f"Gemini response failed {response_model.__name__} validation: "
                f"{_validation_error_detail(exc)}",
                validation_errors=_json_safe_validation_errors(
                    exc.errors(include_input=False)
                ),
                rejected_output=response.text,
            ) from exc
        usage = {}
        if getattr(response, "usage_metadata", None):
            usage = _normalize_gemini_usage(response.usage_metadata.model_dump())
        response_id = getattr(response, "response_id", None) or getattr(response, "id", None)
        finish_reason = None
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            finish_reason_value = getattr(candidates[0], "finish_reason", None)
            finish_reason = str(finish_reason_value) if finish_reason_value is not None else None
        return LlmCallResult(
            parsed=parsed,
            provider=self.provider_name,
            model=self._model,
            prompt_id=prompt_id,
            prompt_version=prompt_version,
            prompt_hash=prompt_hash(system_prompt),
            schema_name=response_model.__name__,
            latency_ms=elapsed_ms(started_at),
            usage=usage,
            response_id=response_id,
            finish_reason=finish_reason,
            tool_calls=[],
        )

    async def generate_tool_call(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, Any],
        tools: list[LlmToolDefinition],
        prompt_id: str,
        prompt_version: str = "v1",
    ) -> LlmCallResult[LlmToolCall]:
        if self._settings.require_llm and not self._api_key:
            raise ProviderUnavailableError("Gemini API key is required")
        if not tools:
            raise ValueError("Native tool generation requires at least one tool")

        started_at = timed()
        try:
            response = await self._client.aio.models.generate_content(
                model=self._model,
                contents=json.dumps(user_payload, ensure_ascii=True),
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.2,
                    max_output_tokens=self._settings.max_output_tokens_for_provider(
                        self.provider_name
                    ),
                    tools=[
                        types.Tool(
                            function_declarations=[
                                types.FunctionDeclaration(
                                    name=tool.name,
                                    description=tool.description,
                                    parameters_json_schema=_gemini_response_schema(
                                        tool.input_model.model_json_schema()
                                    ),
                                )
                                for tool in tools
                            ]
                        )
                    ],
                    tool_config=types.ToolConfig(
                        function_calling_config=types.FunctionCallingConfig(
                            mode=types.FunctionCallingConfigMode.ANY,
                            allowed_function_names=[tool.name for tool in tools],
                        )
                    ),
                    thinking_config=_gemini_thinking_config(
                        model=self._model,
                        settings=self._settings,
                    ),
                ),
            )
        except Exception as exc:
            _raise_gemini_provider_error(exc)

        parsed, schema_name = _validated_gemini_tool_call(response, tools)

        usage = (
            _normalize_gemini_usage(response.usage_metadata.model_dump())
            if getattr(response, "usage_metadata", None)
            else {}
        )
        candidates = getattr(response, "candidates", None) or []
        finish_reason_value = (
            getattr(candidates[0], "finish_reason", None) if candidates else None
        )
        return LlmCallResult(
            parsed=parsed,
            provider=self.provider_name,
            model=self._model,
            prompt_id=prompt_id,
            prompt_version=prompt_version,
            prompt_hash=prompt_hash(system_prompt),
            schema_name=schema_name,
            latency_ms=elapsed_ms(started_at),
            usage=usage,
            response_id=getattr(response, "response_id", None)
            or getattr(response, "id", None),
            finish_reason=(
                str(finish_reason_value) if finish_reason_value is not None else None
            ),
            retry_count=0,
            tool_calls=[parsed.model_dump(mode="json")],
        )

    async def generate_agent_turn(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, Any],
        tools: list[LlmToolDefinition],
        prompt_id: str,
        prompt_version: str = "v1",
    ) -> LlmCallResult[LlmAgentTurn]:
        if self._settings.require_llm and not self._api_key:
            raise ProviderUnavailableError("Gemini API key is required")
        if not tools:
            raise ValueError("Native agent generation requires at least one tool")

        started_at = timed()
        try:
            response = await self._client.aio.models.generate_content(
                model=self._model,
                contents=json.dumps(user_payload, ensure_ascii=True),
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.2,
                    max_output_tokens=self._settings.max_output_tokens_for_provider(
                        self.provider_name
                    ),
                    tools=[
                        types.Tool(
                            function_declarations=[
                                types.FunctionDeclaration(
                                    name=tool.name,
                                    description=tool.description,
                                    parameters_json_schema=_gemini_response_schema(
                                        tool.input_model.model_json_schema()
                                    ),
                                )
                                for tool in tools
                            ]
                        )
                    ],
                    tool_config=types.ToolConfig(
                        function_calling_config=types.FunctionCallingConfig(
                            mode=types.FunctionCallingConfigMode.AUTO,
                        )
                    ),
                    thinking_config=_gemini_thinking_config(
                        model=self._model,
                        settings=self._settings,
                    ),
                ),
            )
        except Exception as exc:
            _raise_gemini_provider_error(exc)

        function_calls = _gemini_function_calls(response)
        if function_calls:
            if len(function_calls) != 1:
                raise _gemini_tool_call_count_error(len(function_calls))
            tool_call, schema_name = _validated_gemini_tool_call(response, tools)
            parsed = LlmAgentTurn(tool_call=tool_call)
            tool_calls = [tool_call.model_dump(mode="json")]
        else:
            parsed = validate_agent_message(getattr(response, "text", None))
            schema_name = "AssistantMessage"
            tool_calls = []

        usage = (
            _normalize_gemini_usage(response.usage_metadata.model_dump())
            if getattr(response, "usage_metadata", None)
            else {}
        )
        candidates = getattr(response, "candidates", None) or []
        finish_reason_value = (
            getattr(candidates[0], "finish_reason", None) if candidates else None
        )
        return LlmCallResult(
            parsed=parsed,
            provider=self.provider_name,
            model=self._model,
            prompt_id=prompt_id,
            prompt_version=prompt_version,
            prompt_hash=prompt_hash(system_prompt),
            schema_name=schema_name,
            latency_ms=elapsed_ms(started_at),
            usage=usage,
            response_id=getattr(response, "response_id", None)
            or getattr(response, "id", None),
            finish_reason=(
                str(finish_reason_value) if finish_reason_value is not None else None
            ),
            retry_count=0,
            tool_calls=tool_calls,
        )


def _gemini_function_call(response: Any) -> Any:
    calls = _gemini_function_calls(response)
    if len(calls) != 1:
        raise _gemini_tool_call_count_error(len(calls))
    return calls[0]


def _gemini_function_calls(response: Any) -> list[Any]:
    calls: list[Any] = []
    for candidate in getattr(response, "candidates", None) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            function_call = getattr(part, "function_call", None)
            if function_call is not None:
                calls.append(function_call)
    return calls


def _gemini_tool_call_count_error(count: int) -> LlmValidationError:
    return LlmValidationError(
        "Gemini must return exactly one native tool call",
        validation_errors=[
            {
                "type": "tool_call_count",
                "loc": ["candidates"],
                "msg": f"Expected one tool call, received {count}",
            }
        ],
    )


def _validated_gemini_tool_call(
    response: Any,
    tools: list[LlmToolDefinition],
) -> tuple[LlmToolCall, str]:
    function_call = _gemini_function_call(response)
    name = str(getattr(function_call, "name", None) or "")
    try:
        return validate_tool_call(
            tools=tools,
            name=name,
            arguments=getattr(function_call, "args", None),
            call_id=getattr(function_call, "id", None),
        )
    except (ValidationError, ValueError, TypeError) as exc:
        validation_errors = (
            _json_safe_validation_errors(exc.errors(include_input=False))
            if isinstance(exc, ValidationError)
            else [
                {
                    "type": "invalid_tool_call",
                    "loc": ["tool_call", name or "unknown"],
                    "msg": str(exc)[:500],
                }
            ]
        )
        raise LlmValidationError(
            f"Gemini returned invalid arguments for tool {name or '<missing>'}",
            validation_errors=validation_errors,
            rejected_output=json.dumps(
                {
                    "name": name,
                    "arguments": getattr(function_call, "args", None),
                },
                ensure_ascii=True,
                default=str,
            ),
            selected_tool_name=name or None,
        ) from exc


def _raise_gemini_provider_error(exc: Exception) -> None:
    status_code = _gemini_status_code(exc)
    response = getattr(exc, "response", None)
    if status_code is None and response is not None:
        status_code = _coerce_status_code(getattr(response, "status_code", None))
    detail = _provider_error_detail(exc)
    status_part = f" with status {status_code}" if status_code else ""
    if status_code == 429:
        raise ProviderRateLimitError(
            f"Gemini request was rate limited{status_part}: {detail}"
        ) from exc
    if status_code in {400, 401, 403, 404, 413}:
        raise ProviderRequestError(
            f"Gemini request failed{status_part}: {detail}"
        ) from exc
    raise ProviderUnavailableError(
        f"Gemini request failed{status_part}: {detail}"
    ) from exc


def _coerce_status_code(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        status_code = int(value)
    except (TypeError, ValueError):
        return None
    return status_code if 100 <= status_code <= 599 else None


def _gemini_status_code(exc: Exception) -> int | None:
    for attribute in ("status_code", "code"):
        status_code = _coerce_status_code(getattr(exc, attribute, None))
        if status_code is not None:
            return status_code
    return None


def _gemini_thinking_config(
    *, model: str, settings: Settings
) -> types.ThinkingConfig | None:
    model_name = model.removeprefix("models/")
    if model_name.startswith("gemini-2.5-"):
        return types.ThinkingConfig(thinking_budget=settings.gemini_thinking_budget)
    if model_name.startswith("gemini-3"):
        return types.ThinkingConfig(thinking_level=settings.gemini_thinking_level)
    return None


def _normalize_gemini_usage(usage: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(usage)
    prompt_tokens = usage.get("prompt_token_count")
    tool_tokens = usage.get("tool_use_prompt_token_count")
    candidate_tokens = usage.get("candidates_token_count")
    thought_tokens = usage.get("thoughts_token_count")
    total_tokens = usage.get("total_token_count")
    if isinstance(prompt_tokens, int):
        normalized["prompt_tokens"] = prompt_tokens + (
            tool_tokens if isinstance(tool_tokens, int) else 0
        )
    if isinstance(candidate_tokens, int) or isinstance(thought_tokens, int):
        normalized["completion_tokens"] = (
            candidate_tokens if isinstance(candidate_tokens, int) else 0
        ) + (thought_tokens if isinstance(thought_tokens, int) else 0)
    if isinstance(total_tokens, int):
        normalized["total_tokens"] = total_tokens
    cached_tokens = usage.get("cached_content_token_count")
    if isinstance(cached_tokens, int):
        normalized["cached_tokens"] = cached_tokens
    return normalized


_HIGH_STATE_SCHEMA_KEYS = {
    "exclusiveMaximum",
    "exclusiveMinimum",
    "format",
    "maxLength",
    "maximum",
    "minLength",
    "minimum",
    "multipleOf",
    "pattern",
}


def _gemini_response_schema(value: Any) -> Any:
    """Keep structural constraints in Gemini and enforce value bounds with Pydantic."""
    if isinstance(value, list):
        return [_gemini_response_schema(item) for item in value]
    if not isinstance(value, dict):
        return value
    return {
        str(key): _gemini_response_schema(item)
        for key, item in value.items()
        if key not in _HIGH_STATE_SCHEMA_KEYS
    }
