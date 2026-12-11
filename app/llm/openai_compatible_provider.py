from __future__ import annotations

import json
import re
from copy import deepcopy
from collections.abc import Mapping
from typing import Any, TypeVar

from openai import AsyncOpenAI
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

T = TypeVar("T", bound=BaseModel)


class OpenAICompatibleStructuredProvider(LlmProvider):
    provider_name = "openai-compatible"
    base_url = ""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        model: str,
        api_key: str,
        client: Any | None = None,
        default_headers: dict[str, str] | None = None,
        default_query: dict[str, str] | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._model = model
        self._api_key = api_key
        self._client = client or AsyncOpenAI(
            api_key=api_key,
            base_url=self.base_url,
            timeout=self._settings.llm_request_timeout_seconds,
            max_retries=0,
            default_headers=default_headers,
            default_query=default_query,
        )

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
            raise ProviderUnavailableError(f"{self.provider_name} API key is required")
        self._ensure_model_supports_structured_output()

        started_at = timed()
        try:
            completion = await self._client.chat.completions.create(
                **self._completion_payload(
                    system_prompt=system_prompt,
                    user_payload=user_payload,
                    response_model=response_model,
                )
            )
        except Exception as exc:
            self._raise_provider_error(exc)

        content = _completion_content(completion)
        try:
            parsed = validate_structured_json(response_model, content)
        except ValidationError as exc:
            validation_errors = _json_safe_validation_errors(
                exc.errors(include_input=False)
            )
            raise LlmValidationError(
                f"{self.provider_name} response failed {response_model.__name__} validation: "
                f"{_validation_error_detail(exc)}",
                validation_errors=validation_errors,
                rejected_output=content,
            ) from exc

        usage = self._normalized_usage(completion)
        actual_model = _get_value(completion, "model") or self._model
        metadata = self._metadata_from_completion(completion)
        return LlmCallResult(
            parsed=parsed,
            provider=self.provider_name,
            model=str(actual_model),
            prompt_id=prompt_id,
            prompt_version=prompt_version,
            prompt_hash=prompt_hash(system_prompt),
            schema_name=response_model.__name__,
            latency_ms=elapsed_ms(started_at),
            usage=usage,
            response_id=_get_value(completion, "id"),
            finish_reason=_finish_reason(completion),
            retry_count=0,
            tool_calls=[],
            metadata=metadata,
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
            raise ProviderUnavailableError(f"{self.provider_name} API key is required")
        if not tools:
            raise ValueError("Native tool generation requires at least one tool")

        started_at = timed()
        try:
            completion = await self._client.chat.completions.create(
                **self._tool_completion_payload(
                    system_prompt=system_prompt,
                    user_payload=user_payload,
                    tools=tools,
                )
            )
        except Exception as exc:
            self._raise_provider_error(exc)

        parsed, schema_name = _validated_completion_tool_call(
            completion=completion,
            tools=tools,
            provider_name=self.provider_name,
        )

        usage = self._normalized_usage(completion)
        actual_model = _get_value(completion, "model") or self._model
        return LlmCallResult(
            parsed=parsed,
            provider=self.provider_name,
            model=str(actual_model),
            prompt_id=prompt_id,
            prompt_version=prompt_version,
            prompt_hash=prompt_hash(system_prompt),
            schema_name=schema_name,
            latency_ms=elapsed_ms(started_at),
            usage=usage,
            response_id=_get_value(completion, "id"),
            finish_reason=_finish_reason(completion),
            retry_count=0,
            tool_calls=[parsed.model_dump(mode="json")],
            metadata=self._metadata_from_completion(completion),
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
            raise ProviderUnavailableError(f"{self.provider_name} API key is required")
        if not tools:
            raise ValueError("Native agent generation requires at least one tool")

        started_at = timed()
        try:
            completion = await self._client.chat.completions.create(
                **self._tool_completion_payload(
                    system_prompt=system_prompt,
                    user_payload=user_payload,
                    tools=tools,
                    tool_choice="auto",
                )
            )
        except Exception as exc:
            self._raise_provider_error(exc)

        raw_calls = _completion_tool_calls(completion)
        if raw_calls:
            if len(raw_calls) != 1:
                raise _tool_call_count_error(len(raw_calls))
            tool_call, schema_name = _validated_completion_tool_call(
                completion=completion,
                tools=tools,
                provider_name=self.provider_name,
            )
            parsed = LlmAgentTurn(tool_call=tool_call)
            tool_calls = [tool_call.model_dump(mode="json")]
        else:
            parsed = validate_agent_message(_completion_content(completion))
            schema_name = "AssistantMessage"
            tool_calls = []

        actual_model = _get_value(completion, "model") or self._model
        return LlmCallResult(
            parsed=parsed,
            provider=self.provider_name,
            model=str(actual_model),
            prompt_id=prompt_id,
            prompt_version=prompt_version,
            prompt_hash=prompt_hash(system_prompt),
            schema_name=schema_name,
            latency_ms=elapsed_ms(started_at),
            usage=self._normalized_usage(completion),
            response_id=_get_value(completion, "id"),
            finish_reason=_finish_reason(completion),
            retry_count=0,
            tool_calls=tool_calls,
            metadata=self._metadata_from_completion(completion),
        )

    def _completion_payload(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, Any],
        response_model: type[BaseModel],
    ) -> dict[str, Any]:
        return {
            "model": self._model,
            "temperature": 0.2,
            "max_completion_tokens": self._settings.max_output_tokens_for_provider(
                self.provider_name
            ),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=True)},
            ],
            "response_format": _json_schema_response_format(
                response_model,
                strict=self._settings.llm_strict_structured_output,
            ),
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
            "model": self._model,
            "temperature": 0.2,
            "max_completion_tokens": self._settings.max_output_tokens_for_provider(
                self.provider_name
            ),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=True)},
            ],
            "tools": [_openai_tool_definition(tool) for tool in tools],
            "tool_choice": tool_choice,
            "parallel_tool_calls": False,
        }

    def _ensure_model_supports_structured_output(self) -> None:
        return None

    def _metadata_from_completion(self, completion: Any) -> dict[str, Any]:
        return {
            "actualModel": _get_value(completion, "model") or self._model,
            "actualProvider": self.provider_name,
        }

    def _normalized_usage(self, completion: Any) -> dict[str, Any]:
        usage = _get_value(completion, "usage") or {}
        if hasattr(usage, "model_dump"):
            usage = usage.model_dump()
        if not isinstance(usage, dict):
            return {}
        normalized = dict(usage)
        if "total_tokens" not in normalized:
            prompt_tokens = normalized.get("prompt_tokens") or normalized.get("input_tokens")
            completion_tokens = (
                normalized.get("completion_tokens") or normalized.get("output_tokens")
            )
            if isinstance(prompt_tokens, int) and isinstance(completion_tokens, int):
                normalized["total_tokens"] = prompt_tokens + completion_tokens
        return normalized

    def _raise_provider_error(self, exc: Exception) -> None:
        status_code = getattr(exc, "status_code", None)
        if status_code == 429:
            raise ProviderRateLimitError(f"{self.provider_name} request was rate limited") from exc
        detail = _provider_error_detail(exc)
        status_part = f" with status {status_code}" if status_code else ""
        if status_code in {400, 401, 403, 404, 413}:
            raise ProviderRequestError(
                f"{self.provider_name} request failed{status_part}: {detail}"
            ) from exc
        raise ProviderUnavailableError(
            f"{self.provider_name} request failed{status_part}: {detail}"
        ) from exc


def _json_schema_response_format(
    response_model: type[BaseModel],
    *,
    strict: bool,
) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": _schema_name(response_model.__name__),
            "strict": strict,
            "schema": _strict_json_schema(response_model.model_json_schema()),
        },
    }


def _openai_tool_definition(tool: LlmToolDefinition) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "strict": True,
            "parameters": _strict_json_schema(tool.input_model.model_json_schema()),
        },
    }


def _schema_name(value: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9_]+", "_", value).strip("_").lower()
    return normalized or "structured_response"


def _validation_error_detail(exc: ValidationError) -> str:
    return json.dumps(
        _json_safe_validation_errors(exc.errors(include_input=False)),
        ensure_ascii=True,
    )[:2000]


def _json_safe_validation_errors(value: Any) -> Any:
    if isinstance(value, list):
        return [_json_safe_validation_errors(item) for item in value]
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe_validation_errors(item)
            for key, item in value.items()
        }
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _strict_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    return _normalize_schema(_prune_optional_open_objects(deepcopy(schema)))


def _prune_optional_open_objects(value: Any) -> Any:
    if isinstance(value, list):
        for item in value:
            _prune_optional_open_objects(item)
        return value
    if not isinstance(value, dict):
        return value

    properties = value.get("properties")
    if isinstance(properties, dict):
        original_required = set(value.get("required") or [])
        for key, item in list(properties.items()):
            if key not in original_required and _is_open_object_schema(item):
                del properties[key]
                continue
            _prune_optional_open_objects(item)
        if isinstance(value.get("required"), list):
            value["required"] = [key for key in value["required"] if key in properties]

    for key, item in list(value.items()):
        if key == "properties":
            continue
        _prune_optional_open_objects(item)
    return value


def _is_open_object_schema(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    return (
        value.get("type") == "object"
        and not isinstance(value.get("properties"), dict)
        and bool(value.get("additionalProperties", False))
    )


def _normalize_schema(value: Any) -> Any:
    if isinstance(value, list):
        return [_normalize_schema(item) for item in value]
    if not isinstance(value, Mapping):
        return value

    normalized: dict[str, Any] = {}
    for key, item in value.items():
        if key == "default":
            continue
        normalized[str(key)] = _normalize_schema(item)

    properties = normalized.get("properties")
    if (
        normalized.get("type") == "object"
        or isinstance(properties, dict)
        or "additionalProperties" in normalized
    ):
        normalized["additionalProperties"] = False
    if isinstance(properties, dict):
        normalized["required"] = list(properties.keys())

    return normalized


def _completion_content(completion: Any) -> str:
    choices = _get_value(completion, "choices") or []
    if not choices:
        raise LlmValidationError(
            "Structured provider returned no choices",
            validation_errors=[
                {
                    "type": "missing_choices",
                    "loc": ["choices"],
                    "msg": "Structured provider returned no choices",
                }
            ],
        )
    message = _get_value(choices[0], "message") or {}
    content = _get_value(message, "content")
    if not isinstance(content, str) or not content.strip():
        raise LlmValidationError(
            "Structured provider returned empty content",
            validation_errors=[
                {
                    "type": "empty_content",
                    "loc": ["choices", 0, "message", "content"],
                    "msg": "Structured provider returned empty content",
                }
            ],
            rejected_output=content if isinstance(content, str) else None,
        )
    return content


def _completion_tool_call(completion: Any) -> Any:
    tool_calls = _completion_tool_calls(completion)
    if len(tool_calls) != 1:
        raise _tool_call_count_error(len(tool_calls))
    return tool_calls[0]


def _completion_tool_calls(completion: Any) -> list[Any]:
    choices = _get_value(completion, "choices") or []
    if not choices:
        raise LlmValidationError(
            "Native tool provider returned no choices",
            validation_errors=[
                {
                    "type": "missing_choices",
                    "loc": ["choices"],
                    "msg": "Native tool provider returned no choices",
                }
            ],
        )
    message = _get_value(choices[0], "message") or {}
    return list(_get_value(message, "tool_calls") or [])


def _tool_call_count_error(count: int) -> LlmValidationError:
    return LlmValidationError(
        "Native tool provider must return exactly one tool call",
        validation_errors=[
            {
                "type": "tool_call_count",
                "loc": ["choices", 0, "message", "tool_calls"],
                "msg": f"Expected one tool call, received {count}",
            }
        ],
    )


def _validated_completion_tool_call(
    *,
    completion: Any,
    tools: list[LlmToolDefinition],
    provider_name: str,
) -> tuple[LlmToolCall, str]:
    raw_call = _completion_tool_call(completion)
    name = str(_get_value(_get_value(raw_call, "function") or {}, "name") or "")
    raw_arguments = _get_value(_get_value(raw_call, "function") or {}, "arguments")
    try:
        arguments = (
            json.loads(raw_arguments)
            if isinstance(raw_arguments, str)
            else raw_arguments
        )
        return validate_tool_call(
            tools=tools,
            name=name,
            arguments=arguments,
            call_id=_get_value(raw_call, "id"),
        )
    except (ValidationError, ValueError, TypeError, json.JSONDecodeError) as exc:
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
            f"{provider_name} returned invalid arguments for tool {name or '<missing>'}",
            validation_errors=validation_errors,
            rejected_output=json.dumps(
                {"name": name, "arguments": raw_arguments},
                ensure_ascii=True,
                default=str,
            ),
            selected_tool_name=name or None,
        ) from exc


def _finish_reason(completion: Any) -> str | None:
    choices = _get_value(completion, "choices") or []
    if not choices:
        return None
    value = _get_value(choices[0], "finish_reason")
    return str(value) if value is not None else None


def _get_value(value: Any, key: str) -> Any:
    if isinstance(value, dict):
        return value.get(key)
    return getattr(value, key, None)


def _provider_error_detail(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    if body:
        return _safe_error_text(body)
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            return _safe_error_text(response.json())
        except Exception:
            text = getattr(response, "text", "")
            if text:
                return _safe_error_text(text)
    message = getattr(exc, "message", None) or str(exc)
    return _safe_error_text(message or type(exc).__name__)


def _safe_error_text(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=True)
    text = re.sub(
        r"(?i)(api[_-]?key|authorization|bearer)\s*[:=]\s*['\"]?[^,'\"}\s]+",
        r"\1=<redacted>",
        text,
    )
    return text[:1000]
