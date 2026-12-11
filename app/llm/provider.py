from abc import ABC, abstractmethod
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter
from typing import Any, Generic, TypeVar
from unicodedata import category

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from app.core.errors import LlmValidationError
from app.core.logging import get_logger

T = TypeVar("T", bound=BaseModel)

logger = get_logger(__name__)


@dataclass
class LlmCallResult(Generic[T]):
    parsed: T
    provider: str
    model: str
    prompt_id: str
    prompt_version: str
    prompt_hash: str
    schema_name: str
    latency_ms: int
    usage: dict[str, Any]
    response_id: str | None = None
    finish_reason: str | None = None
    retry_count: int = 0
    tool_calls: list[dict[str, Any]] | None = None
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class LlmToolDefinition:
    name: str
    description: str
    input_model: type[BaseModel]


class LlmToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str | None = None
    name: str
    arguments: dict[str, Any]


class LlmAgentTurn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    message: str | None = Field(default=None, min_length=1, max_length=1_200)
    tool_call: LlmToolCall | None = None

    @field_validator("message")
    @classmethod
    def clean_message(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return str(_strip_unsafe_control_characters(value)).strip()

    @model_validator(mode="after")
    def exactly_one_output(self) -> "LlmAgentTurn":
        if (self.message is None) == (self.tool_call is None):
            raise ValueError("agent turn requires exactly one message or tool call")
        return self


class LlmProvider(ABC):
    provider_name: str

    @abstractmethod
    async def generate_structured(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, Any],
        response_model: type[T],
        prompt_id: str,
        prompt_version: str = "v1",
    ) -> LlmCallResult[T]:
        raise NotImplementedError

    async def generate_tool_call(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, Any],
        tools: list[LlmToolDefinition],
        prompt_id: str,
        prompt_version: str = "v1",
    ) -> LlmCallResult[LlmToolCall]:
        raise NotImplementedError(
            f"{type(self).__name__} does not implement native tool calling"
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
        raise NotImplementedError(
            f"{type(self).__name__} does not implement native agent turns"
        )


def validate_tool_call(
    *,
    tools: list[LlmToolDefinition],
    name: str,
    arguments: Any,
    call_id: str | None = None,
) -> tuple[LlmToolCall, str]:
    tool = next((item for item in tools if item.name == name), None)
    if tool is None:
        raise ValueError(f"Unknown tool call: {name}")
    validated = tool.input_model.model_validate(arguments)
    normalized = _strip_unsafe_control_characters(
        validated.model_dump(mode="python")
    )
    return (
        LlmToolCall(call_id=call_id, name=name, arguments=normalized),
        tool.input_model.__name__,
    )


def validate_agent_message(message: Any) -> LlmAgentTurn:
    try:
        return LlmAgentTurn(message=message)
    except ValidationError as exc:
        raise LlmValidationError(
            "provider returned an invalid assistant message",
            validation_errors=[
                {
                    "type": str(item.get("type") or "invalid_message"),
                    "loc": [str(part) for part in item.get("loc", ())],
                    "msg": str(item.get("msg") or "Invalid assistant message")[:500],
                }
                for item in exc.errors(include_input=False)
            ],
            rejected_output=message if isinstance(message, str) else None,
        ) from exc


def validate_structured_json(response_model: type[T], raw_json: str) -> T:
    parsed = response_model.model_validate_json(raw_json)
    return response_model.model_validate(
        _strip_unsafe_control_characters(parsed.model_dump(mode="python"))
    )


def _strip_unsafe_control_characters(value: Any) -> Any:
    if isinstance(value, str):
        return "".join(
            character
            for character in value
            if character in "\t\n\r" or category(character) != "Cc"
        )
    if isinstance(value, list):
        return [_strip_unsafe_control_characters(item) for item in value]
    if isinstance(value, dict):
        return {
            key: _strip_unsafe_control_characters(item)
            for key, item in value.items()
        }
    return value


def timed() -> float:
    return perf_counter()


def elapsed_ms(started_at: float) -> int:
    return int((perf_counter() - started_at) * 1000)


def prompt_hash(system_prompt: str) -> str:
    return sha256(system_prompt.encode("utf-8")).hexdigest()
