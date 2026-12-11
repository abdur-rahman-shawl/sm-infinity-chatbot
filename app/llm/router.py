from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from time import monotonic
from typing import Any, Awaitable, Callable, TypeVar

from pydantic import BaseModel

from app.core.config import LlmTaskName, Settings, get_settings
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
    timed,
)

T = TypeVar("T", bound=BaseModel)

ProviderFactory = Callable[["ProviderBuildConfig"], LlmProvider]
SleepFn = Callable[[float], Awaitable[None]]


@dataclass(frozen=True)
class ProviderBuildConfig:
    provider_name: str
    task: LlmTaskName
    model: str
    api_key: str
    settings: Settings


@dataclass(frozen=True)
class ProviderRegistration:
    name: str
    factory: ProviderFactory
    supports_structured_output: bool = True
    supports_strict_structured_output: bool = True
    supports_native_tools: bool = True


@dataclass
class CircuitState:
    failure_count: int = 0
    opened_until: float = 0.0
    last_error: str | None = None


@dataclass
class LlmCircuitBreaker:
    failure_threshold: int
    cooldown_seconds: float
    now: Callable[[], float] = monotonic
    states: dict[str, CircuitState] = field(default_factory=dict)

    def is_open(self, provider_name: str) -> bool:
        state = self.states.get(provider_name)
        if not state:
            return False
        if state.opened_until <= self.now():
            return False
        return True

    def record_success(self, provider_name: str) -> None:
        self.states[provider_name] = CircuitState()

    def record_failure(self, provider_name: str, error: Exception) -> None:
        state = self.states.setdefault(provider_name, CircuitState())
        state.failure_count += 1
        state.last_error = f"{type(error).__name__}: {str(error)[:300]}"
        if state.failure_count >= self.failure_threshold:
            state.opened_until = self.now() + self.cooldown_seconds


class InfinityLlmRouter(LlmProvider):
    provider_name = "router"

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        registry: dict[str, ProviderRegistration] | None = None,
        circuit_breaker: LlmCircuitBreaker | None = None,
        sleep: SleepFn = asyncio.sleep,
    ) -> None:
        self._settings = settings or get_settings()
        self._registry = registry or default_provider_registry(self._settings)
        self._circuit_breaker = circuit_breaker or LlmCircuitBreaker(
            failure_threshold=self._settings.llm_circuit_breaker_failure_threshold,
            cooldown_seconds=self._settings.llm_circuit_breaker_cooldown_seconds,
        )
        self._sleep = sleep

    async def generate_structured(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, Any],
        response_model: type[T],
        prompt_id: str,
        prompt_version: str = "v1",
    ) -> LlmCallResult[T]:
        async def invoke(
            provider: LlmProvider,
            request_system_prompt: str,
            request_user_payload: dict[str, Any],
            _: list[LlmToolDefinition],
        ) -> LlmCallResult[T]:
            return await provider.generate_structured(
                system_prompt=request_system_prompt,
                user_payload=request_user_payload,
                response_model=response_model,
                prompt_id=prompt_id,
                prompt_version=prompt_version,
            )

        return await self._generate_routed(
            system_prompt=system_prompt,
            user_payload=user_payload,
            prompt_id=prompt_id,
            prompt_version=prompt_version,
            result_name=response_model.__name__,
            tools=[],
            invoke=invoke,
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
        if not tools:
            raise ValueError("Native tool generation requires at least one tool")

        async def invoke(
            provider: LlmProvider,
            request_system_prompt: str,
            request_user_payload: dict[str, Any],
            request_tools: list[LlmToolDefinition],
        ) -> LlmCallResult[LlmToolCall]:
            return await provider.generate_tool_call(
                system_prompt=request_system_prompt,
                user_payload=request_user_payload,
                tools=request_tools,
                prompt_id=prompt_id,
                prompt_version=prompt_version,
            )

        return await self._generate_routed(
            system_prompt=system_prompt,
            user_payload=user_payload,
            prompt_id=prompt_id,
            prompt_version=prompt_version,
            result_name="native command",
            tools=tools,
            invoke=invoke,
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
        if not tools:
            raise ValueError("Native agent generation requires at least one tool")

        async def invoke(
            provider: LlmProvider,
            request_system_prompt: str,
            request_user_payload: dict[str, Any],
            request_tools: list[LlmToolDefinition],
        ) -> LlmCallResult[LlmAgentTurn]:
            return await provider.generate_agent_turn(
                system_prompt=request_system_prompt,
                user_payload=request_user_payload,
                tools=request_tools,
                prompt_id=prompt_id,
                prompt_version=prompt_version,
            )

        return await self._generate_routed(
            system_prompt=system_prompt,
            user_payload=user_payload,
            prompt_id=prompt_id,
            prompt_version=prompt_version,
            result_name="agent turn",
            tools=tools,
            invoke=invoke,
            allow_plain_text=True,
        )

    async def _generate_routed(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, Any],
        prompt_id: str,
        prompt_version: str,
        result_name: str,
        tools: list[LlmToolDefinition],
        invoke: Callable[
            [LlmProvider, str, dict[str, Any], list[LlmToolDefinition]],
            Awaitable[LlmCallResult[Any]],
        ],
        allow_plain_text: bool = False,
    ) -> LlmCallResult[Any]:
        started_at = timed()
        task = task_for_prompt(prompt_id)
        candidates = self._configured_candidates(task, require_native_tools=bool(tools))
        if not candidates:
            raise ProviderUnavailableError(
                f"No configured LLM provider satisfies task={task} prompt={prompt_id}"
            )

        errors: list[dict[str, str]] = []
        validation_error_seen = False
        attempt_traces: list[dict[str, Any]] = []
        for config, registration in candidates:
            if self._circuit_breaker.is_open(config.provider_name):
                errors.append(
                    {
                        "provider": config.provider_name,
                        "model": config.model,
                        "error": "circuit_open",
                    }
                )
                continue

            provider = registration.factory(config)
            max_transport_retries = max(0, self._settings.llm_max_retries)
            transport_retries = 0
            validation_replan_used = False
            attempt = 0
            attempt_kind = "initial"
            request_system_prompt = system_prompt
            request_user_payload = user_payload
            request_tools = tools
            while True:
                attempt_trace = {
                    "provider": config.provider_name,
                    "model": config.model,
                    "attempt": attempt,
                    "status": "started",
                }
                if attempt_kind != "initial":
                    attempt_trace["attemptKind"] = attempt_kind
                attempt_traces.append(attempt_trace)
                try:
                    result = await invoke(
                        provider,
                        request_system_prompt,
                        request_user_payload,
                        request_tools,
                    )
                    if _is_incomplete_finish_reason(result.finish_reason):
                        raise LlmValidationError(
                            f"{config.provider_name} ended structured generation before completion",
                            validation_errors=[
                                {
                                    "type": "incomplete_generation",
                                    "loc": ["finish_reason"],
                                    "msg": f"finish_reason={result.finish_reason}",
                                }
                            ],
                        )
                    self._circuit_breaker.record_success(config.provider_name)
                    attempt_trace["status"] = "completed"
                    return _with_router_metadata(
                        result,
                        router_latency_ms=elapsed_ms(started_at),
                        task=task,
                        provider_order=self._settings.provider_order,
                        selected_provider=config.provider_name,
                        selected_model=config.model,
                        attempt=attempt,
                        errors=errors,
                        attempts=attempt_traces,
                    )
                except LlmValidationError as exc:
                    validation_error_seen = True
                    attempt_trace.update(
                        {
                            "status": "failed",
                            "errorType": type(exc).__name__,
                            "error": str(exc)[:300],
                        }
                    )
                    errors.append(_error_record(config, exc, attempt))
                    incomplete_generation = any(
                        item.get("type") == "incomplete_generation"
                        for item in (exc.validation_errors or [])
                    )
                    if not validation_replan_used and not incomplete_generation:
                        validation_replan_used = True
                        request_system_prompt = (
                            _agent_turn_validation_replan_prompt(system_prompt)
                            if allow_plain_text
                            else _tool_validation_replan_prompt(system_prompt)
                            if tools
                            else _validation_replan_prompt(system_prompt)
                        )
                        request_user_payload = _validation_replan_payload(
                            user_payload,
                            exc,
                        )
                        selected_tool_name = exc.selected_tool_name
                        if selected_tool_name and tools:
                            matching_tools = [
                                tool
                                for tool in tools
                                if tool.name == selected_tool_name
                            ]
                            if matching_tools:
                                request_tools = matching_tools
                        attempt += 1
                        attempt_kind = "validation_replan"
                        continue
                    self._circuit_breaker.record_failure(config.provider_name, exc)
                    break
                except ProviderRequestError as exc:
                    attempt_trace.update(
                        {
                            "status": "failed",
                            "errorType": type(exc).__name__,
                            "error": str(exc)[:300],
                        }
                    )
                    errors.append(_error_record(config, exc, attempt))
                    self._circuit_breaker.record_failure(config.provider_name, exc)
                    break
                except ProviderRateLimitError as exc:
                    attempt_trace.update(
                        {
                            "status": "failed",
                            "errorType": type(exc).__name__,
                            "error": str(exc)[:300],
                        }
                    )
                    errors.append(_error_record(config, exc, attempt))
                    self._circuit_breaker.record_failure(config.provider_name, exc)
                    break
                except ProviderUnavailableError as exc:
                    attempt_trace.update(
                        {
                            "status": "failed",
                            "errorType": type(exc).__name__,
                            "error": str(exc)[:300],
                        }
                    )
                    errors.append(_error_record(config, exc, attempt))
                    if transport_retries < max_transport_retries:
                        await self._sleep(self._backoff_seconds(transport_retries))
                        transport_retries += 1
                        attempt += 1
                        attempt_kind = (
                            "validation_replan_retry"
                            if validation_replan_used
                            else "transport_retry"
                        )
                        continue
                    self._circuit_breaker.record_failure(config.provider_name, exc)
                    break

        if validation_error_seen:
            raise LlmValidationError(
                f"No configured LLM provider returned valid {result_name} "
                f"for task={task} prompt={prompt_id}: {errors}",
                attempts=attempt_traces,
            )
        raise ProviderUnavailableError(
            f"No configured LLM provider completed task={task} prompt={prompt_id}: {errors}"
        )

    def _configured_candidates(
        self,
        task: LlmTaskName,
        *,
        require_native_tools: bool = False,
    ) -> list[tuple[ProviderBuildConfig, ProviderRegistration]]:
        candidates: list[tuple[ProviderBuildConfig, ProviderRegistration]] = []
        for provider_name in self._settings.provider_order:
            if provider_name in self._settings.disallowed_providers:
                continue
            registration = self._registry.get(provider_name)
            if not registration:
                continue
            if not registration.supports_structured_output:
                continue
            if require_native_tools and not registration.supports_native_tools:
                continue
            if (
                self._settings.llm_strict_structured_output
                and not registration.supports_strict_structured_output
            ):
                continue
            api_key = self._settings.api_key_for_provider(provider_name)
            if self._settings.require_llm and not api_key:
                continue
            for model in self._settings.models_for_task(provider=provider_name, task=task):
                if not model or model.lower() in self._settings.disallowed_models:
                    continue
                candidates.append(
                    (
                        ProviderBuildConfig(
                            provider_name=provider_name,
                            task=task,
                            model=model,
                            api_key=api_key,
                            settings=self._settings,
                        ),
                        registration,
                    )
                )
        return candidates

    def _backoff_seconds(self, attempt: int) -> float:
        base = max(0.0, self._settings.llm_rate_limit_backoff_seconds)
        return base * (2**attempt)


def default_provider_registry(settings: Settings | None = None) -> dict[str, ProviderRegistration]:
    resolved_settings = settings or get_settings()

    def gemini_factory(config: ProviderBuildConfig) -> LlmProvider:
        from app.llm.gemini_provider import GeminiProvider

        return GeminiProvider(
            settings=resolved_settings,
            model=config.model,
            api_key=config.api_key,
        )

    def groq_factory(config: ProviderBuildConfig) -> LlmProvider:
        from app.llm.groq_provider import GroqProvider

        return GroqProvider(
            settings=resolved_settings,
            model=config.model,
            api_key=config.api_key,
        )

    def openrouter_factory(config: ProviderBuildConfig) -> LlmProvider:
        from app.llm.openrouter_provider import OpenRouterProvider

        return OpenRouterProvider(
            settings=resolved_settings,
            model=config.model,
            api_key=config.api_key,
        )

    def openai_factory(config: ProviderBuildConfig) -> LlmProvider:
        from app.llm.openai_provider import OpenAIProvider

        return OpenAIProvider(
            settings=resolved_settings,
            model=config.model,
            api_key=config.api_key,
        )

    def azure_factory(config: ProviderBuildConfig) -> LlmProvider:
        from app.llm.azure_provider import AzureFoundryProvider

        return AzureFoundryProvider(
            settings=resolved_settings,
            model=config.model,
            api_key=config.api_key,
        )

    def freellm_factory(config: ProviderBuildConfig) -> LlmProvider:
        from app.llm.freellm_provider import FreeLlmProvider

        return FreeLlmProvider(
            settings=resolved_settings,
            model=config.model,
            api_key=config.api_key,
        )

    def codex_lb_factory(config: ProviderBuildConfig) -> LlmProvider:
        from app.llm.codex_lb_provider import CodexLbProvider

        return CodexLbProvider(
            settings=resolved_settings,
            model=config.model,
            api_key=config.api_key,
        )

    return {
        "gemini": ProviderRegistration(name="gemini", factory=gemini_factory),
        "groq": ProviderRegistration(name="groq", factory=groq_factory),
        "openrouter": ProviderRegistration(name="openrouter", factory=openrouter_factory),
        "openai": ProviderRegistration(name="openai", factory=openai_factory),
        "azure": ProviderRegistration(name="azure", factory=azure_factory),
        "codex_lb": ProviderRegistration(name="codex_lb", factory=codex_lb_factory),
        "freellm": ProviderRegistration(name="freellm", factory=freellm_factory),
    }


def task_for_prompt(prompt_id: str) -> LlmTaskName:
    prompt = prompt_id.lower()
    if prompt in {
        "agent_command",
        "agent_frame_gate",
        "agent_move_gate",
        "support_search_plan",
        "session_query_plan",
    }:
        return "planner"
    if prompt in {
        "simple_goal_memory",
        "conversation_trajectory_evaluation",
        "conversation_request_fulfillment_evaluation",
    }:
        return "summarizer"
    return "composer"


def _with_router_metadata(
    result: LlmCallResult[T],
    *,
    router_latency_ms: int,
    task: LlmTaskName,
    provider_order: list[str],
    selected_provider: str,
    selected_model: str,
    attempt: int,
    errors: list[dict[str, str]],
    attempts: list[dict[str, Any]],
) -> LlmCallResult[T]:
    usage = dict(result.usage or {})
    usage["_infinity_ai_router"] = {
        "task": task,
        "providerOrder": provider_order,
        "selectedProvider": selected_provider,
        "selectedModel": selected_model,
        "providerAttempt": attempt,
        "routerLatencyMs": router_latency_ms,
        "costUsd": None,
        "priorErrors": errors,
        "attemptedProviderModels": attempts,
    }
    metadata = dict(result.metadata or {})
    metadata["router"] = usage["_infinity_ai_router"]
    return replace(
        result,
        retry_count=max(result.retry_count, attempt),
        usage=usage,
        metadata=metadata,
    )


def _validation_replan_prompt(system_prompt: str) -> str:
    return (
        f"{system_prompt}\n\n"
        "Validation re-plan:\n"
        "- The immediately preceding structured candidate for this same request was rejected.\n"
        "- Read validation_replan in the user payload, then return one complete replacement "
        "for the original request.\n"
        "- Correct the reported schema or contract violations without changing grounded user "
        "facts, inventing intent, or exposing validation details in user-visible text.\n"
        "- Do not patch or explain the rejected candidate; produce the full requested schema."
    )


def _tool_validation_replan_prompt(system_prompt: str) -> str:
    return (
        f"{system_prompt}\n\n"
        "The preceding native command was rejected by its argument contract. Use the supplied "
        "validation_replan details to call the available command again with complete, valid "
        "arguments. Preserve grounded user facts and do not expose validation details."
    )


def _agent_turn_validation_replan_prompt(system_prompt: str) -> str:
    return (
        f"{system_prompt}\n\n"
        "The preceding agent turn was rejected. Use validation_replan to return one complete "
        "assistant message or one valid available tool call. Preserve grounded user facts and "
        "do not expose validation details."
    )


def _is_incomplete_finish_reason(value: str | None) -> bool:
    if not value:
        return False
    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    reason = normalized.rsplit(".", 1)[-1]
    return reason in {
        "incomplete",
        "length",
        "max_output_tokens",
        "max_tokens",
        "token_limit",
    }


def _validation_replan_payload(
    user_payload: dict[str, Any],
    error: LlmValidationError,
) -> dict[str, Any]:
    rejected_output = error.rejected_output or ""
    validation_errors = error.validation_errors or [
        {
            "type": type(error).__name__,
            "loc": [],
            "msg": str(error)[:500],
        }
    ]
    return {
        **user_payload,
        "validation_replan": {
            "rejected_output": rejected_output[:4_000],
            "rejected_output_truncated": len(rejected_output) > 4_000,
            "validation_errors": validation_errors[:12],
        },
    }


def _error_record(
    config: ProviderBuildConfig,
    exc: Exception,
    attempt: int,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "provider": config.provider_name,
        "model": config.model,
        "attempt": str(attempt),
        "errorType": type(exc).__name__,
        "error": str(exc)[:300],
    }
    if isinstance(exc, LlmValidationError) and exc.validation_errors:
        record["validationErrors"] = exc.validation_errors[:12]
    return record
