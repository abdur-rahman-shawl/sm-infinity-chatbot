from typing import Any


class InfinityAiError(Exception):
    """Base Infinity AI error."""


class ProviderUnavailableError(InfinityAiError):
    """Raised when LLM access is required but unavailable."""


class ProviderRateLimitError(ProviderUnavailableError):
    """Raised when an LLM provider is temporarily rate limited."""


class ProviderRequestError(ProviderUnavailableError):
    """Raised when a provider rejects the request payload or schema."""


class LlmValidationError(InfinityAiError):
    """Raised when an LLM response fails required structured validation."""

    def __init__(
        self,
        message: str,
        *,
        validation_errors: list[dict[str, Any]] | None = None,
        rejected_output: str | None = None,
        attempts: list[dict[str, Any]] | None = None,
        selected_tool_name: str | None = None,
    ) -> None:
        super().__init__(message)
        self.validation_errors = validation_errors or []
        self.rejected_output = rejected_output
        self.attempts = attempts or []
        self.selected_tool_name = selected_tool_name


class PlatformBridgeError(InfinityAiError):
    """Raised when the Next.js platform bridge fails."""
