import json
import logging
from dataclasses import dataclass
from typing import Any
from openai import (
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    OpenAI,
    OpenAIError,
    PermissionDeniedError,
    RateLimitError,
)
from app.config import Settings, get_settings
from app.core.errors import AIServiceError

logger = logging.getLogger("exportmate_ai.openai")


@dataclass(frozen=True)
class OpenAIResult:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    response_id: str | None = None


def extract_response_text(response: Any) -> str:
    """Extract output text safely from an OpenAI Responses API object."""
    if response is None:
        return ""
    direct = getattr(response, "output_text", None)
    if isinstance(direct, str) and direct.strip():
        return direct.strip()

    chunks: list[str] = []
    for item in getattr(response, "output", None) or []:
        for content in getattr(item, "content", None) or []:
            text_val = getattr(content, "text", None)
            if isinstance(text_val, str) and text_val:
                chunks.append(text_val)
    return "\n".join(chunks).strip()


def extract_usage_counts(response: Any) -> tuple[int, int, int]:
    """Normalize token usage across Responses API fields without estimating cost."""
    usage_obj = getattr(response, "usage", None) if response is not None else None
    if usage_obj is None:
        return 0, 0, 0
    input_tokens = int(
        getattr(usage_obj, "input_tokens", None)
        or getattr(usage_obj, "prompt_tokens", 0)
        or 0
    )
    output_tokens = int(
        getattr(usage_obj, "output_tokens", None)
        or getattr(usage_obj, "completion_tokens", 0)
        or 0
    )
    total_tokens = int(
        getattr(usage_obj, "total_tokens", None) or (input_tokens + output_tokens)
    )
    return input_tokens, output_tokens, total_tokens


def classify_openai_error(exc: Exception) -> tuple[int, str, str, str]:
    """Map OpenAI SDK failures into consistent HTTP status, code, fallback reason, and safe message."""
    if isinstance(exc, APITimeoutError):
        return (504, "AI_PROVIDER_TIMEOUT", "openai_timeout", "OpenAI API request timed out")
    if isinstance(exc, AuthenticationError):
        return (
            502,
            "AI_AUTH_ERROR",
            "openai_auth_error",
            "OpenAI API authentication failed; verify OPENAI_API_KEY",
        )
    if isinstance(exc, PermissionDeniedError):
        return (
            502,
            "AI_PERMISSION_DENIED",
            "openai_forbidden",
            "OpenAI API permission denied for configured project or model",
        )
    if isinstance(exc, RateLimitError):
        return (
            429,
            "AI_RATE_LIMITED",
            "openai_rate_limited",
            "OpenAI API rate limit or quota exceeded",
        )
    if isinstance(exc, AIServiceError):
        reason = {
            "AI_PROVIDER_TIMEOUT": "openai_timeout",
            "AI_AUTH_ERROR": "openai_auth_error",
            "AI_PERMISSION_DENIED": "openai_forbidden",
            "AI_RATE_LIMITED": "openai_rate_limited",
            "AI_PROVIDER_NOT_CONFIGURED": "openai_not_configured",
        }.get(exc.code, "openai_error")
        return (exc.status_code, exc.code, reason, exc.message)

    return (502, "AI_PROVIDER_ERROR", "openai_error", f"OpenAI API error: {type(exc).__name__}")


class ExportMateOpenAIClient:
    """Centralized OpenAI Responses API client with timeouts, bounded retries, and safe errors."""

    def __init__(
        self,
        settings: Settings | None = None,
        async_sdk_client: AsyncOpenAI | None = None,
        sync_sdk_client: OpenAI | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._async_sdk = async_sdk_client
        self._sync_sdk = sync_sdk_client

    @property
    def enabled(self) -> bool:
        return bool(self.settings.OPENAI_ENABLED)

    @property
    def configured(self) -> bool:
        return bool(self.settings.openai_configured)

    def _assert_configured(self) -> None:
        if not self.settings.OPENAI_ENABLED:
            raise AIServiceError(
                status_code=503,
                code="AI_PROVIDER_NOT_CONFIGURED",
                message="OpenAI integration is disabled (OPENAI_ENABLED=false)",
            )
        if not self.settings.OPENAI_API_KEY.strip():
            raise AIServiceError(
                status_code=503,
                code="AI_PROVIDER_NOT_CONFIGURED",
                message="OPENAI_API_KEY is not configured",
            )

    def _get_async_sdk(self) -> AsyncOpenAI:
        self._assert_configured()
        if self._async_sdk is None:
            self._async_sdk = AsyncOpenAI(
                api_key=self.settings.OPENAI_API_KEY,
                timeout=self.settings.LLM_TIMEOUT_SECONDS,
                max_retries=2,
            )
        return self._async_sdk

    def get_sync_sdk(self) -> OpenAI:
        self._assert_configured()
        if self._sync_sdk is None:
            self._sync_sdk = OpenAI(
                api_key=self.settings.OPENAI_API_KEY,
                timeout=self.settings.LLM_TIMEOUT_SECONDS,
                max_retries=2,
            )
        return self._sync_sdk

    async def create_response(
        self,
        *,
        instructions: str,
        user_input: str | list[dict[str, Any]],
        temperature: float = 0.1,
        text_format: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> OpenAIResult:
        """Calls the official OpenAI Responses API and returns normalized text + token usage."""
        sdk = self._get_async_sdk()
        target_model = (model or self.settings.OPENAI_MODEL or "gpt-4o-mini").strip()

        kwargs: dict[str, Any] = {
            "model": target_model,
            "instructions": instructions,
            "input": user_input,
            "temperature": temperature,
        }
        if text_format is not None:
            kwargs["text"] = {"format": text_format}

        try:
            response = await sdk.responses.create(**kwargs)
        except OpenAIError as exc:
            status_code, code, reason, safe_msg = classify_openai_error(exc)
            logger.warning(
                "OpenAI Responses API failure [%s/%s] model=%s",
                code,
                reason,
                target_model,
            )
            raise AIServiceError(status_code=status_code, code=code, message=safe_msg) from exc

        text = extract_response_text(response)
        input_tokens, output_tokens, total_tokens = extract_usage_counts(response)
        return OpenAIResult(
            text=text,
            model=getattr(response, "model", None) or target_model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            response_id=getattr(response, "id", None),
        )

    async def create_json_response(
        self,
        *,
        instructions: str,
        user_input: str | list[dict[str, Any]],
        temperature: float = 0.0,
        json_schema: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> tuple[dict[str, Any], OpenAIResult]:
        """Calls the Responses API enforcing JSON output and parses the payload safely."""
        if json_schema is not None:
            text_format = {
                "type": "json_schema",
                "name": json_schema.get("name", "structured_response"),
                "schema": json_schema.get("schema", {}),
                "strict": bool(json_schema.get("strict", False)),
            }
        else:
            text_format = {"type": "json_object"}

        result = await self.create_response(
            instructions=instructions,
            user_input=user_input,
            temperature=temperature,
            text_format=text_format,
            model=model,
        )

        try:
            parsed = json.loads(result.text or "{}")
        except json.JSONDecodeError as exc:
            raise AIServiceError(
                status_code=502,
                code="INVALID_AI_STRUCTURED_OUTPUT",
                message="AI provider returned non-JSON structured output",
            ) from exc

        if not isinstance(parsed, dict):
            raise AIServiceError(
                status_code=502,
                code="INVALID_AI_STRUCTURED_OUTPUT",
                message="AI provider JSON response must be an object",
            )
        return parsed, result


_override_openai_client: ExportMateOpenAIClient | None = None


def get_openai_client(settings: Settings | None = None) -> ExportMateOpenAIClient:
    if _override_openai_client is not None:
        return _override_openai_client
    return ExportMateOpenAIClient(settings or get_settings())


def set_openai_client_override(client: ExportMateOpenAIClient | None) -> None:
    global _override_openai_client
    _override_openai_client = client
