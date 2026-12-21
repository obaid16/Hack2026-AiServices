import asyncio
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, AsyncIterator
import httpx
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
    provider: str = "openai"
    web_sources: tuple[dict[str, str], ...] = ()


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


GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


def _strip_markdown_code_fences(raw_text: str) -> str:
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json|JSON)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _format_gemini_contents(user_input: str | list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(user_input, str):
        return [{"role": "user", "parts": [{"text": user_input}]}]
    contents: list[dict[str, Any]] = []
    for item in user_input:
        if isinstance(item, dict):
            role = "model" if item.get("role") in ("assistant", "model") else "user"
            content = item.get("content")
            if isinstance(content, str):
                contents.append({"role": role, "parts": [{"text": content}]})
            elif isinstance(content, list):
                parts = []
                for part in content:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        parts.append({"text": part["text"]})
                    elif isinstance(part, str):
                        parts.append({"text": part})
                if parts:
                    contents.append({"role": role, "parts": parts})
    return contents or [{"role": "user", "parts": [{"text": json.dumps(user_input)}]}]


def _classify_gemini_http_error(status_code: int, message: str = "") -> tuple[int, str, str, str]:
    if status_code in (401, 403):
        if status_code == 401 or "api key" in message.lower() or "unauthenticated" in message.lower():
            return (
                502,
                "AI_AUTH_ERROR",
                "gemini_auth_error",
                "Gemini API authentication failed; verify GEMINI_API_KEY",
            )
        return (
            502,
            "AI_PERMISSION_DENIED",
            "gemini_forbidden",
            "Gemini API permission denied for configured project or model",
        )
    if status_code == 429:
        return (
            429,
            "AI_RATE_LIMITED",
            "gemini_rate_limited",
            "Gemini API rate limit or quota exceeded",
        )
    if status_code in (408, 504):
        return (504, "AI_PROVIDER_TIMEOUT", "gemini_timeout", "Gemini API request timed out")
    return (502, "AI_PROVIDER_ERROR", "gemini_error", f"Gemini API error (HTTP {status_code})")


def classify_openai_error(exc: Exception) -> tuple[int, str, str, str]:
    """Map OpenAI/Gemini SDK & HTTP failures into consistent HTTP status, code, fallback reason, and safe message."""
    if isinstance(exc, APITimeoutError):
        return (504, "AI_PROVIDER_TIMEOUT", "openai_timeout", "OpenAI API request timed out")
    if isinstance(exc, httpx.TimeoutException):
        return (504, "AI_PROVIDER_TIMEOUT", "gemini_timeout", "AI provider request timed out")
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
        prefix = "gemini" if "gemini" in exc.message.lower() else "openai"
        reason = {
            "AI_PROVIDER_TIMEOUT": f"{prefix}_timeout",
            "AI_AUTH_ERROR": f"{prefix}_auth_error",
            "AI_PERMISSION_DENIED": f"{prefix}_forbidden",
            "AI_RATE_LIMITED": f"{prefix}_rate_limited",
            "AI_PROVIDER_NOT_CONFIGURED": f"{prefix}_not_configured",
        }.get(exc.code, f"{prefix}_error")
        return (exc.status_code, exc.code, reason, exc.message)

    return (502, "AI_PROVIDER_ERROR", "ai_provider_error", f"AI provider error: {type(exc).__name__}")


def _extract_gemini_grounding_sources(data: dict[str, Any]) -> tuple[dict[str, str], ...]:
    """Extract verified web grounding sources (title + https URL + retrieval timestamp) from Gemini metadata."""
    retrieved_at = datetime.now(timezone.utc).isoformat()
    seen_urls: set[str] = set()
    sources: list[dict[str, str]] = []
    for cand in data.get("candidates") or []:
        meta = cand.get("groundingMetadata") or {}
        for chunk in meta.get("groundingChunks") or []:
            web = chunk.get("web") or {}
            uri = str(web.get("uri") or "").strip()
            title = str(web.get("title") or "").strip()
            if not uri.startswith(("https://", "http://")) or uri in seen_urls:
                continue
            seen_urls.add(uri)
            sources.append(
                {
                    "title": title or uri,
                    "sourceName": title or "Web Source",
                    "url": uri,
                    "retrievedAt": retrieved_at,
                    "kind": "WEB_GROUNDING",
                }
            )
    return tuple(sources[:10])


class ExportMateOpenAIClient:
    """Centralized LLM client supporting OpenAI Responses API and Google Gemini generateContent with timeouts, bounded retries, and safe errors."""

    def __init__(
        self,
        settings: Settings | None = None,
        async_sdk_client: AsyncOpenAI | None = None,
        sync_sdk_client: OpenAI | None = None,
        async_http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._async_sdk = async_sdk_client
        self._sync_sdk = sync_sdk_client
        self._async_http = async_http_client

    @property
    def active_provider(self) -> str:
        if self._async_sdk is not None and self.settings.OPENAI_ENABLED:
            return "openai"
        return self.settings.active_llm_provider

    @property
    def enabled(self) -> bool:
        return bool(self.settings.OPENAI_ENABLED or self.settings.GEMINI_ENABLED)

    @property
    def configured(self) -> bool:
        return self.active_provider != "none"

    def _assert_configured(self) -> str:
        provider = self.active_provider
        if provider == "none":
            if self.settings.LLM_PROVIDER == "gemini" or (
                not self.settings.OPENAI_ENABLED and not self.settings.gemini_configured
            ):
                msg = (
                    "AI provider is disabled"
                    if not self.settings.OPENAI_ENABLED and not self.settings.GEMINI_ENABLED
                    else "AI API key is not configured (set OPENAI_API_KEY or GEMINI_API_KEY)"
                )
            else:
                msg = "OPENAI_API_KEY / GEMINI_API_KEY is not configured"
            raise AIServiceError(
                status_code=503,
                code="AI_PROVIDER_NOT_CONFIGURED",
                message=msg,
            )
        return provider

    def _get_async_sdk(self) -> AsyncOpenAI:
        if not self.settings.openai_only_configured and self._async_sdk is None:
            raise AIServiceError(
                status_code=503,
                code="AI_PROVIDER_NOT_CONFIGURED",
                message="OPENAI_API_KEY is not configured",
            )
        if self._async_sdk is None:
            self._async_sdk = AsyncOpenAI(
                api_key=self.settings.OPENAI_API_KEY,
                timeout=self.settings.LLM_TIMEOUT_SECONDS,
                max_retries=2,
            )
        return self._async_sdk

    def get_sync_sdk(self) -> OpenAI:
        if not self.settings.openai_only_configured and self._sync_sdk is None:
            raise AIServiceError(
                status_code=503,
                code="AI_PROVIDER_NOT_CONFIGURED",
                message="OPENAI_API_KEY is not configured",
            )
        if self._sync_sdk is None:
            self._sync_sdk = OpenAI(
                api_key=self.settings.OPENAI_API_KEY,
                timeout=self.settings.LLM_TIMEOUT_SECONDS,
                max_retries=2,
            )
        return self._sync_sdk

    async def _create_gemini_response(
        self,
        *,
        instructions: str,
        user_input: str | list[dict[str, Any]],
        temperature: float = 0.1,
        text_format: dict[str, Any] | None = None,
        model: str | None = None,
        enable_web_search: bool = False,
    ) -> OpenAIResult:
        target_model = (model or self.settings.GEMINI_MODEL or "gemini-2.5-flash").strip()
        fallback_model = (getattr(self.settings, "GEMINI_FALLBACK_MODEL", "") or "").strip()
        models_to_try = [target_model]
        if fallback_model and fallback_model != target_model:
            models_to_try.append(fallback_model)

        effective_instructions = instructions or ""
        generation_config: dict[str, Any] = {"temperature": temperature}

        if text_format is not None and not enable_web_search:
            fmt_type = text_format.get("type")
            if fmt_type in ("json_object", "json_schema"):
                generation_config["responseMimeType"] = "application/json"
            if fmt_type == "json_schema" and isinstance(text_format.get("schema"), dict):
                schema_str = json.dumps(text_format["schema"])
                effective_instructions = (
                    f"{effective_instructions}\n\n"
                    f"Respond strictly with valid JSON matching this schema: {schema_str}"
                ).strip()

        body: dict[str, Any] = {
            "contents": _format_gemini_contents(user_input),
            "generationConfig": generation_config,
        }
        if enable_web_search:
            body["tools"] = [{"google_search": {}}]
        if effective_instructions.strip():
            body["systemInstruction"] = {"parts": [{"text": effective_instructions.strip()}]}

        headers = {
            "x-goog-api-key": self.settings.GEMINI_API_KEY.strip(),
            "Content-Type": "application/json",
        }

        last_exc: Exception | None = None
        response: httpx.Response | None = None
        active_model = target_model

        for model_idx, candidate_model in enumerate(models_to_try):
            active_model = candidate_model
            url = f"{GEMINI_BASE_URL}/models/{candidate_model}:generateContent"
            max_attempts = 2 if model_idx == 0 else 1

            for attempt in range(max_attempts):
                try:
                    if self._async_http is not None:
                        response = await self._async_http.post(
                            url,
                            headers=headers,
                            json=body,
                            timeout=self.settings.LLM_TIMEOUT_SECONDS,
                        )
                    else:
                        async with httpx.AsyncClient(timeout=self.settings.LLM_TIMEOUT_SECONDS) as client:
                            response = await client.post(url, headers=headers, json=body)
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_exc = exc
                    response = None
                    if attempt < max_attempts - 1:
                        await asyncio.sleep(0.35 * (attempt + 1))
                        continue
                    if model_idx < len(models_to_try) - 1:
                        break
                    status_code, code, reason, safe_msg = classify_openai_error(exc)
                    logger.warning("Gemini API transport failure [%s/%s] model=%s", code, reason, candidate_model)
                    raise AIServiceError(status_code=status_code, code=code, message=safe_msg) from exc

                # If google_search grounding tool isn't enabled on this key/model, retry cleanly without tools
                if response.status_code in (400, 403, 404) and enable_web_search and "tools" in body:
                    logger.info("Gemini google_search tool rejected (%s); retrying without grounding", response.status_code)
                    body_no_tools = {k: v for k, v in body.items() if k != "tools"}
                    if text_format is not None:
                        fmt_type = text_format.get("type")
                        if fmt_type in ("json_object", "json_schema"):
                            body_no_tools["generationConfig"] = {
                                **body_no_tools.get("generationConfig", {}),
                                "responseMimeType": "application/json",
                            }
                    body = body_no_tools
                    enable_web_search = False
                    continue

                if response.status_code in (429, 500, 502, 503, 504) and attempt < max_attempts - 1:
                    await asyncio.sleep(0.4 * (attempt + 1))
                    continue
                break

            if response is not None and response.status_code < 400:
                break
            if response is not None and response.status_code in (429, 500, 502, 503, 504) and model_idx < len(models_to_try) - 1:
                logger.info("Gemini model %s returned %s; trying fallback model %s", candidate_model, response.status_code, models_to_try[model_idx + 1])
                continue
            break

        if response is None:
            status_code, code, reason, safe_msg = classify_openai_error(last_exc or RuntimeError("Gemini transport error"))
            raise AIServiceError(status_code=status_code, code=code, message=safe_msg) from last_exc

        if response.status_code >= 400:
            err_msg = ""
            try:
                err_payload = response.json()
                err_msg = str((err_payload.get("error") or {}).get("message") or "")
            except Exception:
                err_msg = ""
            status_code, code, reason, safe_msg = _classify_gemini_http_error(
                response.status_code, err_msg
            )
            logger.warning(
                "Gemini API HTTP failure status=%s [%s/%s] model=%s",
                response.status_code,
                code,
                reason,
                active_model,
            )
            raise AIServiceError(status_code=status_code, code=code, message=safe_msg) from last_exc

        try:
            data = response.json()
        except ValueError as exc:
            raise AIServiceError(
                status_code=502,
                code="INVALID_AI_STRUCTURED_OUTPUT",
                message="Gemini API returned invalid JSON payload",
            ) from exc

        chunks: list[str] = []
        for cand in data.get("candidates") or []:
            content = cand.get("content") or {}
            for part in content.get("parts") or []:
                txt = part.get("text")
                if isinstance(txt, str) and txt:
                    chunks.append(txt)
        text = "\n".join(chunks).strip()

        usage_meta = data.get("usageMetadata") or {}
        input_tokens = int(usage_meta.get("promptTokenCount") or 0)
        output_tokens = int(
            (usage_meta.get("candidatesTokenCount") or 0)
            + (usage_meta.get("thoughtsTokenCount") or 0)
        )
        total_tokens = int(usage_meta.get("totalTokenCount") or (input_tokens + output_tokens))
        web_sources = _extract_gemini_grounding_sources(data)

        return OpenAIResult(
            text=text,
            model=str(data.get("modelVersion") or active_model),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            response_id=data.get("responseId"),
            provider="gemini",
            web_sources=web_sources,
        )

    async def stream_gemini_response(
        self,
        *,
        instructions: str,
        user_input: str | list[dict[str, Any]],
        temperature: float = 0.2,
        model: str | None = None,
        enable_web_search: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        """Streams incremental text chunks and final usage/source metadata from Gemini SSE."""
        provider = self._assert_configured()
        if provider != "gemini":
            res = await self.create_response(
                instructions=instructions,
                user_input=user_input,
                temperature=temperature,
                model=model,
            )
            if res.text:
                yield {"type": "delta", "text": res.text}
            yield {"type": "done", "result": res}
            return

        target_model = (model or self.settings.GEMINI_MODEL or "gemini-2.5-flash").strip()
        fallback_model = (getattr(self.settings, "GEMINI_FALLBACK_MODEL", "") or "").strip()
        models_to_try = [target_model]
        if fallback_model and fallback_model != target_model:
            models_to_try.append(fallback_model)

        body: dict[str, Any] = {
            "contents": _format_gemini_contents(user_input),
            "generationConfig": {"temperature": temperature},
        }
        if enable_web_search:
            body["tools"] = [{"google_search": {}}]
        if (instructions or "").strip():
            body["systemInstruction"] = {"parts": [{"text": instructions.strip()}]}

        headers = {
            "x-goog-api-key": self.settings.GEMINI_API_KEY.strip(),
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }

        last_exc: Exception | None = None
        for model_idx, candidate_model in enumerate(models_to_try):
            url = f"{GEMINI_BASE_URL}/models/{candidate_model}:streamGenerateContent?alt=sse"
            accumulated: list[str] = []
            web_sources: list[dict[str, str]] = []
            seen_urls: set[str] = set()
            model_version = candidate_model
            input_tokens = 0
            output_tokens = 0
            total_tokens = 0
            response_id: str | None = None
            streamed_any = False

            try:
                async with httpx.AsyncClient(timeout=self.settings.LLM_TIMEOUT_SECONDS) as client:
                    async with client.stream("POST", url, headers=headers, json=body) as resp:
                        if resp.status_code in (400, 403, 404) and enable_web_search and "tools" in body:
                            body = {k: v for k, v in body.items() if k != "tools"}
                            enable_web_search = False
                            async with client.stream("POST", url, headers=headers, json=body) as resp_retry:
                                resp_obj = resp_retry
                                if resp_obj.status_code >= 400:
                                    status_code, code, _r, safe_msg = _classify_gemini_http_error(resp_obj.status_code)
                                    raise AIServiceError(status_code=status_code, code=code, message=safe_msg)
                                async for line in resp_obj.aiter_lines():
                                    if not line or not line.startswith("data:"):
                                        continue
                                    raw_json = line[5:].strip()
                                    if not raw_json or raw_json == "[DONE]":
                                        continue
                                    try:
                                        chunk = json.loads(raw_json)
                                    except json.JSONDecodeError:
                                        continue
                                    model_version = str(chunk.get("modelVersion") or model_version)
                                    response_id = chunk.get("responseId") or response_id
                                    for cand in chunk.get("candidates") or []:
                                        for part in (cand.get("content") or {}).get("parts") or []:
                                            txt = part.get("text")
                                            if isinstance(txt, str) and txt:
                                                streamed_any = True
                                                accumulated.append(txt)
                                                yield {"type": "delta", "text": txt}
                                    usage_meta = chunk.get("usageMetadata") or {}
                                    if usage_meta:
                                        input_tokens = int(usage_meta.get("promptTokenCount") or input_tokens)
                                        output_tokens = int((usage_meta.get("candidatesTokenCount") or 0) + (usage_meta.get("thoughtsTokenCount") or 0)) or output_tokens
                                        total_tokens = int(usage_meta.get("totalTokenCount") or (input_tokens + output_tokens))
                        elif resp.status_code in (429, 500, 502, 503, 504) and model_idx < len(models_to_try) - 1:
                            logger.info("Gemini stream model %s returned %s; trying fallback %s", candidate_model, resp.status_code, models_to_try[model_idx + 1])
                            continue
                        elif resp.status_code >= 400:
                            status_code, code, _r, safe_msg = _classify_gemini_http_error(resp.status_code)
                            raise AIServiceError(status_code=status_code, code=code, message=safe_msg)
                        else:
                            async for line in resp.aiter_lines():
                                if not line or not line.startswith("data:"):
                                    continue
                                raw_json = line[5:].strip()
                                if not raw_json or raw_json == "[DONE]":
                                    continue
                                try:
                                    chunk = json.loads(raw_json)
                                except json.JSONDecodeError:
                                    continue
                                model_version = str(chunk.get("modelVersion") or model_version)
                                response_id = chunk.get("responseId") or response_id
                                for cand in chunk.get("candidates") or []:
                                    for part in (cand.get("content") or {}).get("parts") or []:
                                        txt = part.get("text")
                                        if isinstance(txt, str) and txt:
                                            streamed_any = True
                                            accumulated.append(txt)
                                            yield {"type": "delta", "text": txt}
                                for src in _extract_gemini_grounding_sources(chunk):
                                    if src["url"] not in seen_urls:
                                        seen_urls.add(src["url"])
                                        web_sources.append(src)
                                usage_meta = chunk.get("usageMetadata") or {}
                                if usage_meta:
                                    input_tokens = int(usage_meta.get("promptTokenCount") or input_tokens)
                                    output_tokens = int((usage_meta.get("candidatesTokenCount") or 0) + (usage_meta.get("thoughtsTokenCount") or 0)) or output_tokens
                                    total_tokens = int(usage_meta.get("totalTokenCount") or (input_tokens + output_tokens))
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if not streamed_any and model_idx < len(models_to_try) - 1:
                    continue
                status_code, code, _r, safe_msg = classify_openai_error(exc)
                raise AIServiceError(status_code=status_code, code=code, message=safe_msg) from exc

            yield {
                "type": "done",
                "result": OpenAIResult(
                    text="".join(accumulated).strip(),
                    model=model_version,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=total_tokens,
                    response_id=response_id,
                    provider="gemini",
                    web_sources=tuple(web_sources),
                ),
            }
            return

        status_code, code, _r, safe_msg = classify_openai_error(last_exc or RuntimeError("Gemini stream failed"))
        raise AIServiceError(status_code=status_code, code=code, message=safe_msg) from last_exc

    async def create_response(
        self,
        *,
        instructions: str,
        user_input: str | list[dict[str, Any]],
        temperature: float = 0.1,
        text_format: dict[str, Any] | None = None,
        model: str | None = None,
        enable_web_search: bool = False,
    ) -> OpenAIResult:
        """Calls the active LLM provider (OpenAI Responses API or Google Gemini) and returns normalized text + token usage."""
        provider = self._assert_configured()
        if provider == "gemini":
            return await self._create_gemini_response(
                instructions=instructions,
                user_input=user_input,
                temperature=temperature,
                text_format=text_format,
                model=model,
                enable_web_search=enable_web_search,
            )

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
            provider="openai",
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
        """Calls the active LLM enforcing JSON output and parses the payload safely."""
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
            parsed = json.loads(_strip_markdown_code_fences(result.text or "{}"))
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
