from types import SimpleNamespace
import httpx
import pytest
from openai import APITimeoutError, AuthenticationError, PermissionDeniedError, RateLimitError
from app.config import Settings
from app.core.errors import AIServiceError
from app.providers.llm.openai_client import ExportMateOpenAIClient


def _mock_response(status_code: int) -> httpx.Response:
    return httpx.Response(
        status_code=status_code,
        request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
    )


@pytest.mark.asyncio
async def test_centralized_openai_client_missing_key_and_disabled_flag():
    missing_cfg = Settings(OPENAI_ENABLED=True, OPENAI_API_KEY="")
    missing_client = ExportMateOpenAIClient(missing_cfg)
    assert missing_client.configured is False
    with pytest.raises(AIServiceError) as exc_missing:
        await missing_client.create_response(instructions="sys", user_input="hi")
    assert exc_missing.value.status_code == 503
    assert exc_missing.value.code == "AI_PROVIDER_NOT_CONFIGURED"

    disabled_cfg = Settings(OPENAI_ENABLED=False, OPENAI_API_KEY="sk-dummy-disabled")
    disabled_client = ExportMateOpenAIClient(disabled_cfg)
    assert disabled_client.configured is False
    with pytest.raises(AIServiceError) as exc_disabled:
        await disabled_client.create_response(instructions="sys", user_input="hi")
    assert exc_disabled.value.status_code == 503
    assert exc_disabled.value.code == "AI_PROVIDER_NOT_CONFIGURED"


@pytest.mark.asyncio
async def test_centralized_openai_client_responses_api_success_and_usage():
    captured = {}

    class FakeResponses:
        async def create(self, **kwargs):
            captured["kwargs"] = kwargs
            return SimpleNamespace(
                id="resp_123",
                model="gpt-4o-mini",
                output_text="Incoterms 2020 define seller and buyer obligations.",
                usage=SimpleNamespace(input_tokens=45, output_tokens=18, total_tokens=63),
            )

    sdk = SimpleNamespace(responses=FakeResponses())
    client = ExportMateOpenAIClient(
        settings=Settings(OPENAI_ENABLED=True, OPENAI_API_KEY="sk-test-valid", OPENAI_MODEL="gpt-4o-mini"),
        async_sdk_client=sdk,
    )

    result = await client.create_response(
        instructions="You are ExportMate AI",
        user_input="Explain FOB vs CIF",
        temperature=0.1,
    )

    assert captured["kwargs"]["model"] == "gpt-4o-mini"
    assert captured["kwargs"]["instructions"] == "You are ExportMate AI"
    assert captured["kwargs"]["input"] == "Explain FOB vs CIF"
    assert result.text == "Incoterms 2020 define seller and buyer obligations."
    assert result.input_tokens == 45
    assert result.output_tokens == 18
    assert result.total_tokens == 63
    assert result.response_id == "resp_123"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc_factory", "expected_status", "expected_code"),
    [
        (lambda: AuthenticationError("bad key", response=_mock_response(401), body=None), 502, "AI_AUTH_ERROR"),
        (lambda: PermissionDeniedError("forbidden", response=_mock_response(403), body=None), 502, "AI_PERMISSION_DENIED"),
        (lambda: RateLimitError("rate limited", response=_mock_response(429), body=None), 429, "AI_RATE_LIMITED"),
        (lambda: APITimeoutError(request=httpx.Request("POST", "https://api.openai.com/v1/responses")), 504, "AI_PROVIDER_TIMEOUT"),
    ],
)
async def test_centralized_openai_client_maps_sdk_errors(exc_factory, expected_status, expected_code):
    class FailingResponses:
        async def create(self, **_kwargs):
            raise exc_factory()

    client = ExportMateOpenAIClient(
        settings=Settings(OPENAI_ENABLED=True, OPENAI_API_KEY="sk-test-err"),
        async_sdk_client=SimpleNamespace(responses=FailingResponses()),
    )

    with pytest.raises(AIServiceError) as exc:
        await client.create_response(instructions="sys", user_input="hello")
    assert exc.value.status_code == expected_status
    assert exc.value.code == expected_code


@pytest.mark.asyncio
async def test_centralized_client_gemini_success_json_fence_and_errors():
    captured_requests = []

    class FakeHttpClient:
        def __init__(self, handler):
            self._handler = handler

        async def post(self, url, *, headers=None, json=None, timeout=None):
            captured_requests.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
            return self._handler()

    def ok_handler():
        return httpx.Response(
            status_code=200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": '```json\n{"answer": "FOB transfers risk at ship rail"}\n```'}]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 32,
                    "candidatesTokenCount": 14,
                    "totalTokenCount": 46,
                },
                "modelVersion": "gemini-2.5-flash",
                "responseId": "gem_1",
            },
            request=httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"),
        )

    cfg = Settings(
        LLM_PROVIDER="auto",
        OPENAI_ENABLED=True,
        OPENAI_API_KEY="",
        GEMINI_ENABLED=True,
        GEMINI_API_KEY="gemini-test-key",
        GEMINI_MODEL="gemini-2.5-flash",
    )
    assert cfg.active_llm_provider == "gemini"
    assert cfg.openai_configured is True

    client = ExportMateOpenAIClient(settings=cfg, async_http_client=FakeHttpClient(ok_handler))
    parsed, result = await client.create_json_response(
        instructions="Return export guidance JSON",
        user_input="Explain FOB",
        temperature=0.0,
    )

    assert parsed["answer"] == "FOB transfers risk at ship rail"
    assert result.provider == "gemini"
    assert result.model == "gemini-2.5-flash"
    assert result.input_tokens == 32
    assert result.output_tokens == 14
    assert result.total_tokens == 46
    assert captured_requests[0]["headers"]["x-goog-api-key"] == "gemini-test-key"
    assert captured_requests[0]["json"]["generationConfig"]["responseMimeType"] == "application/json"

    def auth_err_handler():
        return httpx.Response(
            status_code=401,
            json={"error": {"message": "API key not valid"}},
            request=httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"),
        )

    err_client = ExportMateOpenAIClient(settings=cfg, async_http_client=FakeHttpClient(auth_err_handler))
    with pytest.raises(AIServiceError) as exc_auth:
        await err_client.create_response(instructions="sys", user_input="hi")
    assert exc_auth.value.status_code == 502
    assert exc_auth.value.code == "AI_AUTH_ERROR"
