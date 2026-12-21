import json
import pytest
from httpx import ASGITransport, AsyncClient
from app.config import Settings
from app.main import create_app
from app.providers.llm.openai_client import OpenAIResult, set_openai_client_override
from app.services.export_intelligence_service import (
    AssistantQueryRequest,
    CsvPlanRequest,
    answer_assistant_query,
    plan_csv_analysis_ai,
)


class _StubExportAiClient:
    def __init__(self, text_response: str, web_sources=()):
        self._text = text_response
        self._web_sources = web_sources

    async def create_response(self, **_kwargs):
        return OpenAIResult(
            text=self._text,
            model="gemini-2.5-flash",
            input_tokens=120,
            output_tokens=80,
            total_tokens=200,
            provider="gemini",
            web_sources=self._web_sources,
        )

    async def create_json_response(self, **_kwargs):
        return json.loads(self._text), OpenAIResult(
            text=self._text,
            model="gemini-2.5-flash",
            input_tokens=60,
            output_tokens=40,
            total_tokens=100,
            provider="gemini",
        )


def test_csv_plan_requires_internal_token(monkeypatch):
    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "test-internal-token-123")
    from fastapi.testclient import TestClient

    client = TestClient(create_app())
    r = client.post("/internal/ai/csv/plan", json={"question": "Total spend", "columns": []})
    assert r.status_code == 401

    r2 = client.post("/internal/ai/chat/stream", json={"question": "Hello"})
    assert r2.status_code == 401


@pytest.mark.asyncio
async def test_assistant_returns_memory_updates_and_web_sources():
    stub_json = json.dumps(
        {
            "answer": "For commercial import of 5,000 LED lights from China to India, check BIS CRS and HS 9405.",
            "generalExplanation": "",
            "suggestedQuestions": ["What wattage are the LED lights?", "Are they already BIS registered?"],
            "missingDataWarnings": ["Confirm exact wattage and BIS CRS applicability on bis.gov.in."],
            "memoryUpdates": {
                "product": "LED lights",
                "originCountry": "China",
                "destinationCountry": "India",
                "quantity": "5000 units",
                "purpose": "commercial resale",
            },
        }
    )
    set_openai_client_override(_StubExportAiClient(stub_json, web_sources=({"title": "BIS India", "sourceName": "BIS", "url": "https://www.bis.gov.in/", "retrievedAt": "2026-12-21T00:00:00+00:00", "kind": "WEB_GROUNDING"},)))
    try:
        settings = Settings(GEMINI_API_KEY="test-key", GEMINI_ENABLED=True, LLM_PROVIDER="gemini")
        res = await answer_assistant_query(
            AssistantQueryRequest(
                question="Commercial resale, 5000 units",
                conversationMemory={"product": "LED lights", "originCountry": "China", "destinationCountry": "India"},
                enableWebSearch=True,
            ),
            settings,
        )
        assert res["provider"] == "gemini"
        assert res["memoryUpdates"]["purpose"] == "commercial resale"
        assert res["webSources"][0]["url"] == "https://www.bis.gov.in/"
        assert any(c.get("kind") == "WEB_GROUNDING" for c in res["citations"])
    finally:
        set_openai_client_override(None)


@pytest.mark.asyncio
async def test_csv_planner_deterministic_fallback():
    settings = Settings(OPENAI_API_KEY="", GEMINI_API_KEY="", OPENAI_ENABLED=False, GEMINI_ENABLED=False)
    dup = await plan_csv_analysis_ai(CsvPlanRequest(question="Find duplicate invoices", columns=[{"name": "Invoice No"}]), settings)
    assert dup["plan"]["operation"] == "duplicates"

    trend = await plan_csv_analysis_ai(CsvPlanRequest(question="Compare monthly export trend", columns=[{"name": "Date"}, {"name": "Value"}]), settings)
    assert trend["plan"]["operation"] == "monthly_trend"
    assert trend["plan"]["chartType"] == "line"

    anom = await plan_csv_analysis_ai(CsvPlanRequest(question="Show unusual transaction values", columns=[{"name": "Value"}]), settings)
    assert anom["plan"]["operation"] == "anomalies"


@pytest.mark.asyncio
async def test_internal_chat_stream_returns_sse_fallback(monkeypatch):
    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "test-internal-token-123")
    monkeypatch.setenv("OPENAI_ENABLED", "false")
    monkeypatch.setenv("GEMINI_ENABLED", "false")
    from app.config import get_settings

    get_settings.cache_clear()
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/internal/ai/chat/stream",
            headers={"X-Internal-Service-Token": "test-internal-token-123"},
            json={"question": "What is FOB?"},
        )
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")
        assert "event: delta" in resp.text
        assert "event: done" in resp.text
    get_settings.cache_clear()
