import json
from types import SimpleNamespace
import httpx
from fastapi.testclient import TestClient
from openai import APITimeoutError, RateLimitError
from app.config import get_settings
from app.main import create_app
from app.providers.llm.openai_client import ExportMateOpenAIClient, set_openai_client_override


def _auth_headers():
    return {"X-Internal-Service-Token": "test-internal-token-32-chars-minimum"}


def test_internal_insights_requires_token(monkeypatch):
    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "test-internal-token-32-chars-minimum")
    get_settings.cache_clear()
    client = TestClient(create_app())

    res = client.post("/internal/ai/insights", json={})
    assert res.status_code == 401


def test_insights_openai_synthesis_and_insufficient_data(monkeypatch):
    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "test-internal-token-32-chars-minimum")
    monkeypatch.setenv("OPENAI_ENABLED", "true")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy-test")
    get_settings.cache_clear()

    ai_json = json.dumps({
        "executiveSummary": "Shipments to Germany show recurring validation failures and one landed cost spike.",
        "categoryCommentaries": {
            "shipmentCommentary": "1 of 3 shipments was delayed on the Germany lane.",
            "costCommentary": "EST-3 landed cost exceeded USD average by 90%.",
            "documentationCommentary": "HS Code and Packing List discrepancies appeared repeatedly.",
            "complianceCommentary": "2 assessments require EU customs confirmation.",
            "productCommentary": "Brass Valve leads volume across 2 destinations.",
            "operationalCommentary": "3 pending human reviews remain open.",
        },
        "prioritizedActions": ["Audit EST-3 freight charges"],
        "additionalDataLimitations": [],
    })

    class FakeResponses:
        async def create(self, **_kwargs):
            return SimpleNamespace(
                id="resp_ins_1",
                model="gpt-4o-mini",
                output_text=ai_json,
                usage=SimpleNamespace(input_tokens=230, output_tokens=85, total_tokens=315),
            )

    try:
        set_openai_client_override(
            ExportMateOpenAIClient(
                settings=get_settings(),
                async_sdk_client=SimpleNamespace(responses=FakeResponses()),
            )
        )
        client = TestClient(create_app())

        # 1. Valid populated metrics -> OpenAI synthesis
        res = client.post(
            "/internal/ai/insights",
            headers=_auth_headers(),
            json={
                "keyMetrics": {
                    "totalShipments": 3,
                    "completedShipments": 2,
                    "pendingShipments": 1,
                    "delayedShipments": 1,
                    "totalCostEstimates": 3,
                    "totalValidationRuns": 3,
                    "failedValidationRuns": 2,
                    "totalComplianceAssessments": 2,
                },
                "shipmentStats": {"totalShipments": 3, "completedShipments": 2, "pendingShipments": 1, "delayedShipments": 1},
                "costStats": {"totalCostEstimates": 3, "currencyExposure": [{"currency": "USD"}]},
                "documentationStats": {"totalAnalyses": 2, "totalValidationRuns": 3, "failedValidationRuns": 2},
                "complianceStats": {"totalAssessments": 2, "verificationRequiredCount": 2},
                "productMarketStats": {"topProducts": [{"productName": "Brass Valve"}], "destinationDistribution": [{"destinationCountry": "Germany"}]},
                "operationalStats": {"pendingApprovalsTotal": 3, "openValidationFindings": 2},
                "anomalies": [{"type": "COST_ABOVE_AVERAGE", "severity": "HIGH", "recommendedAction": "Inspect EST-3"}],
                "dataLimitations": [],
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["provider"] == "openai"
        assert body["usage"]["totalTokens"] == 315
        assert body["fallbackUsed"] is False
        assert "EST-3" in body["recommendedActions"] or "Audit EST-3 freight charges" in body["recommendedActions"]
        assert body["shipmentInsights"]["metrics"]["totalShipments"] == 3

        # 2. Insufficient / zero data -> skips hallucination cleanly, 0 confidence, clear data limitation
        empty_res = client.post(
            "/internal/ai/insights",
            headers=_auth_headers(),
            json={"keyMetrics": {}, "shipmentStats": {}, "costStats": {}, "documentationStats": {}},
        )
        assert empty_res.status_code == 200
        e = empty_res.json()
        assert e["confidence"] == 0.0
        assert any("Insufficient" in l for l in e["dataLimitations"])
    finally:
        set_openai_client_override(None)


def test_insights_rate_limit_and_timeout_fallbacks(monkeypatch):
    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "test-internal-token-32-chars-minimum")
    monkeypatch.setenv("OPENAI_ENABLED", "true")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy-test")
    get_settings.cache_clear()

    req = httpx.Request("POST", "https://api.openai.com/v1/responses")
    resp = httpx.Response(429, request=req)

    class RateLimitedResponses:
        async def create(self, **_kwargs):
            raise RateLimitError("Rate limited", response=resp, body=None)

    class TimeoutResponses:
        async def create(self, **_kwargs):
            raise APITimeoutError(request=req)

    payload = {
        "keyMetrics": {"totalShipments": 4, "completedShipments": 4, "delayedShipments": 1},
        "shipmentStats": {"totalShipments": 4, "completedShipments": 4, "delayedShipments": 1},
        "costStats": {"totalCostEstimates": 0, "currencyExposure": []},
        "documentationStats": {"totalAnalyses": 1, "totalValidationRuns": 2, "failedValidationRuns": 0},
        "complianceStats": {"totalAssessments": 1, "verificationRequiredCount": 0},
        "productMarketStats": {"topProducts": [], "destinationDistribution": []},
        "operationalStats": {"pendingApprovalsTotal": 0, "openValidationFindings": 0},
        "anomalies": [],
    }

    try:
        set_openai_client_override(
            ExportMateOpenAIClient(settings=get_settings(), async_sdk_client=SimpleNamespace(responses=RateLimitedResponses()))
        )
        client = TestClient(create_app())

        rl = client.post("/internal/ai/insights", headers=_auth_headers(), json=payload)
        assert rl.status_code == 200
        assert rl.json()["fallbackUsed"] is True
        assert rl.json()["fallbackReason"] == "openai_rate_limited"

        set_openai_client_override(
            ExportMateOpenAIClient(settings=get_settings(), async_sdk_client=SimpleNamespace(responses=TimeoutResponses()))
        )
        to = client.post("/internal/ai/insights", headers=_auth_headers(), json=payload)
        assert to.status_code == 200
        assert to.json()["fallbackUsed"] is True
        assert to.json()["fallbackReason"] == "openai_timeout"
    finally:
        set_openai_client_override(None)
