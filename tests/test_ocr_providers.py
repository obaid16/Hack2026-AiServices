import httpx
import pytest
from app.config import Settings
from app.core.errors import AIServiceError
from app.providers.ocr.azure_document_intelligence import AzureDocumentIntelligenceProvider
from app.providers.ocr.local_ocr import LocalDevelopmentOCRProvider
from tests.conftest import make_pdf_bytes


@pytest.mark.asyncio
async def test_local_ocr_extracts_digital_pdf_and_rejects_images_and_empty_pdfs():
    provider = LocalDevelopmentOCRProvider()
    pdf_bytes = make_pdf_bytes(
        ["Purchase Order PO-2026-1001\nBuyer: Rhine GmbH", "Page 2: Total USD 5000.00"]
    )
    result = await provider.analyze_document(pdf_bytes, "application/pdf", "pdf", max_pages=10)
    assert result.provider == "local"
    assert len(result.pages) == 2
    assert "PO-2026-1001" in result.pages[0].text
    assert "5000.00" in result.pages[1].text

    # Image rejected honestly by local provider
    with pytest.raises(AIServiceError) as exc_img:
        await provider.analyze_document(b"\x89PNG\r\n\x1a\n", "image/png", "png")
    assert exc_img.value.code == "OCR_CLOUD_PROVIDER_REQUIRED"

    # Empty / blank PDF rejected
    blank_pdf = make_pdf_bytes([""])
    with pytest.raises(AIServiceError) as exc_empty:
        await provider.analyze_document(blank_pdf, "application/pdf", "pdf")
    assert exc_empty.value.code == "EMPTY_OCR_OUTPUT"

    # Corrupt PDF rejected
    with pytest.raises(AIServiceError) as exc_corrupt:
        await provider.analyze_document(b"%PDF-corrupt-garbage", "application/pdf", "pdf")
    assert exc_corrupt.value.code == "CORRUPT_DOCUMENT"


@pytest.mark.asyncio
async def test_azure_ocr_handles_image_tables_timeouts_and_unavailability(monkeypatch):
    cfg = Settings(
        OCR_PROVIDER="azure",
        AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT="https://example.cognitiveservices.azure.com",
        AZURE_DOCUMENT_INTELLIGENCE_KEY="test-key",
    )
    provider = AzureDocumentIntelligenceProvider(cfg)

    class MockSuccessClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, content=None):
            return httpx.Response(
                202,
                headers={"Operation-Location": "https://example.cognitiveservices.azure.com/ops/123"},
            )

        async def get(self, url, headers=None):
            return httpx.Response(
                200,
                request=httpx.Request("GET", url),
                json={
                    "status": "succeeded",
                    "analyzeResult": {
                        "content": "Invoice INV-99\nTotal $1200",
                        "pages": [
                            {
                                "pageNumber": 1,
                                "lines": [
                                    {"content": "Invoice INV-99"},
                                    {"content": "Total $1200"},
                                ],
                            }
                        ],
                        "tables": [
                            {
                                "rowCount": 1,
                                "columnCount": 2,
                                "boundingRegions": [{"pageNumber": 1}],
                                "cells": [
                                    {"rowIndex": 0, "columnIndex": 0, "content": "Item"},
                                    {"rowIndex": 0, "columnIndex": 1, "content": "$1200"},
                                ],
                            }
                        ],
                    },
                },
            )

    monkeypatch.setattr(httpx, "AsyncClient", MockSuccessClient)
    res = await provider.analyze_document(b"\x89PNG\r\n\x1a\n", "image/png", "png")
    assert res.provider == "azure"
    assert len(res.tables) == 1
    assert "INV-99" in res.fullText

    class MockTimeoutClient(MockSuccessClient):
        async def post(self, *args, **kwargs):
            raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(httpx, "AsyncClient", MockTimeoutClient)
    with pytest.raises(AIServiceError) as exc_to:
        await provider.analyze_document(b"\x89PNG\r\n\x1a\n", "image/png", "png")
    assert exc_to.value.code == "OCR_PROVIDER_TIMEOUT"

    # Missing config -> OCR_PROVIDER_NOT_CONFIGURED
    unconf = AzureDocumentIntelligenceProvider(Settings(OCR_PROVIDER="azure"))
    with pytest.raises(AIServiceError) as exc_unconf:
        await unconf.analyze_document(b"%PDF-1.4", "application/pdf", "pdf")
    assert exc_unconf.value.code == "OCR_PROVIDER_NOT_CONFIGURED"


def _ephemeral_sa_json_str() -> str:
    import json
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")

    return json.dumps(
        {
            "type": "service_account",
            "project_id": "exportmate-test-proj",
            "private_key_id": "test-key-id",
            "private_key": pem,
            "client_email": "ocr-worker@exportmate-test-proj.iam.gserviceaccount.com",
            "client_id": "1234567890",
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
        }
    )


@pytest.mark.asyncio
async def test_google_ocr_service_account_token_expiry_and_401_refresh(monkeypatch, tmp_path):
    import base64
    from google.auth.exceptions import RefreshError
    from app.providers.ocr.google_documentai import GoogleDocumentAIProvider

    sa_json = _ephemeral_sa_json_str()
    sa_b64 = base64.b64encode(sa_json.encode("utf-8")).decode("ascii")

    cfg = Settings(
        OCR_PROVIDER="google",
        GOOGLE_DOCUMENT_AI_PROJECT_ID="exportmate-test-proj",
        GOOGLE_DOCUMENT_AI_LOCATION="us",
        GOOGLE_DOCUMENT_AI_PROCESSOR_ID="proc-1",
        GOOGLE_SERVICE_ACCOUNT_JSON=sa_b64,
    )
    provider = GoogleDocumentAIProvider(cfg)
    assert provider.is_configured() is True

    # Load real google-auth Credentials object, then simulate OAuth token mint & expiration
    creds = provider._load_service_account_credentials()
    assert creds.service_account_email == "ocr-worker@exportmate-test-proj.iam.gserviceaccount.com"

    refresh_calls = {"count": 0}
    token_state = {"valid": False, "expired": True}

    def fake_refresh(_request):
        refresh_calls["count"] += 1
        creds.token = f"ya29.refreshed-{refresh_calls['count']}"
        token_state["valid"] = True
        token_state["expired"] = False

    monkeypatch.setattr(creds, "refresh", fake_refresh)
    type_cls = type(creds)
    monkeypatch.setattr(type_cls, "valid", property(lambda _self: token_state["valid"]))
    monkeypatch.setattr(type_cls, "expired", property(lambda _self: token_state["expired"]))

    # 1. Initial call acquires fresh token
    t1 = await provider.get_access_token()
    assert t1 == "ya29.refreshed-1"
    assert refresh_calls["count"] == 1

    # 2. Non-expired cached call reuses token without refreshing
    t2 = await provider.get_access_token()
    assert t2 == "ya29.refreshed-1"
    assert refresh_calls["count"] == 1

    # 3. Expired token automatically refreshes
    token_state["expired"] = True
    t3 = await provider.get_access_token()
    assert t3 == "ya29.refreshed-2"
    assert refresh_calls["count"] == 2

    # 4. 401 from Document AI endpoint triggers single forced refresh and retry
    seen_auth_headers = []

    class MockRetry401Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            seen_auth_headers.append(headers["Authorization"])
            if len(seen_auth_headers) == 1:
                return httpx.Response(401, request=httpx.Request("POST", url))
            return httpx.Response(
                200,
                request=httpx.Request("POST", url),
                json={
                    "document": {
                        "text": "PO Number: PO-GOOGLE-77",
                        "pages": [
                            {
                                "layout": {
                                    "textAnchor": {"textSegments": [{"startIndex": 0, "endIndex": 23}]}
                                },
                                "tables": [],
                            }
                        ],
                    }
                },
            )

    monkeypatch.setattr(httpx, "AsyncClient", MockRetry401Client)
    res = await provider.analyze_document(b"%PDF-1.4", "application/pdf", "pdf")
    assert res.provider == "google"
    assert "PO-GOOGLE-77" in res.fullText
    assert seen_auth_headers == ["Bearer ya29.refreshed-2", "Bearer ya29.refreshed-3"]

    # 5. RefreshError produces clear normalized error without exposing secret private keys
    def fail_refresh(_request):
        raise RefreshError("Token endpoint rejected JWT assertion")

    monkeypatch.setattr(creds, "refresh", fail_refresh)
    token_state["expired"] = True
    with pytest.raises(AIServiceError) as exc_ref:
        await provider.get_access_token()
    assert exc_ref.value.code == "OCR_AUTH_ERROR"
    assert "BEGIN PRIVATE KEY" not in exc_ref.value.message

    # 6. File path loading works and missing file fails clearly
    creds_file = tmp_path / "sa.json"
    creds_file.write_text(sa_json, encoding="utf-8")
    file_provider = GoogleDocumentAIProvider(
        Settings(
            OCR_PROVIDER="google",
            GOOGLE_DOCUMENT_AI_PROJECT_ID="p",
            GOOGLE_DOCUMENT_AI_PROCESSOR_ID="pr",
            GOOGLE_APPLICATION_CREDENTIALS=str(creds_file),
        )
    )
    loaded = file_provider._load_service_account_credentials()
    assert loaded.service_account_email == "ocr-worker@exportmate-test-proj.iam.gserviceaccount.com"

    bad_provider = GoogleDocumentAIProvider(
        Settings(
            OCR_PROVIDER="google",
            GOOGLE_DOCUMENT_AI_PROJECT_ID="p",
            GOOGLE_DOCUMENT_AI_PROCESSOR_ID="pr",
            GOOGLE_APPLICATION_CREDENTIALS=str(tmp_path / "missing.json"),
        )
    )
    with pytest.raises(AIServiceError) as exc_missing:
        await bad_provider.get_access_token()
    assert exc_missing.value.code == "OCR_AUTH_NOT_CONFIGURED"
