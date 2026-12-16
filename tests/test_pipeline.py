from fastapi.testclient import TestClient
import pytest
from app.main import create_app
from app.providers.llm.base import LLMExtractorProvider
from app.providers.llm.factory import set_llm_provider_override
from app.schemas.extraction import (
    RawAIExtractedItem,
    RawAIExtractionResponse,
    SupportedDocumentType,
)
from tests.conftest import make_pdf_bytes


class StubStructuredLLM(LLMExtractorProvider):
    @property
    def name(self) -> str:
        return "openai"

    @property
    def model_name(self) -> str:
        return "gpt-4o-mini"

    def is_configured(self) -> bool:
        return True

    async def extract_structured_fields(self, pages, document_category_hint):
        return (
            RawAIExtractionResponse(
                detectedDocumentType=SupportedDocumentType.PURCHASE_ORDER,
                fields=[
                    RawAIExtractedItem(
                        fieldKey="poNumber",
                        fieldLabel="Purchase Order Number",
                        section="header",
                        value="PO-2026-8801",
                        confidence=0.97,
                        page=1,
                        evidenceText="PO Number: PO-2026-8801",
                    ),
                    RawAIExtractedItem(
                        fieldKey="buyerName",
                        fieldLabel="Buyer Name",
                        section="parties",
                        value="Rhine Imports GmbH",
                        confidence=0.94,
                        page=1,
                        evidenceText="Buyer: Rhine Imports GmbH",
                    ),
                    RawAIExtractedItem(
                        fieldKey="currency",
                        fieldLabel="Currency",
                        section="totals",
                        value="USD",
                        confidence=0.98,
                        page=2,
                        evidenceText="Total: USD 2500.00",
                    ),
                    RawAIExtractedItem(
                        fieldKey="totalAmount",
                        fieldLabel="Total Amount",
                        section="totals",
                        value=2500.0,
                        confidence=0.96,
                        page=2,
                        evidenceText="Total: USD 2500.00",
                    ),
                ],
                warnings=[],
            ),
            {
                "inputTokens": 320,
                "outputTokens": 110,
                "estimatedCost": None,
                "currency": None,
                "costKnown": False,
            },
        )


def test_end_to_end_internal_pipeline_with_local_ocr_and_mocked_llm(monkeypatch):
    pdf_bytes = make_pdf_bytes(
        [
            "PURCHASE ORDER\nPO Number: PO-2026-8801\nBuyer: Rhine Imports GmbH",
            "Total: USD 2500.00",
        ]
    )

    async def fake_fetch(download_url, settings=None):
        assert download_url.startswith("http://127.0.0.1:5000/")
        return pdf_bytes

    monkeypatch.setattr("app.services.pipeline_service.fetch_authorized_document", fake_fetch)
    set_llm_provider_override(StubStructuredLLM())

    app = create_app()
    client = TestClient(app)

    resp = client.post(
        "/internal/process-document",
        headers={"X-Internal-Service-Token": "test-internal-service-token-secret"},
        json={
            "processingId": "proc-123",
            "companyId": "comp-123",
            "documentId": "doc-123",
            "documentVersionId": "ver-123",
            "documentCategory": "PURCHASE_ORDER",
            "mimeType": "application/pdf",
            "fileExtension": "pdf",
            "downloadUrl": "http://127.0.0.1:5000/api/v1/documents/storage/download?token=signed",
        },
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["detectedDocumentType"] == "PURCHASE_ORDER"
    assert body["ocrProvider"] == "local"
    assert body["ocrSummary"]["pageCount"] == 2
    assert len(body["extractedFields"]) == 4
    assert body["extractedFields"][0]["source"]["page"] == 1
    assert body["extractedFields"][2]["source"]["page"] == 2
    assert body["extractedFields"][0]["reviewStatus"] == "PENDING"
    assert body["usage"]["inputTokens"] == 320
    assert body["usage"]["outputTokens"] == 110
    assert body["usage"]["costKnown"] is False
    # sellerName and lineItems are absent from stub output -> detected as missing
    missing_keys = {m["fieldKey"] for m in body["missingFields"]}
    assert "sellerName" in missing_keys
    assert "lineItems" in missing_keys
