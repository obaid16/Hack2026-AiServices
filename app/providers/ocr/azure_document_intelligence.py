import asyncio
from typing import Any
import httpx
from app.config import Settings, get_settings
from app.core.errors import AIServiceError
from app.providers.ocr.base import OCRProvider
from app.schemas.processing import OCRPage, OCRResult


class AzureDocumentIntelligenceProvider(OCRProvider):
    """
    Azure AI Document Intelligence (prebuilt-layout) REST provider.
    Supports PDFs and images with page-level text, tables, retry handling, and timeouts.
    """

    API_VERSION = "2024-11-30"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @property
    def name(self) -> str:
        return "azure"

    def is_configured(self) -> bool:
        return self.settings.azure_ocr_configured

    async def analyze_document(
        self,
        file_bytes: bytes,
        mime_type: str,
        file_extension: str,
        max_pages: int = 50,
    ) -> OCRResult:
        if not self.is_configured():
            raise AIServiceError(
                status_code=503,
                code="OCR_PROVIDER_NOT_CONFIGURED",
                message="Azure Document Intelligence endpoint or key is not configured",
            )

        endpoint = self.settings.AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT.rstrip("/")
        analyze_url = (
            f"{endpoint}/documentintelligence/documentModels/prebuilt-layout:analyze"
            f"?api-version={self.API_VERSION}"
        )
        headers = {
            "Ocp-Apim-Subscription-Key": self.settings.AZURE_DOCUMENT_INTELLIGENCE_KEY,
            "Content-Type": mime_type or "application/octet-stream",
        }

        try:
            async with httpx.AsyncClient(timeout=self.settings.OCR_TIMEOUT_SECONDS) as client:
                submit_resp = await client.post(analyze_url, headers=headers, content=file_bytes)
                if submit_resp.status_code in (401, 403):
                    raise AIServiceError(
                        502,
                        "OCR_AUTH_ERROR",
                        "Azure Document Intelligence authentication failed",
                    )
                if submit_resp.status_code >= 400:
                    raise AIServiceError(
                        502,
                        "OCR_PROVIDER_ERROR",
                        f"Azure Document Intelligence rejected document (HTTP {submit_resp.status_code})",
                    )

                operation_url = submit_resp.headers.get("Operation-Location")
                if not operation_url:
                    raise AIServiceError(
                        502,
                        "OCR_PROVIDER_ERROR",
                        "Azure Document Intelligence did not return an Operation-Location header",
                    )

                result_json = await self._poll_operation(client, operation_url)
        except httpx.TimeoutException as exc:
            raise AIServiceError(
                504,
                "OCR_PROVIDER_TIMEOUT",
                "Azure Document Intelligence request timed out",
            ) from exc
        except httpx.RequestError as exc:
            raise AIServiceError(
                503,
                "OCR_PROVIDER_UNAVAILABLE",
                f"Unable to reach Azure Document Intelligence: {exc}",
            ) from exc

        return self._normalize_result(result_json, max_pages=max_pages)

    async def _poll_operation(
        self, client: httpx.AsyncClient, operation_url: str
    ) -> dict[str, Any]:
        headers = {"Ocp-Apim-Subscription-Key": self.settings.AZURE_DOCUMENT_INTELLIGENCE_KEY}
        max_polls = 30
        for attempt in range(max_polls):
            poll_resp = await client.get(operation_url, headers=headers)
            if poll_resp.status_code in (401, 403):
                raise AIServiceError(502, "OCR_AUTH_ERROR", "Azure OCR polling unauthorized")
            if poll_resp.status_code == 429 or poll_resp.status_code >= 500:
                await asyncio.sleep(min(1.0 * (attempt + 1), 4.0))
                continue
            poll_resp.raise_for_status()
            body = poll_resp.json()
            status = str(body.get("status", "")).lower()
            if status == "succeeded":
                return body.get("analyzeResult", {})
            if status == "failed":
                raise AIServiceError(
                    502,
                    "OCR_PROCESSING_FAILED",
                    body.get("error", {}).get("message", "Azure OCR analysis failed"),
                )
            await asyncio.sleep(1.0)

        raise AIServiceError(504, "OCR_PROVIDER_TIMEOUT", "Azure OCR polling timed out")

    def _normalize_result(self, analyze_result: dict[str, Any], max_pages: int) -> OCRResult:
        raw_pages = analyze_result.get("pages", [])
        if len(raw_pages) > max_pages:
            raise AIServiceError(
                422,
                "PAGE_LIMIT_EXCEEDED",
                f"Document has {len(raw_pages)} pages, exceeding max limit of {max_pages}",
            )

        tables: list[dict[str, Any]] = []
        page_tables: dict[int, list[dict[str, Any]]] = {}
        for tbl in analyze_result.get("tables", []):
            regions = tbl.get("boundingRegions", [])
            page_num = regions[0].get("pageNumber", 1) if regions else 1
            normalized_tbl = {
                "page": page_num,
                "rowCount": tbl.get("rowCount", 0),
                "columnCount": tbl.get("columnCount", 0),
                "cells": [
                    {
                        "rowIndex": c.get("rowIndex"),
                        "columnIndex": c.get("columnIndex"),
                        "content": c.get("content", ""),
                    }
                    for c in tbl.get("cells", [])
                ],
            }
            tables.append(normalized_tbl)
            page_tables.setdefault(page_num, []).append(normalized_tbl)

        pages: list[OCRPage] = []
        for p in raw_pages:
            p_num = int(p.get("pageNumber", len(pages) + 1))
            lines = [line.get("content", "") for line in p.get("lines", []) if line.get("content")]
            page_text = "\n".join(lines).strip()
            pages.append(
                OCRPage(pageNumber=p_num, text=page_text, tables=page_tables.get(p_num, []))
            )

        full_text = (analyze_result.get("content") or "\n\n".join(p.text for p in pages)).strip()
        if not full_text:
            raise AIServiceError(422, "EMPTY_OCR_OUTPUT", "Azure OCR returned empty text")

        return OCRResult(
            provider=self.name,
            fullText=full_text,
            pages=pages,
            tables=tables,
            metadata={
                "pageCount": len(pages),
                "modelId": analyze_result.get("modelId", "prebuilt-layout"),
                "isRealCloudOcr": True,
            },
        )
