import asyncio
import hashlib
import time
from app.config import Settings, get_settings
from app.providers.llm.factory import get_llm_provider
from app.providers.ocr.factory import get_ocr_provider
from app.schemas.processing import (
    ProcessDocumentRequest,
    ProcessDocumentResponse,
    UsageMetrics,
)
from app.services.document_fetcher import fetch_authorized_document
from app.services.extraction_service import run_ai_extraction
from app.services.preprocessing_service import preprocess_document_bytes
from app.services.validation_service import validate_extraction_deterministically


_pipeline_semaphore: asyncio.Semaphore | None = None
_semaphore_limit: int = 0


def _get_pipeline_semaphore(limit: int) -> asyncio.Semaphore:
    global _pipeline_semaphore, _semaphore_limit
    if _pipeline_semaphore is None or _semaphore_limit != limit:
        _pipeline_semaphore = asyncio.Semaphore(limit)
        _semaphore_limit = limit
    return _pipeline_semaphore


async def process_document_pipeline(
    payload: ProcessDocumentRequest,
    settings: Settings | None = None,
) -> ProcessDocumentResponse:
    cfg = settings or get_settings()
    semaphore = _get_pipeline_semaphore(cfg.AI_MAX_CONCURRENCY)
    async with semaphore:
        return await _run_pipeline_bounded(payload, cfg)


async def _run_pipeline_bounded(
    payload: ProcessDocumentRequest,
    cfg: Settings,
) -> ProcessDocumentResponse:
    started = time.perf_counter()

    # 1. Fetch document securely from allowlisted origin
    file_bytes = await fetch_authorized_document(payload.downloadUrl, cfg)

    # 2. Preprocess and verify file format signature
    prep_meta = preprocess_document_bytes(file_bytes, payload.fileExtension)

    # 3. OCR extraction
    ocr_provider = get_ocr_provider(cfg)
    ocr_result = await ocr_provider.analyze_document(
        file_bytes=file_bytes,
        mime_type=payload.mimeType,
        file_extension=payload.fileExtension,
        max_pages=payload.maxPages,
    )

    # 4. Structured AI extraction
    llm_provider = get_llm_provider(cfg)
    raw_ai_resp, normalized_fields, llm_usage = await run_ai_extraction(
        llm_provider=llm_provider,
        ocr_result=ocr_result,
        document_id=payload.documentId,
        document_version_id=payload.documentVersionId,
        document_category_hint=payload.documentCategory,
    )

    # 5. Deterministic validation (missing fields, ambiguity, evidence, arithmetic)
    validation_summary = validate_extraction_deterministically(
        detected_type=raw_ai_resp.detectedDocumentType,
        fields=normalized_fields,
        ocr_result=ocr_result,
    )

    combined_warnings = list(dict.fromkeys([*raw_ai_resp.warnings, *validation_summary["warnings"]]))
    duration_ms = int((time.perf_counter() - started) * 1000)

    ocr_text_hash = hashlib.sha256(ocr_result.fullText.encode("utf-8")).hexdigest()

    return ProcessDocumentResponse(
        processingId=payload.processingId,
        documentId=payload.documentId,
        documentVersionId=payload.documentVersionId,
        detectedDocumentType=raw_ai_resp.detectedDocumentType,
        ocrProvider=ocr_provider.name,
        aiProvider=llm_provider.name,
        ocrSummary={
            "pageCount": len(ocr_result.pages),
            "tableCount": len(ocr_result.tables),
            "textLength": len(ocr_result.fullText),
            "textSha256": ocr_text_hash,
            "preprocessing": prep_meta,
            "providerMetadata": ocr_result.metadata,
        },
        extractedFields=normalized_fields,
        rawAiOutput=raw_ai_resp.model_dump(mode="json"),
        confidenceSummary=validation_summary["confidenceSummary"],
        missingFields=validation_summary["missingFields"],
        ambiguousFields=validation_summary["ambiguousFields"],
        lowConfidenceFields=validation_summary["lowConfidenceFields"],
        warnings=combined_warnings,
        validationErrors=validation_summary["validationErrors"],
        usage=UsageMetrics(
            provider=llm_provider.name,
            model=llm_provider.model_name,
            ocrProvider=ocr_provider.name,
            inputTokens=llm_usage.get("inputTokens", 0),
            outputTokens=llm_usage.get("outputTokens", 0),
            pagesProcessed=len(ocr_result.pages),
            processingDurationMs=duration_ms,
            estimatedCost=llm_usage.get("estimatedCost"),
            currency=llm_usage.get("currency"),
            costKnown=llm_usage.get("costKnown", False),
        ),
    )
