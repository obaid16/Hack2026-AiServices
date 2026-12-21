import json
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Any, List, Optional
from app.config import get_settings
from app.core.security import verify_internal_service_token
from app.providers.llm.factory import get_llm_provider
from app.providers.ocr.factory import get_ocr_provider
from app.schemas.processing import ProcessDocumentRequest, ProcessDocumentResponse
from app.services.pipeline_service import process_document_pipeline
from app.services.export_intelligence_service import (
    AssistantQueryRequest,
    CsvPlanRequest,
    EmailClassifyRequest,
    HSRecommendRequest,
    SummarizeMarketRequest,
    answer_assistant_query,
    classify_email_content,
    plan_csv_analysis_ai,
    recommend_hs_codes_ai,
    stream_assistant_query,
    summarize_market_intelligence,
)
from app.services.document_analyzer_service import (
    DocumentAnalyzeRequest,
    analyze_documents_ai,
)
from app.services.hs_code_assistant_service import (
    HSSuggestRequest,
    suggest_hs_codes_ai,
)
from app.services.compliance_checker_service import (
    ComplianceCheckRequest,
    check_export_compliance_ai,
)
from app.services.export_insights_service import (
    ExportInsightsRequest,
    generate_export_insights_ai,
)

router = APIRouter(prefix="/internal", tags=["Internal AI"])


@router.get("/health")
async def internal_health():
    settings = get_settings()
    ocr = get_ocr_provider(settings)
    llm = get_llm_provider(settings)
    return {
        "success": True,
        "service": "exportmate-ai-service",
        "environment": settings.APP_ENV,
        "internalAuthConfigured": bool(settings.INTERNAL_SERVICE_TOKEN.strip()),
        "openaiEnabled": settings.openai_only_configured or settings.OPENAI_ENABLED,
        "geminiEnabled": settings.GEMINI_ENABLED,
        "providers": {
            "ocr": {
                "active": ocr.name,
                "configured": ocr.is_configured(),
            },
            "llm": {
                "active": llm.name,
                "enabled": settings.OPENAI_ENABLED or settings.GEMINI_ENABLED,
                "model": llm.model_name,
                "configured": llm.is_configured(),
            },
        },
    }


@router.get("/providers", dependencies=[Depends(verify_internal_service_token)])
async def list_providers():
    settings = get_settings()
    return {
        "success": True,
        "openaiEnabled": settings.OPENAI_ENABLED,
        "geminiEnabled": settings.GEMINI_ENABLED,
        "ocr": {
            "selected": settings.OCR_PROVIDER,
            "local": {"configured": True, "note": "Digital PDF/CSV text only; no scanned OCR"},
            "azure": {"configured": settings.azure_ocr_configured},
            "google": {"configured": settings.google_ocr_configured},
        },
        "llm": {
            "selected": settings.active_llm_provider,
            "enabled": settings.OPENAI_ENABLED or settings.GEMINI_ENABLED,
            "model": settings.active_llm_model,
            "configured": settings.openai_configured,
            "openai": {
                "enabled": settings.OPENAI_ENABLED,
                "model": settings.OPENAI_MODEL,
                "configured": settings.openai_only_configured,
            },
            "gemini": {
                "enabled": settings.GEMINI_ENABLED,
                "model": settings.GEMINI_MODEL,
                "configured": settings.gemini_configured,
            },
        },
    }


@router.post(
    "/process-document",
    response_model=ProcessDocumentResponse,
    dependencies=[Depends(verify_internal_service_token)],
)
async def process_document(payload: ProcessDocumentRequest):
    settings = get_settings()
    return await process_document_pipeline(payload, settings)


class ValidationAssistFinding(BaseModel):
    ruleId: str
    fieldLabel: str
    severity: str
    valueA: Optional[Any] = None
    valueB: Optional[Any] = None
    explanation: str = ""


class ValidationAssistRequest(BaseModel):
    validationProfile: str
    findings: List[ValidationAssistFinding] = Field(default_factory=list)


@router.post(
    "/assist-validation",
    dependencies=[Depends(verify_internal_service_token)],
)
async def assist_validation(payload: ValidationAssistRequest):
    """Non-authoritative explanation helper for cross-document discrepancies."""
    count = len(payload.findings)
    critical = sum(1 for f in payload.findings if f.severity == "CRITICAL")
    return {
        "success": True,
        "isSuggestionOnly": True,
        "summarySuggestion": (
            f"Suggestion only ({payload.validationProfile}): {count} discrepancy finding(s) detected "
            f"({critical} critical). Prioritize resolving critical buyer/currency/quantity mismatches via source updates."
        ),
        "findingSuggestions": [
            {
                "ruleId": f.ruleId,
                "suggestion": f"Inspect source evidence for {f.fieldLabel} and confirm whether amendment or correction is needed.",
                "isSuggestionOnly": True,
            }
            for f in payload.findings[:10]
        ],
    }


@router.post(
    "/recommend-hs-codes",
    dependencies=[Depends(verify_internal_service_token)],
)
async def internal_recommend_hs_codes(payload: HSRecommendRequest):
    return await recommend_hs_codes_ai(payload, get_settings())


@router.post(
    "/summarize-market",
    dependencies=[Depends(verify_internal_service_token)],
)
async def internal_summarize_market(payload: SummarizeMarketRequest):
    return await summarize_market_intelligence(payload, get_settings())


@router.post(
    "/assistant-query",
    dependencies=[Depends(verify_internal_service_token)],
)
async def internal_assistant_query(payload: AssistantQueryRequest):
    return await answer_assistant_query(payload, get_settings())


@router.post(
    "/ai/chat",
    dependencies=[Depends(verify_internal_service_token)],
)
async def internal_ai_chat(payload: AssistantQueryRequest):
    return await answer_assistant_query(payload, get_settings())


@router.post(
    "/ai/chat/stream",
    dependencies=[Depends(verify_internal_service_token)],
)
async def internal_ai_chat_stream(payload: AssistantQueryRequest):
    settings = get_settings()

    async def event_gen():
        async for ev in stream_assistant_query(payload, settings):
            event_name = ev.get("event", "message")
            data_str = json.dumps(ev.get("data", {}))
            yield f"event: {event_name}\ndata: {data_str}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post(
    "/ai/csv/plan",
    dependencies=[Depends(verify_internal_service_token)],
)
async def internal_ai_csv_plan(payload: CsvPlanRequest):
    return await plan_csv_analysis_ai(payload, get_settings())


@router.post(
    "/ai/documents/analyze",
    dependencies=[Depends(verify_internal_service_token)],
)
async def internal_analyze_documents(payload: DocumentAnalyzeRequest):
    return await analyze_documents_ai(payload, get_settings())


@router.post(
    "/ai/hs-code/suggest",
    dependencies=[Depends(verify_internal_service_token)],
)
async def internal_ai_hs_code_suggest(payload: HSSuggestRequest):
    return await suggest_hs_codes_ai(payload, get_settings())


@router.post(
    "/ai/compliance/check",
    dependencies=[Depends(verify_internal_service_token)],
)
async def internal_ai_compliance_check(payload: ComplianceCheckRequest):
    return await check_export_compliance_ai(payload, get_settings())


@router.post(
    "/ai/insights",
    dependencies=[Depends(verify_internal_service_token)],
)
async def internal_ai_insights(payload: ExportInsightsRequest):
    return await generate_export_insights_ai(payload, get_settings())


@router.post(
    "/classify-email",
    dependencies=[Depends(verify_internal_service_token)],
)
async def internal_classify_email(payload: EmailClassifyRequest):
    return await classify_email_content(payload, get_settings())
