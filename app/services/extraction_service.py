from app.providers.llm.base import LLMExtractorProvider
from app.schemas.extraction import (
    ExtractedFieldRecord,
    FieldSource,
    RawAIExtractionResponse,
)
from app.schemas.processing import OCRResult


async def run_ai_extraction(
    llm_provider: LLMExtractorProvider,
    ocr_result: OCRResult,
    document_id: str,
    document_version_id: str,
    document_category_hint: str,
) -> tuple[RawAIExtractionResponse, list[ExtractedFieldRecord], dict]:
    raw_response, usage = await llm_provider.extract_structured_fields(
        pages=ocr_result.pages,
        document_category_hint=document_category_hint,
    )

    page_count = len(ocr_result.pages)
    normalized_fields: list[ExtractedFieldRecord] = []

    for item in raw_response.fields:
        valid_page = item.page if (item.page and 1 <= item.page <= page_count) else None
        normalized_fields.append(
            ExtractedFieldRecord(
                fieldKey=item.fieldKey,
                fieldLabel=item.fieldLabel,
                section=item.section,
                lineItemIndex=item.lineItemIndex,
                value=item.value,
                confidence=round(float(item.confidence), 4),
                source=FieldSource(
                    documentId=document_id,
                    documentVersionId=document_version_id,
                    page=valid_page,
                    evidenceText=item.evidenceText,
                ),
                reviewStatus="PENDING",
            )
        )

    return raw_response, normalized_fields, usage
