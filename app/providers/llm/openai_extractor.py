from typing import Any
from pydantic import ValidationError
from app.config import Settings, get_settings
from app.core.errors import AIServiceError
from app.prompts.document_extraction import SYSTEM_PROMPT, build_extraction_user_prompt
from app.providers.llm.base import LLMExtractorProvider
from app.providers.llm.openai_client import _strip_markdown_code_fences, get_openai_client
from app.schemas.extraction import RawAIExtractionResponse
from app.schemas.processing import OCRPage

EXTRACTION_JSON_SCHEMA = {
    "name": "export_document_extraction",
    "strict": False,
    "schema": {
        "type": "object",
        "properties": {
            "detectedDocumentType": {
                "type": "string",
                "enum": [
                    "PURCHASE_ORDER",
                    "COMMERCIAL_INVOICE",
                    "PACKING_LIST",
                    "PROFORMA_INVOICE",
                    "CERTIFICATE_OF_ORIGIN",
                    "UNKNOWN",
                ],
            },
            "fields": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "fieldKey": {"type": "string"},
                        "fieldLabel": {"type": "string"},
                        "section": {
                            "type": "string",
                            "enum": ["header", "lineItem", "totals", "parties", "logistics"],
                        },
                        "lineItemIndex": {"type": ["integer", "null"]},
                        "value": {},
                        "confidence": {"type": "number"},
                        "page": {"type": ["integer", "null"]},
                        "evidenceText": {"type": ["string", "null"]},
                    },
                    "required": ["fieldKey", "fieldLabel", "section", "value", "confidence"],
                },
            },
            "warnings": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["detectedDocumentType", "fields", "warnings"],
    },
}


class OpenAIExtractorProvider(LLMExtractorProvider):
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @property
    def name(self) -> str:
        active = self.settings.active_llm_provider
        return active if active != "none" else "openai"

    @property
    def model_name(self) -> str:
        return self.settings.active_llm_model

    def is_configured(self) -> bool:
        return self.settings.openai_configured

    async def extract_structured_fields(
        self,
        pages: list[OCRPage],
        document_category_hint: str,
    ) -> tuple[RawAIExtractionResponse, dict[str, Any]]:
        if not self.is_configured():
            raise AIServiceError(
                status_code=503,
                code="AI_PROVIDER_NOT_CONFIGURED",
                message="AI LLM provider is not configured (set OPENAI_API_KEY or GEMINI_API_KEY)",
            )

        user_prompt = build_extraction_user_prompt(pages, document_category_hint)
        client = get_openai_client(self.settings)

        result = await client.create_response(
            instructions=SYSTEM_PROMPT,
            user_input=user_prompt,
            temperature=0,
            text_format={
                "type": "json_schema",
                "name": EXTRACTION_JSON_SCHEMA["name"],
                "schema": EXTRACTION_JSON_SCHEMA["schema"],
                "strict": EXTRACTION_JSON_SCHEMA["strict"],
            },
        )

        try:
            parsed = RawAIExtractionResponse.model_validate_json(_strip_markdown_code_fences(result.text or ""))
        except ValidationError as exc:
            raise AIServiceError(
                status_code=502,
                code="INVALID_AI_STRUCTURED_OUTPUT",
                message="AI provider returned output that failed structured schema validation",
                details=exc.errors(),
            ) from exc

        usage_metrics = {
            "inputTokens": result.input_tokens,
            "outputTokens": result.output_tokens,
            "pagesProcessed": len(pages),
            "model": result.model,
            "provider": result.provider or self.name,
        }
        return parsed, usage_metrics
