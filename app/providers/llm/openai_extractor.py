from typing import Any
from openai import APITimeoutError, AuthenticationError, AsyncOpenAI, OpenAIError
from pydantic import ValidationError
from app.config import Settings, get_settings
from app.core.errors import AIServiceError
from app.prompts.document_extraction import SYSTEM_PROMPT, build_extraction_user_prompt
from app.providers.llm.base import LLMExtractorProvider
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
        return "openai"

    @property
    def model_name(self) -> str:
        return self.settings.OPENAI_MODEL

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
                message="OPENAI_API_KEY is not configured",
            )

        client = AsyncOpenAI(
            api_key=self.settings.OPENAI_API_KEY,
            timeout=self.settings.LLM_TIMEOUT_SECONDS,
            max_retries=2,
        )

        user_prompt = build_extraction_user_prompt(pages, document_category_hint)

        try:
            response = await client.chat.completions.create(
                model=self.settings.OPENAI_MODEL,
                temperature=0,
                response_format={"type": "json_schema", "json_schema": EXTRACTION_JSON_SCHEMA},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
        except APITimeoutError as exc:
            raise AIServiceError(504, "AI_PROVIDER_TIMEOUT", "OpenAI API request timed out") from exc
        except AuthenticationError as exc:
            raise AIServiceError(502, "AI_AUTH_ERROR", "OpenAI API authentication failed") from exc
        except OpenAIError as exc:
            raise AIServiceError(502, "AI_PROVIDER_ERROR", f"OpenAI API error: {exc}") from exc

        raw_content = response.choices[0].message.content or ""
        try:
            parsed = RawAIExtractionResponse.model_validate_json(raw_content)
        except ValidationError as exc:
            raise AIServiceError(
                status_code=502,
                code="INVALID_AI_STRUCTURED_OUTPUT",
                message="AI provider returned output that failed structured schema validation",
                details=exc.errors(),
            ) from exc

        usage_obj = getattr(response, "usage", None)
        usage_metrics = {
            "inputTokens": int(getattr(usage_obj, "prompt_tokens", 0) or 0),
            "outputTokens": int(getattr(usage_obj, "completion_tokens", 0) or 0),
            "estimatedCost": None,
            "currency": None,
            "costKnown": False,
        }

        return parsed, usage_metrics
