from typing import Any, Literal
from pydantic import BaseModel, Field
from app.schemas.extraction import ExtractedFieldRecord, SupportedDocumentType


class ProcessDocumentRequest(BaseModel):
    processingId: str = Field(min_length=1, max_length=128)
    companyId: str = Field(min_length=1, max_length=128)
    documentId: str = Field(min_length=1, max_length=128)
    documentVersionId: str = Field(min_length=1, max_length=128)
    documentCategory: str = Field(default="OTHER", max_length=80)
    mimeType: str = Field(min_length=3, max_length=140)
    fileExtension: str = Field(min_length=1, max_length=20)
    downloadUrl: str = Field(min_length=1, max_length=4096)
    maxPages: int = Field(default=50, ge=1, le=500)


class OCRPage(BaseModel):
    pageNumber: int = Field(ge=1)
    text: str
    tables: list[dict[str, Any]] = Field(default_factory=list)


class OCRResult(BaseModel):
    provider: str
    fullText: str
    pages: list[OCRPage]
    tables: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ValidationIssue(BaseModel):
    fieldKey: str
    fieldLabel: str
    severity: Literal["ERROR", "WARNING", "INFO"] = "WARNING"
    reason: str


class UsageMetrics(BaseModel):
    provider: str
    model: str | None = None
    ocrProvider: str
    inputTokens: int = 0
    outputTokens: int = 0
    pagesProcessed: int = 0
    processingDurationMs: int = 0
    estimatedCost: float | None = None
    currency: str | None = None
    costKnown: bool = False


class ProcessDocumentResponse(BaseModel):
    processingId: str
    documentId: str
    documentVersionId: str
    detectedDocumentType: SupportedDocumentType
    ocrProvider: str
    aiProvider: str
    ocrSummary: dict[str, Any]
    extractedFields: list[ExtractedFieldRecord]
    rawAiOutput: dict[str, Any]
    confidenceSummary: dict[str, Any]
    missingFields: list[dict[str, Any]]
    ambiguousFields: list[dict[str, Any]]
    lowConfidenceFields: list[dict[str, Any]]
    warnings: list[str]
    validationErrors: list[dict[str, Any]]
    usage: UsageMetrics
