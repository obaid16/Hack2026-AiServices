from app.config import Settings, get_settings
from app.providers.ocr.azure_document_intelligence import AzureDocumentIntelligenceProvider
from app.providers.ocr.base import OCRProvider
from app.providers.ocr.google_documentai import GoogleDocumentAIProvider
from app.providers.ocr.local_ocr import LocalDevelopmentOCRProvider

_override_ocr_provider: OCRProvider | None = None


def get_ocr_provider(settings: Settings | None = None) -> OCRProvider:
    if _override_ocr_provider is not None:
        return _override_ocr_provider

    cfg = settings or get_settings()
    if cfg.OCR_PROVIDER == "azure":
        return AzureDocumentIntelligenceProvider(cfg)
    if cfg.OCR_PROVIDER == "google":
        return GoogleDocumentAIProvider(cfg)
    return LocalDevelopmentOCRProvider()


def set_ocr_provider_override(provider: OCRProvider | None) -> None:
    global _override_ocr_provider
    _override_ocr_provider = provider
