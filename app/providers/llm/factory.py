from app.config import Settings, get_settings
from app.providers.llm.base import LLMExtractorProvider
from app.providers.llm.openai_extractor import OpenAIExtractorProvider

_override_llm_provider: LLMExtractorProvider | None = None


def get_llm_provider(settings: Settings | None = None) -> LLMExtractorProvider:
    if _override_llm_provider is not None:
        return _override_llm_provider
    return OpenAIExtractorProvider(settings or get_settings())


def set_llm_provider_override(provider: LLMExtractorProvider | None) -> None:
    global _override_llm_provider
    _override_llm_provider = provider
