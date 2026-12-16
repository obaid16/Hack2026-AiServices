from abc import ABC, abstractmethod
from typing import Any
from app.schemas.extraction import RawAIExtractionResponse
from app.schemas.processing import OCRPage


class LLMExtractorProvider(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        ...

    @abstractmethod
    def is_configured(self) -> bool:
        ...

    @abstractmethod
    async def extract_structured_fields(
        self,
        pages: list[OCRPage],
        document_category_hint: str,
    ) -> tuple[RawAIExtractionResponse, dict[str, Any]]:
        ...
