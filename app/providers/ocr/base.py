from abc import ABC, abstractmethod
from typing import Any
from app.schemas.processing import OCRPage, OCRResult


class OCRProvider(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def is_configured(self) -> bool:
        ...

    @abstractmethod
    async def analyze_document(
        self,
        file_bytes: bytes,
        mime_type: str,
        file_extension: str,
        max_pages: int = 50,
    ) -> OCRResult:
        ...

    async def extract_text(
        self, file_bytes: bytes, mime_type: str, file_extension: str, max_pages: int = 50
    ) -> str:
        result = await self.analyze_document(file_bytes, mime_type, file_extension, max_pages)
        return result.fullText

    async def extract_pages(
        self, file_bytes: bytes, mime_type: str, file_extension: str, max_pages: int = 50
    ) -> list[OCRPage]:
        result = await self.analyze_document(file_bytes, mime_type, file_extension, max_pages)
        return result.pages

    async def extract_tables(
        self, file_bytes: bytes, mime_type: str, file_extension: str, max_pages: int = 50
    ) -> list[dict[str, Any]]:
        result = await self.analyze_document(file_bytes, mime_type, file_extension, max_pages)
        return result.tables

    async def extract_metadata(
        self, file_bytes: bytes, mime_type: str, file_extension: str, max_pages: int = 50
    ) -> dict[str, Any]:
        result = await self.analyze_document(file_bytes, mime_type, file_extension, max_pages)
        return result.metadata
