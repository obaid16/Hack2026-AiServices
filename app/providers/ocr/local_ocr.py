from io import BytesIO
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from app.core.errors import AIServiceError
from app.providers.ocr.base import OCRProvider
from app.schemas.processing import OCRPage, OCRResult


class LocalDevelopmentOCRProvider(OCRProvider):
    """
    Controlled development/testing provider.
    Extracts embedded digital text from text-based PDFs and CSV files.
    Explicitly refuses to fake OCR on images or scanned/image-only PDFs.
    """

    @property
    def name(self) -> str:
        return "local"

    def is_configured(self) -> bool:
        return True

    async def analyze_document(
        self,
        file_bytes: bytes,
        mime_type: str,
        file_extension: str,
        max_pages: int = 50,
    ) -> OCRResult:
        ext = file_extension.lower().lstrip(".")

        if ext in ("jpg", "jpeg", "png", "webp"):
            raise AIServiceError(
                status_code=422,
                code="OCR_CLOUD_PROVIDER_REQUIRED",
                message=(
                    f"Local development OCR provider cannot perform OCR on '{ext}' images. "
                    "Configure OCR_PROVIDER=azure or google for image OCR."
                ),
            )

        if ext == "csv":
            try:
                text = file_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise AIServiceError(422, "CORRUPT_DOCUMENT", "Invalid UTF-8 CSV content") from exc
            if not text.strip():
                raise AIServiceError(422, "EMPTY_OCR_OUTPUT", "Uploaded CSV contains no readable text")
            pages = [OCRPage(pageNumber=1, text=text, tables=[])]
            return OCRResult(
                provider=self.name,
                fullText=text,
                pages=pages,
                tables=[],
                metadata={"pageCount": 1, "mode": "digital_text_csv"},
            )

        if ext != "pdf":
            raise AIServiceError(
                status_code=422,
                code="UNSUPPORTED_LOCAL_OCR_FORMAT",
                message=(
                    f"Local development OCR provider only supports digital PDF and CSV files (got '.{ext}'). "
                    "Configure Azure Document Intelligence or Google Document AI for broader format support."
                ),
            )

        try:
            reader = PdfReader(BytesIO(file_bytes))
        except (PdfReadError, Exception) as exc:
            raise AIServiceError(
                status_code=422,
                code="CORRUPT_DOCUMENT",
                message="Unable to parse PDF file structure",
            ) from exc

        total_pages = len(reader.pages)
        if total_pages == 0:
            raise AIServiceError(422, "EMPTY_OCR_OUTPUT", "PDF contains zero pages")

        if total_pages > max_pages:
            raise AIServiceError(
                status_code=422,
                code="PAGE_LIMIT_EXCEEDED",
                message=f"Document has {total_pages} pages, exceeding max allowed limit of {max_pages}",
            )

        pages: list[OCRPage] = []
        combined_chunks: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            pages.append(OCRPage(pageNumber=idx, text=page_text, tables=[]))
            if page_text:
                combined_chunks.append(page_text)

        full_text = "\n\n".join(combined_chunks).strip()
        if not full_text:
            raise AIServiceError(
                status_code=422,
                code="EMPTY_OCR_OUTPUT",
                message=(
                    "No embedded digital text found in PDF. If this is a scanned PDF, "
                    "configure a cloud OCR provider (azure or google)."
                ),
            )

        return OCRResult(
            provider=self.name,
            fullText=full_text,
            pages=pages,
            tables=[],
            metadata={
                "pageCount": total_pages,
                "mode": "digital_pdf_text",
                "isRealCloudOcr": False,
            },
        )
