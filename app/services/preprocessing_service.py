from io import BytesIO
from PIL import Image, UnidentifiedImageError
from app.core.errors import AIServiceError

SUPPORTED_PROCESSING_EXTENSIONS = {"pdf", "png", "jpg", "jpeg", "webp", "csv"}


def preprocess_document_bytes(
    file_bytes: bytes,
    file_extension: str,
) -> dict:
    """
    Validates file format signatures and inspects basic document properties before OCR.
    """
    ext = file_extension.lower().lstrip(".")
    if ext not in SUPPORTED_PROCESSING_EXTENSIONS:
        raise AIServiceError(
            status_code=422,
            code="UNSUPPORTED_FILE_FORMAT",
            message=f"File extension '.{ext}' is not supported for AI/OCR processing",
        )

    if not file_bytes:
        raise AIServiceError(422, "EMPTY_DOCUMENT", "Document payload is empty")

    if ext == "pdf":
        if not file_bytes.startswith(b"%PDF-"):
            raise AIServiceError(
                422,
                "CORRUPT_DOCUMENT",
                "Invalid PDF header signature",
            )
        return {"format": "pdf", "byteSize": len(file_bytes)}

    if ext in ("png", "jpg", "jpeg", "webp"):
        try:
            with Image.open(BytesIO(file_bytes)) as img:
                img.verify()
            with Image.open(BytesIO(file_bytes)) as img:
                width, height = img.size
                img_format = (img.format or ext).lower()
        except (UnidentifiedImageError, Exception) as exc:
            raise AIServiceError(
                422,
                "CORRUPT_DOCUMENT",
                f"Corrupt or unreadable image document: {exc}",
            ) from exc
        return {
            "format": img_format,
            "byteSize": len(file_bytes),
            "width": width,
            "height": height,
        }

    return {"format": ext, "byteSize": len(file_bytes)}
