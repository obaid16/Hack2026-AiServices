import hmac
from urllib.parse import urlparse
from fastapi import Header
from app.config import Settings, get_settings
from app.core.errors import AIServiceError


def verify_internal_service_token(
    x_internal_service_token: str | None = Header(default=None, alias="X-Internal-Service-Token"),
) -> str:
    settings: Settings = get_settings()
    expected = settings.INTERNAL_SERVICE_TOKEN.strip()
    if not expected:
        raise AIServiceError(
            status_code=503,
            code="INTERNAL_AUTH_NOT_CONFIGURED",
            message="INTERNAL_SERVICE_TOKEN is not configured on AI microservice",
        )
    if not x_internal_service_token or not hmac.compare_digest(
        x_internal_service_token.strip(), expected
    ):
        raise AIServiceError(
            status_code=401,
            code="INVALID_INTERNAL_SERVICE_TOKEN",
            message="Invalid or missing internal service authentication token",
        )
    return x_internal_service_token


def validate_safe_download_url(raw_url: str, settings: Settings | None = None) -> str:
    """
    Validates that the document download URL is an HTTP(S) URL belonging strictly
    to ALLOWED_DOCUMENT_DOWNLOAD_ORIGINS. Blocks filesystem paths and arbitrary SSRF URLs.
    """
    cfg = settings or get_settings()
    if not raw_url or not isinstance(raw_url, str):
        raise AIServiceError(422, "INVALID_DOWNLOAD_URL", "downloadUrl is required")

    trimmed = raw_url.strip()
    if trimmed.startswith("/") or trimmed.startswith("\\") or ":\\" in trimmed[:4]:
        raise AIServiceError(
            422,
            "FILESYSTEM_PATH_REJECTED",
            "Arbitrary filesystem paths are strictly forbidden",
        )

    parsed = urlparse(trimmed)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise AIServiceError(
            422,
            "UNSUPPORTED_URL_SCHEME",
            "Only http/https download URLs are permitted",
        )

    origin = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
    if origin not in cfg.allowed_download_origins:
        raise AIServiceError(
            403,
            "DOWNLOAD_ORIGIN_NOT_ALLOWED",
            f"Download origin '{origin}' is not in ALLOWED_DOCUMENT_DOWNLOAD_ORIGINS",
        )

    return trimmed
