import httpx
from app.config import Settings, get_settings
from app.core.errors import AIServiceError
from app.core.security import validate_safe_download_url


async def fetch_authorized_document(
    download_url: str,
    settings: Settings | None = None,
) -> bytes:
    """
    Fetches document bytes strictly from an allowlisted origin with size and timeout limits.
    """
    cfg = settings or get_settings()
    safe_url = validate_safe_download_url(download_url, cfg)

    chunks: list[bytes] = []
    total_bytes = 0

    try:
        async with httpx.AsyncClient(
            timeout=cfg.DOWNLOAD_TIMEOUT_SECONDS,
            follow_redirects=False,
        ) as client:
            async with client.stream("GET", safe_url) as resp:
                if resp.status_code >= 400:
                    raise AIServiceError(
                        status_code=502,
                        code="DOCUMENT_DOWNLOAD_FAILED",
                        message=f"Failed to download document from authorized storage (HTTP {resp.status_code})",
                    )
                async for chunk in resp.aiter_bytes():
                    total_bytes += len(chunk)
                    if total_bytes > cfg.MAX_DOCUMENT_BYTES:
                        raise AIServiceError(
                            status_code=422,
                            code="DOCUMENT_TOO_LARGE",
                            message=f"Downloaded document exceeds max limit of {cfg.MAX_DOCUMENT_BYTES} bytes",
                        )
                    chunks.append(chunk)
    except httpx.TimeoutException as exc:
        raise AIServiceError(504, "DOCUMENT_DOWNLOAD_TIMEOUT", "Document download timed out") from exc
    except httpx.RequestError as exc:
        raise AIServiceError(
            502, "DOCUMENT_DOWNLOAD_FAILED", f"Unable to download document: {exc}"
        ) from exc

    data = b"".join(chunks)
    if not data:
        raise AIServiceError(422, "EMPTY_DOCUMENT", "Downloaded document is empty")
    return data
