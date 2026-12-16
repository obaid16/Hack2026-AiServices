import asyncio
import base64
import binascii
import json
import os
from typing import Any
import httpx
from google.auth.exceptions import GoogleAuthError, RefreshError
from google.auth.transport.requests import Request as GoogleAuthRequest
from google.oauth2 import service_account
from app.config import Settings, get_settings
from app.core.errors import AIServiceError
from app.providers.ocr.base import OCRProvider
from app.schemas.processing import OCRPage, OCRResult


CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"


class GoogleDocumentAIProvider(OCRProvider):
    """
    Google Document AI REST v1 provider with official `google-auth`
    service-account credential loading and automatic OAuth2 token refresh.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._credentials: service_account.Credentials | None = None
        self._token_lock = asyncio.Lock()

    @property
    def name(self) -> str:
        return "google"

    def is_configured(self) -> bool:
        return self.settings.google_ocr_configured

    def _parse_service_account_json(self, raw_value: str) -> dict[str, Any]:
        candidate = raw_value.strip()
        if not candidate.startswith("{"):
            try:
                candidate = base64.b64decode(candidate).decode("utf-8")
            except (binascii.Error, UnicodeDecodeError) as exc:
                raise AIServiceError(
                    503,
                    "OCR_AUTH_NOT_CONFIGURED",
                    "GOOGLE_SERVICE_ACCOUNT_JSON is neither valid JSON nor base64-encoded JSON",
                ) from exc
        try:
            info = json.loads(candidate)
        except json.JSONDecodeError as exc:
            raise AIServiceError(
                503,
                "OCR_AUTH_NOT_CONFIGURED",
                "GOOGLE_SERVICE_ACCOUNT_JSON contains malformed JSON",
            ) from exc
        if not isinstance(info, dict) or not info.get("client_email") or not info.get("private_key"):
            raise AIServiceError(
                503,
                "OCR_AUTH_NOT_CONFIGURED",
                "GOOGLE_SERVICE_ACCOUNT_JSON is missing required service-account fields",
            )
        return info

    def _load_service_account_credentials(self) -> service_account.Credentials | None:
        if self._credentials is not None:
            return self._credentials

        raw_json = self.settings.GOOGLE_SERVICE_ACCOUNT_JSON.strip()
        creds_path = self.settings.GOOGLE_APPLICATION_CREDENTIALS.strip()

        if raw_json:
            info = self._parse_service_account_json(raw_json)
            try:
                self._credentials = service_account.Credentials.from_service_account_info(
                    info, scopes=[CLOUD_PLATFORM_SCOPE]
                )
            except (ValueError, GoogleAuthError) as exc:
                raise AIServiceError(
                    503,
                    "OCR_AUTH_NOT_CONFIGURED",
                    "Invalid Google service-account credentials payload",
                ) from exc
            return self._credentials

        if creds_path:
            if not os.path.isfile(creds_path):
                raise AIServiceError(
                    503,
                    "OCR_AUTH_NOT_CONFIGURED",
                    "GOOGLE_APPLICATION_CREDENTIALS file does not exist on server",
                )
            try:
                self._credentials = service_account.Credentials.from_service_account_file(
                    creds_path, scopes=[CLOUD_PLATFORM_SCOPE]
                )
            except (OSError, ValueError, GoogleAuthError) as exc:
                raise AIServiceError(
                    503,
                    "OCR_AUTH_NOT_CONFIGURED",
                    "Failed to load Google service-account credential file",
                ) from exc
            return self._credentials

        return None

    async def get_access_token(self, force_refresh: bool = False) -> str:
        """
        Obtains a valid Google OAuth2 bearer token using service-account credentials
        with automatic expiration check and thread-safe refresh. Falls back to static
        GOOGLE_DOCUMENT_AI_ACCESS_TOKEN only if no service-account JSON/file is set.
        """
        async with self._token_lock:
            creds = self._load_service_account_credentials()
            if creds is not None:
                needs_refresh = force_refresh or not creds.token or not creds.valid or bool(creds.expired)
                if needs_refresh:
                    try:
                        await asyncio.to_thread(creds.refresh, GoogleAuthRequest())
                    except (RefreshError, GoogleAuthError) as exc:
                        raise AIServiceError(
                            502,
                            "OCR_AUTH_ERROR",
                            "Failed refreshing Google Document AI access token",
                        ) from exc
                if not creds.token:
                    raise AIServiceError(
                        502,
                        "OCR_AUTH_ERROR",
                        "Google service-account refresh returned an empty access token",
                    )
                return str(creds.token)

            static_token = self.settings.GOOGLE_DOCUMENT_AI_ACCESS_TOKEN.strip()
            if static_token:
                return static_token

            raise AIServiceError(
                503,
                "OCR_AUTH_NOT_CONFIGURED",
                "Configure GOOGLE_APPLICATION_CREDENTIALS, GOOGLE_SERVICE_ACCOUNT_JSON, or GOOGLE_DOCUMENT_AI_ACCESS_TOKEN",
            )

    def _extract_segments_text(self, layout: dict[str, Any], full_text: str) -> str:
        segments = layout.get("textAnchor", {}).get("textSegments", [])
        chunks = []
        for seg in segments:
            start = int(seg.get("startIndex", 0))
            end = int(seg.get("endIndex", 0))
            chunks.append(full_text[start:end])
        return "".join(chunks).strip()

    async def analyze_document(
        self,
        file_bytes: bytes,
        mime_type: str,
        file_extension: str,
        max_pages: int = 50,
    ) -> OCRResult:
        if not self.is_configured():
            raise AIServiceError(
                503,
                "OCR_PROVIDER_NOT_CONFIGURED",
                "Google Document AI project, processor, or credentials are not configured",
            )

        loc = self.settings.GOOGLE_DOCUMENT_AI_LOCATION
        project = self.settings.GOOGLE_DOCUMENT_AI_PROJECT_ID
        proc = self.settings.GOOGLE_DOCUMENT_AI_PROCESSOR_ID
        url = (
            f"https://{loc}-documentai.googleapis.com/v1/projects/{project}"
            f"/locations/{loc}/processors/{proc}:process"
        )

        payload = {
            "rawDocument": {
                "content": base64.b64encode(file_bytes).decode("ascii"),
                "mimeType": mime_type or "application/pdf",
            }
        }

        has_service_account = bool(
            self.settings.GOOGLE_SERVICE_ACCOUNT_JSON.strip()
            or self.settings.GOOGLE_APPLICATION_CREDENTIALS.strip()
        )

        token = await self.get_access_token(force_refresh=False)

        try:
            async with httpx.AsyncClient(timeout=self.settings.OCR_TIMEOUT_SECONDS) as client:
                resp = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {token}"},
                    json=payload,
                )
                if resp.status_code == 401 and has_service_account:
                    # Token may have just been revoked or expired; refresh once and retry
                    token = await self.get_access_token(force_refresh=True)
                    resp = await client.post(
                        url,
                        headers={"Authorization": f"Bearer {token}"},
                        json=payload,
                    )

                if resp.status_code in (401, 403):
                    raise AIServiceError(502, "OCR_AUTH_ERROR", "Google Document AI authentication failed")
                if resp.status_code >= 400:
                    raise AIServiceError(
                        502,
                        "OCR_PROVIDER_ERROR",
                        f"Google Document AI failed (HTTP {resp.status_code})",
                    )
                body = resp.json()
        except httpx.TimeoutException as exc:
            raise AIServiceError(504, "OCR_PROVIDER_TIMEOUT", "Google Document AI timed out") from exc
        except httpx.RequestError as exc:
            raise AIServiceError(
                503,
                "OCR_PROVIDER_UNAVAILABLE",
                f"Unable to reach Google Document AI: {exc}",
            ) from exc

        return self._normalize_result(body.get("document", {}), max_pages=max_pages)

    def _normalize_result(self, doc: dict[str, Any], max_pages: int) -> OCRResult:
        full_text = (doc.get("text") or "").strip()
        if not full_text:
            raise AIServiceError(422, "EMPTY_OCR_OUTPUT", "Google Document AI returned empty text")

        raw_pages = doc.get("pages", [])
        if len(raw_pages) > max_pages:
            raise AIServiceError(
                422,
                "PAGE_LIMIT_EXCEEDED",
                f"Document has {len(raw_pages)} pages, exceeding limit {max_pages}",
            )

        pages: list[OCRPage] = []
        all_tables: list[dict[str, Any]] = []

        for idx, p in enumerate(raw_pages, start=1):
            page_text = self._extract_segments_text(p.get("layout", {}), full_text)
            if not page_text and len(raw_pages) == 1:
                page_text = full_text

            page_tables: list[dict[str, Any]] = []
            for tbl in p.get("tables", []):
                rows: list[list[str]] = []
                for section_key in ("headerRows", "bodyRows"):
                    for row in tbl.get(section_key, []):
                        cells_text = [
                            self._extract_segments_text(cell.get("layout", {}), full_text)
                            for cell in row.get("cells", [])
                        ]
                        if cells_text:
                            rows.append(cells_text)
                if rows:
                    tbl_obj = {"pageNumber": idx, "rows": rows}
                    page_tables.append(tbl_obj)
                    all_tables.append(tbl_obj)

            pages.append(OCRPage(pageNumber=idx, text=page_text, tables=page_tables))

        if not pages:
            pages = [OCRPage(pageNumber=1, text=full_text, tables=[])]

        return OCRResult(
            provider=self.name,
            fullText=full_text,
            pages=pages,
            tables=all_tables,
            metadata={"pageCount": len(pages), "isRealCloudOcr": True},
        )
