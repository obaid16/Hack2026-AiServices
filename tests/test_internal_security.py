from fastapi.testclient import TestClient
from app.config import get_settings
from app.core.security import validate_safe_download_url
from app.core.errors import AIServiceError
from app.main import create_app
import pytest


def test_internal_endpoints_reject_missing_or_invalid_token():
    app = create_app()
    client = TestClient(app)

    # Root / and /health return safe non-secret service metadata
    root_res = client.get("/")
    assert root_res.status_code == 200
    assert root_res.json()["service"] == "exportmate-ai-service"
    assert root_res.json()["status"] == "running"

    conv_health = client.get("/health")
    assert conv_health.status_code == 200
    assert conv_health.json()["service"] == "exportmate-ai-service"

    # /internal/health is diagnostic only and reports auth and OpenAI enablement without leaking secrets
    health = client.get("/internal/health")
    assert health.status_code == 200
    health_json = health.json()
    assert health_json["internalAuthConfigured"] is True
    assert "openaiEnabled" in health_json
    assert "enabled" in health_json["providers"]["llm"]
    assert "INTERNAL_SERVICE_TOKEN" not in str(health_json)
    assert "OPENAI_API_KEY" not in str(health_json)

    # /internal/providers and /internal/process-document require valid token
    r_missing = client.get("/internal/providers")
    assert r_missing.status_code == 401

    r_bad = client.post(
        "/internal/process-document",
        headers={"X-Internal-Service-Token": "wrong-token"},
        json={
            "processingId": "proc-1",
            "companyId": "comp-1",
            "documentId": "doc-1",
            "documentVersionId": "ver-1",
            "mimeType": "application/pdf",
            "fileExtension": "pdf",
            "downloadUrl": "http://127.0.0.1:5000/api/v1/documents/storage/download?token=abc",
        },
    )
    assert r_bad.status_code == 401
    assert r_bad.json()["error"]["code"] == "INVALID_INTERNAL_SERVICE_TOKEN"


def test_download_url_blocks_arbitrary_urls_and_filesystem_paths():
    settings = get_settings()

    with pytest.raises(AIServiceError) as exc_fs:
        validate_safe_download_url("/etc/passwd", settings)
    assert exc_fs.value.code == "FILESYSTEM_PATH_REJECTED"

    with pytest.raises(AIServiceError) as exc_win:
        validate_safe_download_url("C:\\Windows\\System32\\config\\sam", settings)
    assert exc_win.value.code == "FILESYSTEM_PATH_REJECTED"

    with pytest.raises(AIServiceError) as exc_file:
        validate_safe_download_url("file:///etc/passwd", settings)
    assert exc_file.value.code == "UNSUPPORTED_URL_SCHEME"

    with pytest.raises(AIServiceError) as exc_ssrf:
        validate_safe_download_url("http://169.254.169.254/latest/meta-data/", settings)
    assert exc_ssrf.value.code == "DOWNLOAD_ORIGIN_NOT_ALLOWED"

    ok = validate_safe_download_url(
        "http://127.0.0.1:5000/api/v1/documents/storage/download?token=xyz", settings
    )
    assert ok.startswith("http://127.0.0.1:5000/")
