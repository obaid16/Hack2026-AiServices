from io import BytesIO
import os
import pytest
from reportlab.pdfgen import canvas

os.environ["APP_ENV"] = "test"
os.environ["INTERNAL_SERVICE_TOKEN"] = "test-internal-service-token-secret"
os.environ["ALLOWED_DOCUMENT_DOWNLOAD_ORIGINS"] = "http://127.0.0.1:5000,http://localhost:5000"
os.environ["OCR_PROVIDER"] = "local"
os.environ["OPENAI_API_KEY"] = ""
os.environ["GEMINI_API_KEY"] = ""
os.environ["LLM_PROVIDER"] = "auto"

from app.config import get_settings
from app.providers.llm.factory import set_llm_provider_override
from app.providers.ocr.factory import set_ocr_provider_override


def make_pdf_bytes(pages_text: list[str]) -> bytes:
    buf = BytesIO()
    c = canvas.Canvas(buf)
    for text in pages_text:
        y = 750
        for line in text.splitlines():
            c.drawString(50, y, line)
            y -= 18
        c.showPage()
    c.save()
    return buf.getvalue()


@pytest.fixture(autouse=True)
def reset_factories():
    get_settings.cache_clear()
    yield
    set_ocr_provider_override(None)
    set_llm_provider_override(None)
    get_settings.cache_clear()
