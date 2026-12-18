from functools import lru_cache
from typing import Literal
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    PORT: int = Field(default=8001, ge=1, le=65535)
    APP_ENV: Literal["development", "test", "production"] = "development"
    LOG_LEVEL: str = "INFO"

    INTERNAL_SERVICE_TOKEN: str = ""
    ALLOWED_DOCUMENT_DOWNLOAD_ORIGINS: str = "http://127.0.0.1:5000,http://localhost:5000"

    MAX_DOCUMENT_BYTES: int = Field(default=26_214_400, ge=1024)
    MAX_PAGES_PER_DOCUMENT: int = Field(default=50, ge=1, le=500)
    AI_MAX_CONCURRENCY: int = Field(default=8, ge=1, le=64)
    DOWNLOAD_TIMEOUT_SECONDS: float = Field(default=30.0, gt=0)
    OCR_TIMEOUT_SECONDS: float = Field(default=60.0, gt=0)
    LLM_TIMEOUT_SECONDS: float = Field(default=60.0, gt=0)

    LLM_PROVIDER: Literal["auto", "openai", "gemini"] = "auto"
    OPENAI_ENABLED: bool = True
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-4o-mini"
    GEMINI_ENABLED: bool = True
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.5-flash"
    GEMINI_FALLBACK_MODEL: str = "gemini-2.5-flash-lite"
    MAX_ASSISTANT_CONTEXT_CHARS: int = Field(default=24_000, ge=2000, le=100_000)

    OCR_PROVIDER: Literal["local", "azure", "google"] = "local"

    AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT: str = ""
    AZURE_DOCUMENT_INTELLIGENCE_KEY: str = ""

    GOOGLE_DOCUMENT_AI_PROJECT_ID: str = ""
    GOOGLE_DOCUMENT_AI_LOCATION: str = "us"
    GOOGLE_DOCUMENT_AI_PROCESSOR_ID: str = ""
    GOOGLE_APPLICATION_CREDENTIALS: str = ""
    GOOGLE_SERVICE_ACCOUNT_JSON: str = ""
    GOOGLE_DOCUMENT_AI_ACCESS_TOKEN: str = ""

    @property
    def allowed_download_origins(self) -> list[str]:
        return [
            origin.strip().rstrip("/").lower()
            for origin in self.ALLOWED_DOCUMENT_DOWNLOAD_ORIGINS.split(",")
            if origin.strip()
        ]

    @property
    def openai_only_configured(self) -> bool:
        return bool(self.OPENAI_ENABLED and self.OPENAI_API_KEY.strip())

    @property
    def gemini_configured(self) -> bool:
        return bool(self.GEMINI_ENABLED and self.GEMINI_API_KEY.strip())

    @property
    def active_llm_provider(self) -> Literal["openai", "gemini", "none"]:
        if self.LLM_PROVIDER == "gemini":
            return "gemini" if self.gemini_configured else "none"
        if self.LLM_PROVIDER == "openai":
            return "openai" if self.openai_only_configured else "none"
        if self.openai_only_configured:
            return "openai"
        if self.gemini_configured:
            return "gemini"
        return "none"

    @property
    def active_llm_model(self) -> str:
        if self.active_llm_provider == "gemini":
            return self.GEMINI_MODEL
        return self.OPENAI_MODEL

    @property
    def openai_configured(self) -> bool:
        return self.active_llm_provider != "none"

    @property
    def azure_ocr_configured(self) -> bool:
        return bool(
            self.AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT.strip()
            and self.AZURE_DOCUMENT_INTELLIGENCE_KEY.strip()
        )

    @property
    def google_ocr_configured(self) -> bool:
        return bool(
            self.GOOGLE_DOCUMENT_AI_PROJECT_ID.strip()
            and self.GOOGLE_DOCUMENT_AI_PROCESSOR_ID.strip()
            and (
                self.GOOGLE_DOCUMENT_AI_ACCESS_TOKEN.strip()
                or self.GOOGLE_APPLICATION_CREDENTIALS.strip()
                or self.GOOGLE_SERVICE_ACCOUNT_JSON.strip()
            )
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
