from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from app.api.routes.internal import internal_health, router as internal_router
from app.config import get_settings
from app.core.errors import AIServiceError
from app.core.logging import configure_logging


def create_app() -> FastAPI:
    settings = get_settings()
    logger = configure_logging(settings.LOG_LEVEL)

    if settings.APP_ENV == "production" and len(settings.INTERNAL_SERVICE_TOKEN.strip()) < 32:
        raise RuntimeError(
            "INTERNAL_SERVICE_TOKEN (>= 32 characters) is required when APP_ENV=production"
        )

    app = FastAPI(
        title="ExportMate AI – Internal AI & OCR Service",
        version="1.0.0",
        docs_url=None if settings.APP_ENV == "production" else "/internal/docs",
        redoc_url=None,
    )

    @app.exception_handler(AIServiceError)
    async def handle_ai_service_error(_request: Request, exc: AIServiceError):
        logger.warning("AIServiceError [%s]: %s", exc.code, exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "success": False,
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "details": exc.details,
                },
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception):
        logger.exception("Unhandled error in AI service: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": {
                    "code": "AI_INTERNAL_ERROR",
                    "message": "An unexpected internal error occurred in the AI service",
                },
            },
        )

    @app.get("/")
    async def root_status():
        return {
            "success": True,
            "service": "exportmate-ai-service",
            "status": "running",
            "environment": settings.APP_ENV,
            "healthEndpoint": "/internal/health",
        }

    @app.get("/health")
    async def convenience_health():
        return await internal_health()

    app.include_router(internal_router)
    return app


app = create_app()
