from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import documents, health, query
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import setup_logging
from app.core.middleware import RequestContextAndTimingMiddleware
from app.core.security import limiter
from app.db.session import engine
from app.services.embeddings import init_vector_service
from app.services.generation import init_generation_service
from app.services.reranking import init_reranker_service

logger = logging.getLogger("nexora.app")


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Manage application startup and graceful shutdown."""
    settings = get_settings()
    logger.info(
        "Starting Nexora API",
        extra={
            "app_name": settings.app_name,
            "environment": settings.app_env,
            "version": settings.app_version,
        },
    )
    vector_service = init_vector_service(settings)
    reranker_service = init_reranker_service(settings)
    generation_service = init_generation_service(settings)

    application.state.vector_service = vector_service
    application.state.reranker_service = reranker_service
    application.state.generation_service = generation_service

    await vector_service.startup()
    await reranker_service.startup()
    try:
        yield
    finally:
        await generation_service.shutdown()
        await reranker_service.shutdown()
        await vector_service.shutdown()
        await engine.dispose()
        logger.info("Nexora API shutdown complete")


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    settings = get_settings()

    setup_logging(
        settings.log_level,
        secrets_to_redact=(
            settings.demo_api_key.get_secret_value() if settings.demo_api_key else None,
            settings.admin_api_key.get_secret_value() if settings.admin_api_key else None,
            settings.openrouter_api_key.get_secret_value()
            if settings.openrouter_api_key
            else None,
            settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None,
        ),
    )

    application = FastAPI(
        title=f"{settings.app_name} Enterprise RAG API",
        version=settings.app_version,
        description="Enterprise Retrieval-Augmented Generation platform.",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    application.state.limiter = limiter
    register_exception_handlers(application)

    application.add_middleware(RequestContextAndTimingMiddleware)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Demo-Key", "X-Admin-Key", "X-Department", "X-Request-ID"],
        expose_headers=["X-Process-Time-Ms", "X-Request-ID"],
    )

    application.include_router(health.router)
    application.include_router(documents.router)
    application.include_router(query.router)
    return application


app = create_app()
