from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Request

from app.core.config import Settings, get_settings
from app.core.security import AuthContext, get_department_scope
from app.db.session import check_database_health
from app.schemas.api import AuthCheckResponse, HealthResponse

router = APIRouter(tags=["System & Auth"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Public service health check",
)
async def health_check(
    settings: Settings = Depends(get_settings),
) -> HealthResponse:
    """Verify API readiness and PostgreSQL connectivity without requiring an API key."""
    db_connected = await check_database_health()
    return HealthResponse(
        status="ok" if db_connected else "degraded",
        app_name=settings.app_name,
        environment=settings.app_env,
        version=settings.app_version,
        database="connected" if db_connected else "unavailable",
        timestamp=datetime.now(timezone.utc),
    )


@router.get(
    "/auth-check",
    response_model=AuthCheckResponse,
    summary="Verify X-Demo-Key authentication and department scope",
)
async def auth_check(
    request: Request,
    auth: AuthContext = Depends(get_department_scope),
    settings: Settings = Depends(get_settings),
) -> AuthCheckResponse:
    """Protected route validating X-Demo-Key and resolving X-Department scope."""
    return AuthCheckResponse(
        authenticated=auth.authenticated,
        department=auth.department,
        allowed_departments=list(auth.allowed_departments),
        admin_required=bool(settings.admin_api_key),
        admin_authorized=auth.admin_authorized,
        request_id=getattr(request.state, "request_id", None),
    )
