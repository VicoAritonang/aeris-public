"""API dependencies: app context, auth, error mapping (docs/11)."""

from __future__ import annotations

from fastapi import Depends, HTTPException, Request
from fastapi.responses import JSONResponse

from aeris.core.types import AerisError, ErrorCode
from aeris.services.context import AppContext, ProjectCtx, get_app

STATUS = {
    ErrorCode.UNKNOWN_ID: 404, ErrorCode.SCHEMA_INVALID: 422, ErrorCode.UNKNOWN_COLUMN: 422,
    ErrorCode.PARAM_OUT_OF_RANGE: 422, ErrorCode.INCOMPATIBLE_STEP: 422, ErrorCode.TASK_MISMATCH: 422,
    ErrorCode.PHASE_NOT_ALLOWED: 409, ErrorCode.GUARDRAIL_VIOLATION: 409, ErrorCode.TOOL_DISABLED: 403,
    ErrorCode.BUDGET_EXHAUSTED: 409, ErrorCode.CANCELLED: 409, ErrorCode.TIMEOUT: 504, ErrorCode.OUT_OF_MEMORY: 507,
    ErrorCode.TRAINING_FAILED: 500, ErrorCode.INTERNAL: 500,
}


def app_ctx() -> AppContext:
    return get_app()


def project_ctx(pid: str, app: AppContext = Depends(app_ctx)) -> ProjectCtx:
    return app.project(pid)


async def aeris_error_handler(_request: Request, exc: AerisError) -> JSONResponse:
    return JSONResponse(status_code=STATUS.get(exc.code, 400),
                        content={"error": {"code": exc.code, "message": exc.message, "hint": exc.hint, "details": {}}})


def check_auth(request: Request) -> None:
    app = get_app()
    tok = app.settings.api_token
    host = app.settings.host
    if host in ("127.0.0.1", "localhost", "::1") and tok is None:
        return
    if tok is None:
        raise HTTPException(500, "AERIS_API_TOKEN is required when binding to a non-local host")
    auth = request.headers.get("authorization", "")
    q = request.query_params.get("token")
    if auth != f"Bearer {tok.get_secret_value()}" and q != tok.get_secret_value():
        raise HTTPException(401, "invalid token")
