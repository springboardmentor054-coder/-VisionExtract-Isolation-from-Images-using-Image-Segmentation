"""
Operator Session Authentication Endpoints (`backend/app/api/auth.py`).

Exchanges a server-configured operator token for a signed `HttpOnly` session cookie
and double-submit `ve_csrf` cookie so browser clients never embed privileged tokens
inside source code or Vite environment bundles.
"""

import hmac
from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Request, Response, status
from pydantic import BaseModel, Field

from backend.app.api.security import (
    CSRF_COOKIE_NAME,
    SESSION_COOKIE_NAME,
    SESSION_TTL_SECONDS,
    generate_csrf_token,
    sign_session_cookie,
    verify_session_cookie,
)
from backend.app.config import settings

router = APIRouter(prefix="/api/v1/auth", tags=["Authentication"])


class SessionLoginRequest(BaseModel):
    token: str = Field(..., min_length=1, max_length=512)
    operator_label: str = Field(default="catalog_operator", min_length=1, max_length=64)


@router.get("/status")
def auth_status(request: Request) -> Dict[str, Any]:
    enforced = settings.auth_is_enforced
    cookie_val = request.cookies.get(SESSION_COOKIE_NAME)
    session_operator = verify_session_cookie(cookie_val) if (enforced and cookie_val) else None
    return {
        "auth_enforced": enforced,
        "public_deployment_mode": settings.public_deployment_mode,
        "authenticated": bool(session_operator) if enforced else False,
        "operator_label": session_operator,
        "csrf_required": bool(session_operator),
    }


@router.post("/session")
def create_session(payload: SessionLoginRequest, response: Response) -> Dict[str, Any]:
    configured = settings.configured_token
    if not configured:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Backend token auth is not enabled; session exchange unavailable in unauthenticated local mode.",
        )

    if not hmac.compare_digest(payload.token.strip(), configured):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid operator API token.",
        )

    signed = sign_session_cookie(payload.operator_label)
    csrf_tok = generate_csrf_token()
    use_secure_cookie = (
        settings.public_deployment_mode
        if settings.cookie_secure is None
        else bool(settings.cookie_secure)
    )
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=signed,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=use_secure_cookie,
    )
    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=csrf_tok,
        max_age=SESSION_TTL_SECONDS,
        httponly=False,
        samesite="lax",
        secure=use_secure_cookie,
    )
    return {
        "authenticated": True,
        "operator_label": payload.operator_label,
        "csrf_token": csrf_tok,
        "expires_in_sec": SESSION_TTL_SECONDS,
    }


@router.post("/logout")
def clear_session(response: Response) -> Dict[str, Any]:
    response.delete_cookie(key=SESSION_COOKIE_NAME, samesite="lax")
    response.delete_cookie(key=CSRF_COOKIE_NAME, samesite="lax")
    return {"authenticated": False}
