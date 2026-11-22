"""
Security, Authentication, Upload Validation & Path Traversal Protection (`backend/app/api/security.py`).
"""

import base64
import hashlib
import hmac
import os
from pathlib import Path
import re
import secrets
import time
from typing import Optional
from urllib.parse import urlparse
import uuid

from fastapi import HTTPException, Request, status

from backend.app.config import settings

# Container file magic-byte signatures for supported video formats
VIDEO_MAGIC_SIGNATURES = {
    ".mp4": [b"ftyp"],  # ISO Base Media File Format (offset 4)
    ".mov": [b"ftyp", b"moov", b"mdat", b"wide", b"free"],
    ".avi": [b"RIFF"],  # RIFF....AVI
    ".mkv": [b"\x1a\x45\xdf\xa3"],  # EBML Matroska header
}

# Sensitive extensions blocked from ever being served through static/asset endpoints
FORBIDDEN_ASSET_SUFFIXES = {
    ".db",
    ".sqlite",
    ".sqlite3",
    ".db-wal",
    ".db-shm",
    ".wal",
    ".shm",
    ".env",
    ".pem",
    ".key",
    ".pth",
    ".pt",
    ".py",
}

SESSION_COOKIE_NAME = "ve_session"
CSRF_COOKIE_NAME = "ve_csrf"
SESSION_TTL_SECONDS = 12 * 3600


def generate_csrf_token() -> str:
    return secrets.token_urlsafe(24)


def _validate_cookie_csrf_and_origin(request: Request) -> None:
    """
    For cookie-authenticated mutating requests (`POST`, `PATCH`, `PUT`, `DELETE`),
    verify both the double-submit `X-CSRF-Token` against `ve_csrf` cookie (if `ve_csrf` cookie
    was issued) and that any `Origin` header matches configured CORS/request host.
    """
    if request.method.upper() in ("GET", "HEAD", "OPTIONS"):
        return

    origin = request.headers.get("Origin")
    if origin:
        fwd_proto = (request.headers.get("X-Forwarded-Proto") or request.url.scheme).split(",")[0].strip()
        fwd_host = (request.headers.get("X-Forwarded-Host") or request.headers.get("Host") or request.url.netloc).split(",")[0].strip()
        req_origin = f"{request.url.scheme}://{request.url.netloc}"
        fwd_origin = f"{fwd_proto}://{fwd_host}" if fwd_host else ""
        allowed = set(settings.cors_allow_origins) | {req_origin}
        if fwd_origin:
            allowed.add(fwd_origin)
        space_host = os.environ.get("SPACE_HOST", "").strip()
        if space_host:
            allowed.add(f"https://{space_host}")
        if origin not in allowed:
            parsed = urlparse(origin)
            host_origin = f"{parsed.scheme}://{parsed.netloc}"
            if host_origin not in allowed:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="CSRF protection: untrusted Origin header on authenticated mutation.",
                )

    csrf_cookie = request.cookies.get(CSRF_COOKIE_NAME)
    if csrf_cookie:
        csrf_header = (request.headers.get("X-CSRF-Token") or "").strip()
        if not csrf_header or not hmac.compare_digest(csrf_header, csrf_cookie):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="CSRF protection: missing or invalid X-CSRF-Token header.",
            )


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from uploaded filenames."""
    base = Path(filename or "upload.mp4").name
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", Path(base).stem)[:80] or "video"
    ext = Path(base).suffix.lower()
    if ext not in settings.allowed_video_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported video extension '{ext}'. Allowed: {settings.allowed_video_extensions}",
        )
    return f"{uuid.uuid4().hex[:12]}_{stem}{ext}"


def validate_video_magic_bytes(header: bytes, ext: str) -> None:
    """
    Validate actual binary container headers (not just filename extension) to reject
    disguised text/executable uploads.
    """
    if len(header) < 12:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is too small or empty to be a valid video container.",
        )

    ext = ext.lower()
    if ext in (".mp4", ".mov"):
        atom = header[4:8]
        if atom not in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid {ext.upper()} container signature in uploaded file content.",
            )
    elif ext == ".avi":
        if not (header[0:4] == b"RIFF" and header[8:12] == b"AVI "):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid AVI RIFF container signature in uploaded file content.",
            )
    elif ext == ".mkv":
        if not header.startswith(b"\x1a\x45\xdf\xa3"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid MKV EBML container signature in uploaded file content.",
            )


def resolve_safe_asset_path(raw_path: str) -> Path:
    """
    Resolve an asset path and enforce strict containment within allowed project storage
    directories (`storage/` or `outputs/`). Rejects directory traversal (`../`), external paths,
    and internal database/checkpoint/credential files.
    """
    if not raw_path:
        raise HTTPException(status_code=404, detail="Asset file path is missing.")

    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = settings.project_root / candidate
    resolved = candidate.resolve()

    allowed_roots = (
        settings.storage_dir.resolve(),
        settings.outputs_dir.resolve(),
    )
    if not any(resolved.is_relative_to(root) for root in allowed_roots):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: asset path lies outside permitted storage directories.",
        )

    lower_name = resolved.name.lower()
    if (
        resolved.suffix.lower() in FORBIDDEN_ASSET_SUFFIXES
        or any(lower_name.endswith(sfx) for sfx in FORBIDDEN_ASSET_SUFFIXES)
        or lower_name.startswith(".env")
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: internal database, checkpoint, or secret files cannot be served.",
        )

    if not resolved.exists() or not resolved.is_file():
        raise HTTPException(status_code=404, detail="Asset file not found on disk.")

    return resolved


def _get_hmac_key() -> bytes:
    secret_src = (settings.session_secret or settings.configured_token or "").strip()
    if not secret_src:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication token is not configured on backend.",
        )
    return hashlib.sha256(f"visionextract-session:{secret_src}".encode("utf-8")).digest()


def sign_session_cookie(operator_label: str) -> str:
    """Create an HMAC-SHA256 signed session token bound to operator label and expiration."""
    clean_label = re.sub(r"[^A-Za-z0-9._-]", "_", (operator_label or "operator").strip())[:64] or "operator"
    exp = int(time.time()) + SESSION_TTL_SECONDS
    payload = f"{clean_label}|{exp}".encode("utf-8")
    payload_b64 = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
    sig = hmac.new(_get_hmac_key(), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload_b64}.{sig}"


def verify_session_cookie(cookie_value: str) -> Optional[str]:
    """Validate an HMAC-SHA256 session cookie and return the operator label if valid and unexpired."""
    if not cookie_value or "." not in cookie_value:
        return None
    try:
        payload_b64, provided_sig = cookie_value.split(".", 1)
        expected_sig = hmac.new(
            _get_hmac_key(), payload_b64.encode("ascii"), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(provided_sig, expected_sig):
            return None
        pad = "=" * ((4 - len(payload_b64) % 4) % 4)
        decoded = base64.urlsafe_b64decode(payload_b64 + pad).decode("utf-8")
        label, exp_str = decoded.rsplit("|", 1)
        if int(exp_str) < int(time.time()):
            return None
        return label
    except Exception:
        return None


def _extract_presented_token(request: Request) -> Optional[str]:
    auth_header = request.headers.get("Authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return (
        request.headers.get("X-API-Token")
        or request.headers.get("X-Reviewer-Token")
    )


def require_api_auth(request: Request) -> str:
    """
    Enforce authentication on mutating endpoints whenever `VISIONEXTRACT_API_AUTH_TOKEN`,
    `VISIONEXTRACT_REVIEW_API_TOKEN`, or `VISIONEXTRACT_PUBLIC_DEPLOYMENT_MODE` is active.
    Supports `Authorization: Bearer <token>`, `X-API-Token`, `X-Reviewer-Token`, or a signed
    `HttpOnly` `ve_session` cookie issued by `POST /api/v1/auth/session`.
    """
    if not settings.auth_is_enforced:
        return "local-dev-unauthenticated"

    configured = settings.configured_token
    if not configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Public deployment security failure: API auth token is not configured.",
        )

    presented = _extract_presented_token(request)
    if presented and hmac.compare_digest(presented.strip(), configured):
        return "token-authenticated"

    session_cookie = request.cookies.get(SESSION_COOKIE_NAME)
    if session_cookie:
        verified_label = verify_session_cookie(session_cookie)
        if verified_label:
            _validate_cookie_csrf_and_origin(request)
            return verified_label

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required: supply valid X-API-Token, Bearer token, or authenticated session.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_review_auth(request: Request) -> str:
    """Backward-compatible alias protecting human-review and catalog-mutation endpoints."""
    return require_api_auth(request)


def require_asset_or_export_auth(request: Request) -> str:
    """Protect downloads (`/exports/*`, `/assets/{id}/file`) when auth + asset protection are active."""
    if not (settings.auth_is_enforced and settings.protect_exports_and_assets):
        return "local-dev-unauthenticated"
    return require_api_auth(request)
