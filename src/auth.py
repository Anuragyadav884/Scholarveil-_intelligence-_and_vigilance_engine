"""
Role-based JWT auth for the exam platform. Three roles:

  student -- takes the exam: registers their reference face and submits
             webcam frames for their *own* session only.
  teacher -- reviews results: read-only access to any session's
             summary and report.
  proctor -- invigilates: full access (register/analyze/view any session).

A user authenticates once to get a token carrying their role, then must
present it (Authorization: Bearer <token>). Uses a shared-secret HS256
scheme suitable for a single-service deployment; swap for RS256 + a
shared JWKS endpoint if this needs to be verified by other services.
"""
import os
import time
import functools
import jwt
from flask import request, jsonify, g

SECRET_KEY = os.environ.get("JWT_SECRET", "dev-secret-change-me-0123456789abcdef")
TOKEN_TTL_SECONDS = 3600

ROLES = ("student", "teacher", "proctor")


def issue_token(user_id: str, role: str = "proctor") -> str:
    payload = {
        "sub": user_id,
        "role": role,
        "iat": int(time.time()),
        "exp": int(time.time()) + TOKEN_TTL_SECONDS,
    }
    return jwt.encode(payload, SECRET_KEY, algorithm="HS256")


def _extract_token() -> str | None:
    header = request.headers.get("Authorization", "")
    if header.startswith("Bearer "):
        return header.split(" ", 1)[1]
    return None


def require_auth(fn):
    """Require a valid token of any role. Decoded claims are stored on
    flask.g.auth (g.auth["sub"], g.auth["role"]) for the handler."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        token = _extract_token()
        if not token:
            return jsonify(error="missing bearer token"), 401
        try:
            payload = jwt.decode(token, SECRET_KEY, algorithms=["HS256"])
        except jwt.ExpiredSignatureError:
            return jsonify(error="token expired"), 401
        except jwt.InvalidTokenError:
            return jsonify(error="invalid token"), 401
        g.auth = {"sub": payload.get("sub"), "role": payload.get("role", "proctor")}
        return fn(*args, **kwargs)
    return wrapper


def require_roles(*roles):
    """Require a valid token whose role is one of `roles`."""
    def decorator(fn):
        @functools.wraps(fn)
        @require_auth
        def wrapper(*args, **kwargs):
            if g.auth["role"] not in roles:
                return jsonify(error=f"requires role: {' or '.join(roles)}"), 403
            return fn(*args, **kwargs)
        return wrapper
    return decorator
