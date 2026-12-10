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

_PLACEHOLDER_SECRETS = {"", "change-me-in-production", "dev-secret-change-me",
                        "dev-secret-change-me-0123456789abcdef", "your-secret"}
SECRET_KEY = os.environ.get("JWT_SECRET", "")
if SECRET_KEY in _PLACEHOLDER_SECRETS:
    if os.environ.get("SCHOLARVEIL_DEV") == "1":
        # Explicit dev opt-in: random per-process secret (tokens die on restart,
        # but nothing is forgeable from source code).
        import secrets as _secrets
        SECRET_KEY = _secrets.token_hex(32)
    else:
        raise RuntimeError(
            "JWT_SECRET is unset or a known placeholder. Set a strong secret:\n"
            '  export JWT_SECRET="$(python3 -c \'import secrets;print(secrets.token_hex(32))\')"\n'
            "or set SCHOLARVEIL_DEV=1 for a random per-process dev secret."
        )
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
