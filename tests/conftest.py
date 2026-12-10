"""Test environment setup: provide a JWT secret before any module import,
since auth.py fails fast when JWT_SECRET is unset (security hardening)."""
import os

os.environ.setdefault("JWT_SECRET", "test-secret-" + "0" * 52)
