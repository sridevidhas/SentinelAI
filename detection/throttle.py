"""Minimal brute-force protection for the login form (cache based, no extra deps)."""
from django.conf import settings
from django.core.cache import cache


def _key(username: str, ip: str) -> str:
    return f"login-fail:{username.lower()}:{ip}"


def client_ip(request) -> str:
    return request.META.get("REMOTE_ADDR", "unknown")


def is_locked(username: str, ip: str) -> bool:
    return cache.get(_key(username, ip), 0) >= settings.LOGIN_MAX_ATTEMPTS


def register_failure(username: str, ip: str) -> int:
    key = _key(username, ip)
    attempts = cache.get(key, 0) + 1
    cache.set(key, attempts, settings.LOGIN_LOCKOUT_SECONDS)
    return attempts


def clear(username: str, ip: str) -> None:
    cache.delete(_key(username, ip))
