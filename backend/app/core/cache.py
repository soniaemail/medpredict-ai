"""Redis-backed cache, rate limiter and token deny-list, with an in-process fallback."""

from __future__ import annotations

import json
import threading
import time
from typing import Any

from medpredict.config import get_settings


class _MemoryStore:
    def __init__(self) -> None:
        self._d: dict[str, tuple[float, str]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> str | None:
        with self._lock:
            item = self._d.get(key)
            if item and item[0] < time.time():
                self._d.pop(key, None)
                return None
            return item[1] if item else None

    def set(self, key: str, value: str, ex: int) -> None:
        with self._lock:
            self._d[key] = (time.time() + ex, value)

    def incr_window(self, key: str, window: int) -> int:
        with self._lock:
            exp, v = self._d.get(key, (0.0, "0"))
            if exp < time.time():
                exp, v = time.time() + window, "0"
            n = int(v) + 1
            self._d[key] = (exp, str(n))
            return n

    def ping(self) -> bool:
        return True


class _RedisStore:
    def __init__(self, url: str) -> None:
        import redis

        self.r = redis.Redis.from_url(url, decode_responses=True, socket_timeout=2)

    def get(self, key: str) -> str | None:
        return self.r.get(key)

    def set(self, key: str, value: str, ex: int) -> None:
        self.r.set(key, value, ex=ex)

    def incr_window(self, key: str, window: int) -> int:
        pipe = self.r.pipeline()
        pipe.incr(key)
        pipe.expire(key, window, nx=True)
        return int(pipe.execute()[0])

    def ping(self) -> bool:
        return bool(self.r.ping())


_store = None
_store_lock = threading.Lock()


def store():
    global _store
    with _store_lock:
        if _store is None:
            url = get_settings().redis_url
            _store = _RedisStore(url) if url else _MemoryStore()
        return _store


def cache_get(key: str) -> Any | None:
    v = store().get(f"cache:{key}")
    return json.loads(v) if v else None


def cache_set(key: str, value: Any, ttl: int = 300) -> None:
    store().set(f"cache:{key}", json.dumps(value, default=str), ex=ttl)


def rate_limited(key: str, limit: int, window: int) -> bool:
    """Fixed-window limiter. Returns True when the caller exceeded ``limit`` hits per ``window`` s."""
    return store().incr_window(f"rl:{key}", window) > limit


def revoke_jti(jti: str, ttl: int) -> None:
    store().set(f"revoked:{jti}", "1", ex=max(ttl, 1))


def is_revoked(jti: str) -> bool:
    return store().get(f"revoked:{jti}") is not None
