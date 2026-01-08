#!/usr/bin/env python3
import time
import threading
from typing import Dict, Optional, Tuple
from dataclasses import dataclass
from collections import defaultdict
from functools import wraps

try:
    from fastapi import Request, HTTPException
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.responses import JSONResponse
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False


@dataclass
class RateLimitConfig:
    requests_per_minute: int = 300
    requests_per_hour: int = 5000
    burst_size: int = 50


class TokenBucket:
    def __init__(self, rate: float, capacity: int):
        self.rate = rate
        self.capacity = capacity
        self.tokens = capacity
        self.last_update = time.time()
        self._lock = threading.Lock()

    def consume(self, tokens: int = 1) -> Tuple[bool, float]:
        with self._lock:
            now = time.time()
            elapsed = now - self.last_update
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
            self.last_update = now

            if self.tokens >= tokens:
                self.tokens -= tokens
                return True, 0

            wait_time = (tokens - self.tokens) / self.rate
            return False, wait_time


class SlidingWindowCounter:
    def __init__(self, window_size: int, max_requests: int):
        self.window_size = window_size
        self.max_requests = max_requests
        self._requests: Dict[str, list] = defaultdict(list)
        self._lock = threading.Lock()

    def is_allowed(self, key: str) -> Tuple[bool, int]:
        with self._lock:
            now = time.time()
            window_start = now - self.window_size

            self._requests[key] = [
                t for t in self._requests[key]
                if t > window_start
            ]

            current_count = len(self._requests[key])

            if current_count < self.max_requests:
                self._requests[key].append(now)
                return True, self.max_requests - current_count - 1

            return False, 0

    def get_remaining(self, key: str) -> int:
        with self._lock:
            now = time.time()
            window_start = now - self.window_size
            current_count = sum(1 for t in self._requests.get(key, []) if t > window_start)
            return max(0, self.max_requests - current_count)


class RateLimiter:
    def __init__(self, config: Optional[RateLimitConfig] = None):
        self.config = config or RateLimitConfig()

        self._minute_limiter = SlidingWindowCounter(60, self.config.requests_per_minute)
        self._hour_limiter = SlidingWindowCounter(3600, self.config.requests_per_hour)

        self._burst_buckets: Dict[str, TokenBucket] = {}
        self._bucket_lock = threading.Lock()

    def _get_burst_bucket(self, key: str) -> TokenBucket:
        with self._bucket_lock:
            if key not in self._burst_buckets:
                rate = self.config.requests_per_minute / 60.0
                self._burst_buckets[key] = TokenBucket(rate, self.config.burst_size)
            return self._burst_buckets[key]

    def check_rate_limit(self, client_id: str) -> Tuple[bool, Dict]:
        burst_bucket = self._get_burst_bucket(client_id)
        burst_allowed, burst_wait = burst_bucket.consume()

        if not burst_allowed:
            return False, {
                "error": "rate_limit_exceeded",
                "type": "burst",
                "retry_after": round(burst_wait, 2),
                "message": "Too many requests in short time"
            }

        minute_allowed, minute_remaining = self._minute_limiter.is_allowed(client_id)
        if not minute_allowed:
            return False, {
                "error": "rate_limit_exceeded",
                "type": "minute",
                "retry_after": 60,
                "remaining": 0,
                "message": "Rate limit exceeded (per minute)"
            }

        hour_allowed, hour_remaining = self._hour_limiter.is_allowed(client_id)
        if not hour_allowed:
            return False, {
                "error": "rate_limit_exceeded",
                "type": "hour",
                "retry_after": 3600,
                "remaining": 0,
                "message": "Rate limit exceeded (per hour)"
            }

        return True, {
            "remaining_minute": minute_remaining,
            "remaining_hour": hour_remaining
        }

    def get_client_stats(self, client_id: str) -> Dict:
        return {
            "minute_remaining": self._minute_limiter.get_remaining(client_id),
            "hour_remaining": self._hour_limiter.get_remaining(client_id),
            "limits": {
                "per_minute": self.config.requests_per_minute,
                "per_hour": self.config.requests_per_hour,
                "burst": self.config.burst_size
            }
        }


rate_limiter = RateLimiter()


if FASTAPI_AVAILABLE:
    class RateLimitMiddleware(BaseHTTPMiddleware):
        def __init__(self, app, limiter: Optional[RateLimiter] = None, exclude_paths: Optional[list] = None):
            super().__init__(app)
            self.limiter = limiter or rate_limiter
            self.exclude_paths = exclude_paths or ["/health", "/docs", "/openapi.json", "/static", "/ui"]

        async def dispatch(self, request: Request, call_next):
            path = request.url.path

            if any(path.startswith(p) for p in self.exclude_paths):
                return await call_next(request)

            client_id = self._get_client_id(request)
            allowed, info = self.limiter.check_rate_limit(client_id)

            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content=info,
                    headers={
                        "Retry-After": str(info.get("retry_after", 60)),
                        "X-RateLimit-Remaining": "0"
                    }
                )

            response = await call_next(request)

            response.headers["X-RateLimit-Remaining-Minute"] = str(info.get("remaining_minute", 0))
            response.headers["X-RateLimit-Remaining-Hour"] = str(info.get("remaining_hour", 0))
            response.headers["X-RateLimit-Limit-Minute"] = str(self.limiter.config.requests_per_minute)

            return response

        def _get_client_id(self, request: Request) -> str:
            forwarded = request.headers.get("X-Forwarded-For")
            if forwarded:
                return forwarded.split(",")[0].strip()

            if request.client:
                return request.client.host

            return "unknown"


def rate_limit(limiter: Optional[RateLimiter] = None):
    _limiter = limiter or rate_limiter

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            client_id = kwargs.get("client_id", "default")
            allowed, info = _limiter.check_rate_limit(client_id)

            if not allowed:
                raise Exception(f"Rate limit exceeded: {info['message']}")

            return func(*args, **kwargs)
        return wrapper
    return decorator
