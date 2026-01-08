#!/usr/bin/env python3
import time
import json
import hashlib
import threading
from typing import Any, Optional, Dict, List, Callable
from dataclasses import dataclass
from collections import OrderedDict
from abc import ABC, abstractmethod

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False


@dataclass
class CacheEntry:
    value: Any
    expires_at: float
    hits: int = 0


class CacheBackend(ABC):
    @abstractmethod
    def get(self, key: str) -> Optional[Any]:
        pass

    @abstractmethod
    def set(self, key: str, value: Any, ttl: int) -> None:
        pass

    @abstractmethod
    def delete(self, key: str) -> None:
        pass

    @abstractmethod
    def clear(self) -> None:
        pass

    @abstractmethod
    def stats(self) -> Dict[str, Any]:
        pass


class InMemoryCache(CacheBackend):
    def __init__(self, max_size: int = 1000):
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._max_size = max_size
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            if key not in self._cache:
                self._misses += 1
                return None

            entry = self._cache[key]
            if time.time() > entry.expires_at:
                del self._cache[key]
                self._misses += 1
                return None

            entry.hits += 1
            self._hits += 1
            self._cache.move_to_end(key)
            return entry.value

    def set(self, key: str, value: Any, ttl: int = 300) -> None:
        with self._lock:
            if len(self._cache) >= self._max_size:
                self._cache.popitem(last=False)

            self._cache[key] = CacheEntry(
                value=value,
                expires_at=time.time() + ttl
            )

    def delete(self, key: str) -> None:
        with self._lock:
            self._cache.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._hits = 0
            self._misses = 0

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "backend": "in-memory",
                "size": len(self._cache),
                "max_size": self._max_size,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": self._hits / total if total > 0 else 0
            }


class RedisCache(CacheBackend):
    def __init__(self, host: str = "localhost", port: int = 6379, db: int = 0, prefix: str = "patrologia:"):
        if not REDIS_AVAILABLE:
            raise ImportError("redis package not installed")
        self._client = redis.Redis(host=host, port=port, db=db, decode_responses=True)
        self._prefix = prefix
        self._hits = 0
        self._misses = 0

    def _key(self, key: str) -> str:
        return f"{self._prefix}{key}"

    def get(self, key: str) -> Optional[Any]:
        try:
            value = self._client.get(self._key(key))
            if value is None:
                self._misses += 1
                return None
            self._hits += 1
            return json.loads(value)
        except (redis.RedisError, json.JSONDecodeError):
            self._misses += 1
            return None

    def set(self, key: str, value: Any, ttl: int = 300) -> None:
        try:
            self._client.setex(
                self._key(key),
                ttl,
                json.dumps(value, default=str)
            )
        except (redis.RedisError, TypeError):
            pass

    def delete(self, key: str) -> None:
        try:
            self._client.delete(self._key(key))
        except redis.RedisError:
            pass

    def clear(self) -> None:
        try:
            keys = self._client.keys(f"{self._prefix}*")
            if keys:
                self._client.delete(*keys)
        except redis.RedisError:
            pass

    def stats(self) -> Dict[str, Any]:
        total = self._hits + self._misses
        try:
            info = self._client.info("memory")
            return {
                "backend": "redis",
                "connected": True,
                "memory_used": info.get("used_memory_human", "unknown"),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": self._hits / total if total > 0 else 0
            }
        except redis.RedisError:
            return {
                "backend": "redis",
                "connected": False,
                "hits": self._hits,
                "misses": self._misses
            }


class RAGCache:
    def __init__(self, backend: Optional[CacheBackend] = None, default_ttl: int = 300):
        self._backend = backend or InMemoryCache()
        self._default_ttl = default_ttl
        self._embedding_cache = InMemoryCache(max_size=5000)

    @staticmethod
    def _hash_key(*args, **kwargs) -> str:
        key_str = json.dumps({"args": args, "kwargs": kwargs}, sort_keys=True, default=str)
        return hashlib.sha256(key_str.encode()).hexdigest()[:16]

    def get_query(self, query: str, **params) -> Optional[Dict]:
        key = f"query:{self._hash_key(query, **params)}"
        return self._backend.get(key)

    def set_query(self, query: str, results: Dict, ttl: Optional[int] = None, **params) -> None:
        key = f"query:{self._hash_key(query, **params)}"
        self._backend.set(key, results, ttl or self._default_ttl)

    def get_embedding(self, text: str) -> Optional[List[float]]:
        key = self._hash_key(text)
        return self._embedding_cache.get(key)

    def set_embedding(self, text: str, embedding: List[float]) -> None:
        key = self._hash_key(text)
        self._embedding_cache.set(key, embedding, ttl=3600)

    def invalidate_query(self, query: str, **params) -> None:
        key = f"query:{self._hash_key(query, **params)}"
        self._backend.delete(key)

    def clear_all(self) -> None:
        self._backend.clear()
        self._embedding_cache.clear()

    def stats(self) -> Dict[str, Any]:
        return {
            "query_cache": self._backend.stats(),
            "embedding_cache": self._embedding_cache.stats()
        }


def cached_query(cache: RAGCache, ttl: int = 300):
    def decorator(func: Callable):
        def wrapper(query: str, *args, **kwargs):
            cached = cache.get_query(query, **kwargs)
            if cached is not None:
                cached["from_cache"] = True
                return cached

            result = func(query, *args, **kwargs)
            if isinstance(result, dict):
                result["from_cache"] = False
                cache.set_query(query, result, ttl=ttl, **kwargs)
            return result
        return wrapper
    return decorator


def create_cache(use_redis: bool = False, redis_url: Optional[str] = None) -> RAGCache:
    backend = None
    if use_redis and REDIS_AVAILABLE:
        try:
            if redis_url:
                parts = redis_url.replace("redis://", "").split(":")
                host = parts[0]
                port = int(parts[1].split("/")[0]) if len(parts) > 1 else 6379
                backend = RedisCache(host=host, port=port)
            else:
                backend = RedisCache()
            backend._client.ping()
        except Exception:
            backend = None

    return RAGCache(backend=backend)


rag_cache = create_cache()
