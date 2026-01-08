#!/usr/bin/env python3
import time
import json
import logging
import uuid
from datetime import datetime
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict, field
from pathlib import Path
from collections import defaultdict
import threading

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

@dataclass
class QueryMetrics:
    query_id: str
    query_text: str
    endpoint: str
    timestamp: str
    latency_ms: float
    results_count: int
    cache_hit: bool = False
    reranking_used: bool = False
    error: Optional[str] = None
    user_id: Optional[str] = None
    filters: Dict[str, Any] = field(default_factory=dict)


class StructuredLogger:
    def __init__(self, log_dir: Optional[Path] = None):
        self.logger = logging.getLogger("patrologia.rag")
        self.log_dir = log_dir or Path(__file__).parent.parent / "logs"
        self.log_dir.mkdir(exist_ok=True)

        self._metrics_lock = threading.Lock()
        self._query_log: List[QueryMetrics] = []
        self._stats = defaultdict(lambda: {
            "count": 0,
            "total_latency_ms": 0,
            "cache_hits": 0,
            "errors": 0
        })

        file_handler = logging.FileHandler(self.log_dir / "rag_queries.log")
        file_handler.setFormatter(logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s'
        ))
        self.logger.addHandler(file_handler)

    def log_query(self, metrics: QueryMetrics) -> None:
        log_entry = asdict(metrics)
        self.logger.info(json.dumps(log_entry))

        with self._metrics_lock:
            self._query_log.append(metrics)
            if len(self._query_log) > 10000:
                self._query_log = self._query_log[-5000:]

            endpoint = metrics.endpoint
            self._stats[endpoint]["count"] += 1
            self._stats[endpoint]["total_latency_ms"] += metrics.latency_ms
            if metrics.cache_hit:
                self._stats[endpoint]["cache_hits"] += 1
            if metrics.error:
                self._stats[endpoint]["errors"] += 1

    def get_stats(self) -> Dict[str, Any]:
        with self._metrics_lock:
            stats = {}
            for endpoint, data in self._stats.items():
                count = data["count"]
                stats[endpoint] = {
                    "total_queries": count,
                    "avg_latency_ms": data["total_latency_ms"] / count if count > 0 else 0,
                    "cache_hit_rate": data["cache_hits"] / count if count > 0 else 0,
                    "error_rate": data["errors"] / count if count > 0 else 0
                }
            return {
                "endpoints": stats,
                "total_queries": sum(d["count"] for d in self._stats.values()),
                "recent_queries": len(self._query_log)
            }

    def get_recent_queries(self, limit: int = 100) -> List[Dict]:
        with self._metrics_lock:
            return [asdict(q) for q in self._query_log[-limit:]]


class QueryTracer:
    def __init__(self, logger: StructuredLogger, endpoint: str, query: str):
        self.logger = logger
        self.endpoint = endpoint
        self.query = query
        self.query_id = str(uuid.uuid4())[:8]
        self.start_time: Optional[float] = None
        self.cache_hit = False
        self.reranking_used = False
        self.filters: Dict[str, Any] = {}
        self.results_count = 0
        self.error: Optional[str] = None
        self.user_id: Optional[str] = None

    def __enter__(self) -> "QueryTracer":
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        latency_ms = (time.perf_counter() - self.start_time) * 1000

        if exc_val:
            self.error = str(exc_val)

        metrics = QueryMetrics(
            query_id=self.query_id,
            query_text=self.query[:200],
            endpoint=self.endpoint,
            timestamp=datetime.utcnow().isoformat(),
            latency_ms=round(latency_ms, 2),
            results_count=self.results_count,
            cache_hit=self.cache_hit,
            reranking_used=self.reranking_used,
            error=self.error,
            user_id=self.user_id,
            filters=self.filters
        )
        self.logger.log_query(metrics)

    def set_cache_hit(self, hit: bool) -> None:
        self.cache_hit = hit

    def set_results_count(self, count: int) -> None:
        self.results_count = count

    def set_reranking(self, used: bool) -> None:
        self.reranking_used = used

    def set_filters(self, filters: Dict[str, Any]) -> None:
        self.filters = {k: v for k, v in filters.items() if v is not None}


structured_logger = StructuredLogger()


def trace_query(endpoint: str, query: str) -> QueryTracer:
    return QueryTracer(structured_logger, endpoint, query)


def get_observability_stats() -> Dict[str, Any]:
    return structured_logger.get_stats()


def get_recent_queries(limit: int = 100) -> List[Dict]:
    return structured_logger.get_recent_queries(limit)
