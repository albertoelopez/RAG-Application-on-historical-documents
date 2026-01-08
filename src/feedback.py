#!/usr/bin/env python3
import json
import time
import threading
from datetime import datetime
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict
from pathlib import Path
from enum import Enum


class FeedbackType(str, Enum):
    THUMBS_UP = "thumbs_up"
    THUMBS_DOWN = "thumbs_down"
    RELEVANT = "relevant"
    NOT_RELEVANT = "not_relevant"
    CLICKED = "clicked"
    EXPANDED = "expanded"


@dataclass
class SearchFeedback:
    feedback_id: str
    query: str
    result_id: str
    result_rank: int
    feedback_type: FeedbackType
    timestamp: str
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    comment: Optional[str] = None


class FeedbackStore:
    def __init__(self, storage_path: Optional[Path] = None):
        self._storage_path = storage_path or Path(__file__).parent.parent / "data" / "feedback.jsonl"
        self._storage_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._feedback: List[SearchFeedback] = []
        self._stats: Dict[str, Dict[str, int]] = {}

        self._load_feedback()

    def _load_feedback(self) -> None:
        if self._storage_path.exists():
            try:
                with open(self._storage_path, 'r') as f:
                    for line in f:
                        if line.strip():
                            data = json.loads(line)
                            feedback = SearchFeedback(**data)
                            self._feedback.append(feedback)
                            self._update_stats(feedback)
            except (json.JSONDecodeError, TypeError):
                pass

    def _update_stats(self, feedback: SearchFeedback) -> None:
        key = f"{feedback.query[:50]}:{feedback.result_id}"
        if key not in self._stats:
            self._stats[key] = {
                "thumbs_up": 0,
                "thumbs_down": 0,
                "clicks": 0,
                "total": 0
            }

        self._stats[key]["total"] += 1
        if feedback.feedback_type == FeedbackType.THUMBS_UP:
            self._stats[key]["thumbs_up"] += 1
        elif feedback.feedback_type == FeedbackType.THUMBS_DOWN:
            self._stats[key]["thumbs_down"] += 1
        elif feedback.feedback_type == FeedbackType.CLICKED:
            self._stats[key]["clicks"] += 1

    def add_feedback(
        self,
        query: str,
        result_id: str,
        result_rank: int,
        feedback_type: FeedbackType,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        comment: Optional[str] = None
    ) -> SearchFeedback:
        feedback = SearchFeedback(
            feedback_id=f"{int(time.time() * 1000)}",
            query=query,
            result_id=result_id,
            result_rank=result_rank,
            feedback_type=feedback_type,
            timestamp=datetime.utcnow().isoformat(),
            user_id=user_id,
            session_id=session_id,
            comment=comment
        )

        with self._lock:
            self._feedback.append(feedback)
            self._update_stats(feedback)

            with open(self._storage_path, 'a') as f:
                f.write(json.dumps(asdict(feedback)) + "\n")

        return feedback

    def get_result_score(self, query: str, result_id: str) -> float:
        key = f"{query[:50]}:{result_id}"
        stats = self._stats.get(key, {})

        up = stats.get("thumbs_up", 0)
        down = stats.get("thumbs_down", 0)
        clicks = stats.get("clicks", 0)

        if up + down == 0:
            return 0.5

        base_score = up / (up + down)
        click_bonus = min(clicks * 0.01, 0.1)

        return min(base_score + click_bonus, 1.0)

    def get_feedback_for_query(self, query: str, limit: int = 100) -> List[Dict]:
        with self._lock:
            matching = [
                asdict(f) for f in self._feedback
                if query.lower() in f.query.lower()
            ][-limit:]
            return matching

    def get_aggregate_stats(self) -> Dict[str, Any]:
        with self._lock:
            total = len(self._feedback)
            if total == 0:
                return {"total_feedback": 0}

            up = sum(1 for f in self._feedback if f.feedback_type == FeedbackType.THUMBS_UP)
            down = sum(1 for f in self._feedback if f.feedback_type == FeedbackType.THUMBS_DOWN)
            clicks = sum(1 for f in self._feedback if f.feedback_type == FeedbackType.CLICKED)

            unique_queries = len(set(f.query for f in self._feedback))
            unique_results = len(set(f.result_id for f in self._feedback))

            return {
                "total_feedback": total,
                "thumbs_up": up,
                "thumbs_down": down,
                "clicks": clicks,
                "satisfaction_rate": up / (up + down) if (up + down) > 0 else None,
                "unique_queries": unique_queries,
                "unique_results": unique_results
            }

    def get_low_rated_results(self, min_feedback: int = 3, max_score: float = 0.3) -> List[Dict]:
        low_rated = []
        for key, stats in self._stats.items():
            total = stats.get("thumbs_up", 0) + stats.get("thumbs_down", 0)
            if total >= min_feedback:
                score = stats.get("thumbs_up", 0) / total
                if score <= max_score:
                    query, result_id = key.rsplit(":", 1)
                    low_rated.append({
                        "query": query,
                        "result_id": result_id,
                        "score": score,
                        "feedback_count": total
                    })
        return sorted(low_rated, key=lambda x: x["score"])

    def export_training_data(self) -> List[Dict]:
        training_data = []
        for feedback in self._feedback:
            if feedback.feedback_type in [FeedbackType.THUMBS_UP, FeedbackType.THUMBS_DOWN]:
                training_data.append({
                    "query": feedback.query,
                    "result_id": feedback.result_id,
                    "rank": feedback.result_rank,
                    "label": 1 if feedback.feedback_type == FeedbackType.THUMBS_UP else 0
                })
        return training_data


feedback_store = FeedbackStore()


def record_feedback(
    query: str,
    result_id: str,
    result_rank: int,
    feedback_type: str,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
    comment: Optional[str] = None
) -> Dict:
    ft = FeedbackType(feedback_type)
    feedback = feedback_store.add_feedback(
        query=query,
        result_id=result_id,
        result_rank=result_rank,
        feedback_type=ft,
        user_id=user_id,
        session_id=session_id,
        comment=comment
    )
    return asdict(feedback)


def get_feedback_stats() -> Dict:
    return feedback_store.get_aggregate_stats()
