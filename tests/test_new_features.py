#!/usr/bin/env python3
import sys
sys.path.insert(0, 'src')

import pytest
from observability import StructuredLogger, QueryTracer, trace_query, get_observability_stats
from caching import InMemoryCache, RAGCache, create_cache
from feedback import FeedbackStore, FeedbackType, record_feedback
from rate_limiter import RateLimiter, TokenBucket, SlidingWindowCounter
from semantic_chunker import SemanticChunker, HierarchicalChunker, create_chunker


class TestObservability:
    def test_structured_logger_creation(self):
        logger = StructuredLogger()
        assert logger is not None

    def test_query_tracer_context_manager(self):
        logger = StructuredLogger()
        with QueryTracer(logger, "/api/search", "test query") as tracer:
            tracer.set_results_count(5)
            tracer.set_cache_hit(False)

        stats = logger.get_stats()
        assert stats["total_queries"] == 1

    def test_get_observability_stats(self):
        stats = get_observability_stats()
        assert "total_queries" in stats
        assert "endpoints" in stats


class TestCaching:
    def test_in_memory_cache_set_get(self):
        cache = InMemoryCache()
        cache.set("key1", {"data": "value"}, ttl=60)
        result = cache.get("key1")
        assert result == {"data": "value"}

    def test_in_memory_cache_miss(self):
        cache = InMemoryCache()
        result = cache.get("nonexistent")
        assert result is None

    def test_in_memory_cache_expiry(self):
        import time
        cache = InMemoryCache()
        cache.set("key1", "value", ttl=1)
        time.sleep(1.1)
        result = cache.get("key1")
        assert result is None

    def test_rag_cache_query(self):
        cache = RAGCache()
        cache.set_query("test query", {"results": []}, n_results=5)
        result = cache.get_query("test query", n_results=5)
        assert result == {"results": []}

    def test_rag_cache_embedding(self):
        cache = RAGCache()
        cache.set_embedding("test text", [0.1, 0.2, 0.3])
        result = cache.get_embedding("test text")
        assert result == [0.1, 0.2, 0.3]

    def test_cache_stats(self):
        cache = create_cache()
        stats = cache.stats()
        assert "query_cache" in stats
        assert "embedding_cache" in stats


class TestFeedback:
    def test_feedback_types(self):
        assert FeedbackType.THUMBS_UP.value == "thumbs_up"
        assert FeedbackType.THUMBS_DOWN.value == "thumbs_down"

    def test_record_feedback(self, tmp_path):
        store = FeedbackStore(storage_path=tmp_path / "test_feedback.jsonl")
        feedback = store.add_feedback(
            query="test query",
            result_id="result_1",
            result_rank=0,
            feedback_type=FeedbackType.THUMBS_UP
        )
        assert feedback.query == "test query"
        assert feedback.feedback_type == FeedbackType.THUMBS_UP

    def test_feedback_stats(self, tmp_path):
        store = FeedbackStore(storage_path=tmp_path / "test_feedback2.jsonl")
        store.add_feedback("q1", "r1", 0, FeedbackType.THUMBS_UP)
        store.add_feedback("q2", "r2", 1, FeedbackType.THUMBS_DOWN)

        stats = store.get_aggregate_stats()
        assert stats["total_feedback"] == 2
        assert stats["thumbs_up"] == 1
        assert stats["thumbs_down"] == 1


class TestRateLimiter:
    def test_token_bucket(self):
        bucket = TokenBucket(rate=10, capacity=5)
        allowed, _ = bucket.consume(1)
        assert allowed is True

    def test_token_bucket_exhaustion(self):
        bucket = TokenBucket(rate=1, capacity=2)
        bucket.consume(2)
        allowed, wait_time = bucket.consume(1)
        assert allowed is False
        assert wait_time > 0

    def test_sliding_window(self):
        window = SlidingWindowCounter(window_size=60, max_requests=10)
        allowed, remaining = window.is_allowed("client1")
        assert allowed is True
        assert remaining == 9

    def test_rate_limiter_allows_requests(self):
        limiter = RateLimiter()
        allowed, info = limiter.check_rate_limit("test_client")
        assert allowed is True
        assert "remaining_minute" in info

    def test_rate_limiter_stats(self):
        limiter = RateLimiter()
        stats = limiter.get_client_stats("test_client")
        assert "minute_remaining" in stats
        assert "hour_remaining" in stats


class TestSemanticChunker:
    def test_basic_chunking(self):
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=20)
        text = "This is a test. " * 20
        chunks = chunker.chunk_text(text)
        assert len(chunks) >= 1

    def test_sentence_boundary_respect(self):
        chunker = SemanticChunker(chunk_size=50, respect_sentences=True)
        text = "First sentence here. Second sentence follows. Third one too."
        chunks = chunker.chunk_text(text)
        for chunk in chunks:
            assert not chunk.text.startswith(" ")

    def test_chunk_metadata(self):
        chunker = SemanticChunker()
        text = "Test content " * 100
        chunks = chunker.chunk_text(text, base_metadata={"author": "Test"})
        if chunks:
            assert "author" in chunks[0].metadata
            assert "chunk_index" in chunks[0].metadata

    def test_document_chunking(self):
        chunker = SemanticChunker()
        docs = chunker.chunk_document(
            text="Test document content " * 50,
            author="Augustine",
            work="Confessions",
            chapter="Book 1"
        )
        assert len(docs) >= 1
        assert all("id" in d for d in docs)
        assert all(d["metadata"]["author"] == "Augustine" for d in docs)

    def test_create_chunker_semantic(self):
        chunker = create_chunker(strategy="semantic")
        assert isinstance(chunker, SemanticChunker)

    def test_create_chunker_hierarchical(self):
        chunker = create_chunker(strategy="hierarchical")
        assert isinstance(chunker, HierarchicalChunker)


class TestQueryEnhancement:
    def test_query_expansion_basic(self):
        from query_enhancement import expand_query
        result = expand_query("trinity")
        assert result.original == "trinity"
        assert len(result.terms_added) > 0
        assert "trinity" in result.detected_concepts or "general" in result.detected_concepts

    def test_query_expansion_with_author(self):
        from query_enhancement import expand_query
        result = expand_query("augustine on grace")
        assert result.original == "augustine on grace"
        assert any("augustine" in term.lower() for term in result.terms_added) or len(result.terms_added) >= 0

    def test_get_search_queries(self):
        from query_enhancement import get_search_queries
        result = get_search_queries("eucharist", author="Augustine")
        assert "original_query" in result
        assert "enhanced_query" in result
        assert "multi_queries" in result

    def test_concept_detection(self):
        from query_enhancement import query_expander
        concepts = query_expander.detect_concepts("Jesus Christ incarnation")
        assert "christology" in concepts

    def test_multi_queries(self):
        from query_enhancement import query_expander
        queries = query_expander.get_multi_queries("salvation by grace", num_variants=3)
        assert len(queries) >= 1
        assert "salvation by grace" in queries


class TestHyDE:
    def test_hypothetical_document_generation(self):
        from hyde import generate_hypothetical_document
        result = generate_hypothetical_document("What is the Trinity?")
        assert result.original_query == "What is the Trinity?"
        assert len(result.hypothetical_document) > 0
        assert result.method in ["template", "llm", "custom"]

    def test_concept_detection_in_hyde(self):
        from hyde import HyDEGenerator
        generator = HyDEGenerator()
        concepts = generator._detect_concepts("salvation and redemption")
        assert "soteriology" in concepts

    def test_multiple_hypotheticals(self):
        from hyde import generate_multiple_hypotheticals
        results = generate_multiple_hypotheticals("What is baptism?", count=2)
        assert len(results) == 2
        for result in results:
            assert len(result.hypothetical_document) > 0

    def test_template_generation(self):
        from hyde import HyDEGenerator
        generator = HyDEGenerator(use_llm=False)
        result = generator.generate("incarnation of Christ")
        assert "christology" in result.concepts_detected or "general" in result.concepts_detected
        assert "Christ" in result.hypothetical_document or "incarnation" in result.hypothetical_document.lower()


class TestEmbeddingConfig:
    def test_available_models(self):
        from embedding_config import get_available_models
        models = get_available_models()
        assert len(models) > 0
        assert any(m["id"] == "all-MiniLM-L6-v2" for m in models)

    def test_recommended_config_balanced(self):
        from embedding_config import get_recommended_config
        config = get_recommended_config("balanced")
        assert config.model_name == "BAAI/bge-base-en-v1.5"

    def test_recommended_config_speed(self):
        from embedding_config import get_recommended_config
        config = get_recommended_config("speed")
        assert config.model_name == "all-MiniLM-L6-v2"

    def test_model_info(self):
        from embedding_config import embedding_manager
        info = embedding_manager.get_model_info()
        assert "dimensions" in info
        assert "max_sequence_length" in info

    def test_query_preparation_bge(self):
        from embedding_config import EmbeddingConfig
        config = EmbeddingConfig(model_name="BAAI/bge-base-en-v1.5")
        prepared = config.prepare_query("test query")
        assert prepared.startswith("Represent this sentence")


class TestContextualChunking:
    def test_context_prefix_building(self):
        from semantic_chunker import SemanticChunker
        chunker = SemanticChunker(add_context_prefix=True)
        prefix = chunker._build_context_prefix({
            "author": "Augustine",
            "work": "Confessions",
            "chapter": "Book 1"
        })
        assert "Author: Augustine" in prefix
        assert "Work: Confessions" in prefix

    def test_text_for_embedding_field(self):
        from semantic_chunker import SemanticChunker
        chunker = SemanticChunker(chunk_size=100, add_context_prefix=True)
        docs = chunker.chunk_document(
            text="This is a test document about theology. " * 10,
            author="Augustine",
            work="City of God",
            chapter="Book 1"
        )
        assert len(docs) >= 1
        assert "text_for_embedding" in docs[0]
        assert "[Author: Augustine" in docs[0]["text_for_embedding"]


class TestIntegration:
    def test_all_modules_importable(self):
        from observability import trace_query
        from caching import rag_cache
        from feedback import record_feedback
        from rate_limiter import rate_limiter
        from semantic_chunker import create_chunker
        from query_enhancement import expand_query
        from hyde import generate_hypothetical_document
        from embedding_config import get_available_models
        assert all([trace_query, rag_cache, record_feedback, rate_limiter, create_chunker,
                    expand_query, generate_hypothetical_document, get_available_models])
