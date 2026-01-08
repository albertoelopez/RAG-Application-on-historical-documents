#!/usr/bin/env python3
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rag_system import (
    PatrologiaRAG,
    THEOLOGICAL_TOPICS,
    BIBLE_BOOK_PATTERNS
)


class TestTopicClassification:
    def setup_method(self):
        self.rag = PatrologiaRAG.__new__(PatrologiaRAG)
        self.rag.model = None
        self.rag.client = None
        self.rag.collection = None
        self.rag.bible_index = {}
        self.rag.topic_index = {}
        self.rag.data = None

    def test_classifies_christology(self):
        text = "The incarnation of Jesus Christ, the Son of God, who took on flesh as the Logos made flesh."
        topics = self.rag.classify_topics(text)
        assert "christology" in topics

    def test_classifies_trinity(self):
        text = "The Trinity consists of the Father, Son, and Holy Spirit, three persons in one divine essence."
        topics = self.rag.classify_topics(text)
        assert "theology_proper" in topics

    def test_classifies_soteriology(self):
        text = "Salvation comes through grace and faith, leading to justification and redemption of the soul."
        topics = self.rag.classify_topics(text)
        assert "soteriology" in topics

    def test_classifies_ecclesiology(self):
        text = "The church is the body of Christ, with bishops, priests, and deacons administering the sacraments."
        topics = self.rag.classify_topics(text)
        assert "ecclesiology" in topics

    def test_classifies_eschatology(self):
        text = "At the resurrection, the last judgment will determine eternal life in heaven or hell."
        topics = self.rag.classify_topics(text)
        assert "eschatology" in topics

    def test_returns_general_for_unclassified(self):
        text = "The weather today is quite pleasant for a walk in the garden."
        topics = self.rag.classify_topics(text)
        assert topics == ["general"]

    def test_multiple_topics(self):
        text = "Christ the Son incarnate offers salvation through grace to members of the church."
        topics = self.rag.classify_topics(text)
        assert len(topics) >= 2


class TestBibleReferenceExtraction:
    def setup_method(self):
        self.rag = PatrologiaRAG.__new__(PatrologiaRAG)
        self.rag.model = None
        self.rag.client = None
        self.rag.collection = None
        self.rag.bible_index = {}
        self.rag.topic_index = {}
        self.rag.data = None

    def test_extracts_john_reference(self):
        text = "As written in John 1:1, In the beginning was the Word."
        refs = self.rag.extract_bible_references(text)
        assert any("john.1.1" in ref for ref in refs)

    def test_extracts_genesis_reference(self):
        text = "Genesis 1:1 tells us In the beginning God created the heavens."
        refs = self.rag.extract_bible_references(text)
        assert any("genesis.1.1" in ref for ref in refs)

    def test_extracts_matthew_reference(self):
        text = "See Matthew 28:19 for the Great Commission."
        refs = self.rag.extract_bible_references(text)
        assert any("matthew.28.19" in ref for ref in refs)

    def test_extracts_romans_reference(self):
        text = "Romans 8:28 says all things work together for good."
        refs = self.rag.extract_bible_references(text)
        assert any("romans.8.28" in ref for ref in refs)

    def test_extracts_psalms_reference(self):
        text = "Psalm 23:1 declares the Lord is my shepherd."
        refs = self.rag.extract_bible_references(text)
        assert any("psalms.23.1" in ref for ref in refs)

    def test_extracts_multiple_references(self):
        text = "John 3:16 and Romans 5:8 both speak of God's love."
        refs = self.rag.extract_bible_references(text)
        assert len(refs) >= 2

    def test_handles_no_references(self):
        text = "This is a general statement without biblical citations."
        refs = self.rag.extract_bible_references(text)
        assert refs == []


class TestBibleBookPatterns:
    def test_all_books_have_patterns(self):
        expected_books = [
            "genesis", "exodus", "matthew", "mark", "luke", "john",
            "acts", "romans", "revelation", "psalms", "proverbs"
        ]
        for book in expected_books:
            assert book in BIBLE_BOOK_PATTERNS

    def test_book_aliases_are_lists(self):
        for book, aliases in BIBLE_BOOK_PATTERNS.items():
            assert isinstance(aliases, list)
            assert len(aliases) > 0


class TestTheologicalTopics:
    def test_all_topics_have_required_fields(self):
        for topic_id, topic_data in THEOLOGICAL_TOPICS.items():
            assert "name" in topic_data
            assert "keywords" in topic_data
            assert isinstance(topic_data["keywords"], list)
            assert len(topic_data["keywords"]) > 0

    def test_expected_topics_exist(self):
        expected = [
            "theology_proper", "christology", "pneumatology",
            "soteriology", "ecclesiology", "eschatology",
            "ethics", "apologetics"
        ]
        for topic in expected:
            assert topic in THEOLOGICAL_TOPICS


@pytest.fixture
def rag_instance():
    try:
        rag = PatrologiaRAG()
        rag.init_chroma()
        if rag.collection.count() > 0:
            rag.load_model()
            rag.load_indices()
            return rag
    except Exception as e:
        pytest.skip(f"RAG system not available: {e}")
    return None


class TestSemanticSearch:
    def test_trinity_search(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        results = rag_instance.semantic_search("Trinity Father Son Holy Spirit", n_results=5)
        assert len(results) > 0
        assert all("score" in r for r in results)
        assert all("metadata" in r for r in results)

    def test_grace_search(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        results = rag_instance.semantic_search("grace salvation faith", n_results=5)
        assert len(results) > 0

    def test_author_filter(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        results = rag_instance.semantic_search(
            "grace", n_results=5, filter_author="Augustine"
        )
        for r in results:
            if r["metadata"].get("author"):
                assert "Augustine" in r["metadata"]["author"]

    def test_period_filter(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        results = rag_instance.semantic_search(
            "baptism", n_results=5, filter_period="ante-nicene"
        )
        for r in results:
            assert r["metadata"].get("period_id") == "ante-nicene"


class TestNaturalLanguageSearch:
    def test_trinity_query(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        results = rag_instance.natural_language_search(
            "What did the fathers say about the Trinity?"
        )
        assert "semantic_results" in results
        assert len(results["semantic_results"]) > 0

    def test_augustine_grace_query(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        results = rag_instance.natural_language_search(
            "How did Augustine view grace?"
        )
        assert results["interpretation"].get("author_filter") == "Augustine"
        assert results["filtered"] is True

    def test_john_reference_query(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        results = rag_instance.natural_language_search(
            "Find commentary on John 1:1"
        )
        assert "bible_reference" in results["interpretation"]

    def test_period_detection(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        results = rag_instance.natural_language_search(
            "Ante-Nicene views on baptism"
        )
        assert results["interpretation"].get("period_filter") == "Ante-Nicene"
        assert results["filtered"] is True

    def test_christology_topic(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        results = rag_instance.natural_language_search(
            "Christology in the Nicene fathers"
        )
        assert "semantic_results" in results


class TestStatistics:
    def test_get_statistics(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        stats = rag_instance.get_statistics()
        assert "vector_store_count" in stats
        assert "bible_references" in stats
        assert "topics" in stats
        assert stats["vector_store_count"] > 0


class TestBibleReferenceSearch:
    def test_john_1_1_search(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        results = rag_instance.search_by_bible_reference("John 1:1")
        assert isinstance(results, list)

    def test_genesis_search(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        results = rag_instance.search_by_bible_reference("Genesis 1:1")
        assert isinstance(results, list)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
