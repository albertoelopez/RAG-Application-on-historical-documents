#!/usr/bin/env python3

import pytest
import sys
import json
import tempfile
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from enhanced_features import (
    QueryCache,
    SavedSearches,
    CrossReferenceSearch,
    TimelineView,
    SimilarPassages,
    CouncilTagger,
    ControversyMapper,
    CrossAuthorCitations,
    CoverageReport,
    TopicHeatmap,
    ExportManager,
    EnhancedPatrologiaRAG,
    AUTHOR_DATES,
    COUNCILS,
    CONTROVERSIES,
    FATHER_CITATIONS
)


class TestAuthorDates:
    def test_augustine_dates(self):
        assert "augustine" in AUTHOR_DATES
        assert AUTHOR_DATES["augustine"] == (354, 430)

    def test_irenaeus_dates(self):
        assert "irenaeus" in AUTHOR_DATES
        assert AUTHOR_DATES["irenaeus"] == (130, 202)

    def test_origen_dates(self):
        assert "origen" in AUTHOR_DATES
        assert AUTHOR_DATES["origen"] == (184, 253)

    def test_all_dates_valid(self):
        for author, (birth, death) in AUTHOR_DATES.items():
            assert birth < death
            assert birth >= 0
            assert death <= 700


class TestCouncils:
    def test_nicaea_exists(self):
        assert "nicaea_i" in COUNCILS
        assert COUNCILS["nicaea_i"]["year"] == 325

    def test_chalcedon_exists(self):
        assert "chalcedon" in COUNCILS
        assert COUNCILS["chalcedon"]["year"] == 451

    def test_ephesus_exists(self):
        assert "ephesus" in COUNCILS
        assert COUNCILS["ephesus"]["year"] == 431

    def test_all_councils_have_required_fields(self):
        for council_id, data in COUNCILS.items():
            assert "name" in data
            assert "year" in data
            assert "keywords" in data
            assert "topics" in data
            assert isinstance(data["keywords"], list)
            assert len(data["keywords"]) > 0


class TestControversies:
    def test_arian_exists(self):
        assert "arian" in CONTROVERSIES
        assert CONTROVERSIES["arian"]["years"] == (318, 381)

    def test_pelagian_exists(self):
        assert "pelagian" in CONTROVERSIES
        assert CONTROVERSIES["pelagian"]["years"] == (410, 431)

    def test_nestorian_exists(self):
        assert "nestorian" in CONTROVERSIES

    def test_all_controversies_have_required_fields(self):
        for controversy_id, data in CONTROVERSIES.items():
            assert "name" in data
            assert "years" in data
            assert "keywords" in data
            assert "description" in data
            assert isinstance(data["keywords"], list)
            assert len(data["keywords"]) > 0


class TestFatherCitations:
    def test_augustine_citations(self):
        assert "augustine" in FATHER_CITATIONS
        assert "ambrose" in FATHER_CITATIONS["augustine"]
        assert "jerome" in FATHER_CITATIONS["augustine"]

    def test_irenaeus_citations(self):
        assert "irenaeus" in FATHER_CITATIONS
        assert "polycarp" in FATHER_CITATIONS["irenaeus"]


class TestCouncilTagger:
    def setup_method(self):
        self.tagger = CouncilTagger()

    def test_detects_nicaea(self):
        text = "The Council of Nicaea established the homoousios doctrine against Arius"
        councils = self.tagger.tag_councils(text)
        assert len(councils) > 0
        assert any(c["id"] == "nicaea_i" for c in councils)

    def test_detects_chalcedon(self):
        text = "Chalcedon affirmed the two natures of Christ in hypostatic union against Eutyches"
        councils = self.tagger.tag_councils(text)
        assert len(councils) > 0
        assert any(c["id"] == "chalcedon" for c in councils)

    def test_detects_ephesus(self):
        text = "At Ephesus, Cyril defended the title Theotokos against Nestorius"
        councils = self.tagger.tag_councils(text)
        assert len(councils) > 0
        assert any(c["id"] == "ephesus" for c in councils)

    def test_no_match_returns_empty(self):
        text = "The weather is nice today"
        councils = self.tagger.tag_councils(text)
        assert councils == []

    def test_list_councils(self):
        councils = self.tagger.list_councils()
        assert len(councils) == len(COUNCILS)

    def test_get_council_info(self):
        info = self.tagger.get_council_info("nicaea_i")
        assert info is not None
        assert info["year"] == 325


class TestControversyMapper:
    def setup_method(self):
        self.mapper = ControversyMapper()

    def test_detects_arian(self):
        text = "Athanasius opposed Arius and defended homoousios against subordinationism"
        controversies = self.mapper.detect_controversies(text)
        assert len(controversies) > 0
        assert any(c["id"] == "arian" for c in controversies)

    def test_detects_pelagian(self):
        text = "Augustine wrote against Pelagius on original sin and grace"
        controversies = self.mapper.detect_controversies(text)
        assert len(controversies) > 0
        assert any(c["id"] == "pelagian" for c in controversies)

    def test_detects_nestorian(self):
        text = "Nestorius rejected Theotokos, Cyril defended it at Ephesus"
        controversies = self.mapper.detect_controversies(text)
        assert len(controversies) > 0
        assert any(c["id"] == "nestorian" for c in controversies)

    def test_detects_gnostic(self):
        text = "Irenaeus wrote against the Gnostic demiurge and Valentinus"
        controversies = self.mapper.detect_controversies(text)
        assert len(controversies) > 0
        assert any(c["id"] == "gnostic" for c in controversies)

    def test_no_match_returns_empty(self):
        text = "A simple statement about nature"
        controversies = self.mapper.detect_controversies(text)
        assert controversies == []

    def test_list_controversies(self):
        controversies = self.mapper.list_controversies()
        assert len(controversies) == len(CONTROVERSIES)


class TestQueryCache:
    def setup_method(self):
        self.cache = QueryCache(max_size=10, ttl_seconds=60)
        self.cache.clear()

    def teardown_method(self):
        self.cache.clear()

    def test_set_and_get(self):
        self.cache.set("test query", {"results": [1, 2, 3]})
        result = self.cache.get("test query")
        assert result == {"results": [1, 2, 3]}

    def test_cache_miss(self):
        result = self.cache.get("nonexistent query")
        assert result is None

    def test_cache_with_kwargs(self):
        self.cache.set("query", {"data": "value"}, n_results=10, filter="test")
        result = self.cache.get("query", n_results=10, filter="test")
        assert result == {"data": "value"}

    def test_different_kwargs_different_cache(self):
        self.cache.set("query", {"data": "value1"}, n_results=10)
        self.cache.set("query", {"data": "value2"}, n_results=20)

        result1 = self.cache.get("query", n_results=10)
        result2 = self.cache.get("query", n_results=20)

        assert result1 == {"data": "value1"}
        assert result2 == {"data": "value2"}

    def test_clear_cache(self):
        self.cache.set("query1", {"data": 1})
        self.cache.set("query2", {"data": 2})
        self.cache.clear()

        assert self.cache.get("query1") is None
        assert self.cache.get("query2") is None


class TestSavedSearches:
    def setup_method(self):
        self.saved = SavedSearches()
        for search in self.saved.list_searches():
            self.saved.delete_search(search['id'])

    def test_save_search(self):
        search_id = self.saved.save_search(
            "test query",
            {"semantic_results": [{"score": 0.9}]},
            "My Test Search"
        )
        assert search_id is not None
        assert len(search_id) == 8

    def test_get_search(self):
        search_id = self.saved.save_search("query", {"results": []}, "Test")
        result = self.saved.get_search(search_id)
        assert result is not None
        assert result["query"] == "query"
        assert result["name"] == "Test"

    def test_list_searches(self):
        self.saved.save_search("query1", {}, "Search 1")
        self.saved.save_search("query2", {}, "Search 2")

        searches = self.saved.list_searches()
        assert len(searches) >= 2

    def test_delete_search(self):
        search_id = self.saved.save_search("query", {}, "To Delete")
        assert self.saved.delete_search(search_id) is True
        assert self.saved.get_search(search_id) is None

    def test_delete_nonexistent(self):
        assert self.saved.delete_search("nonexistent") is False


class TestCrossAuthorCitations:
    def setup_method(self):
        self.citations = CrossAuthorCitations(None)

    def test_find_citations_augustine(self):
        text = "As Augustine says in his Confessions, grace is essential for salvation"
        cited = self.citations.find_citations(text)
        assert "augustine" in cited

    def test_find_citations_multiple(self):
        text = "Both Athanasius and Basil wrote extensively on the Trinity"
        cited = self.citations.find_citations(text)
        assert "athanasius" in cited
        assert "basil" in cited or "basil the great" in cited

    def test_get_influence_network(self):
        network = self.citations.get_influence_network("augustine")
        assert network["author"] == "augustine"
        assert "influences" in network
        assert "influenced_by" in network


class TestTimelineView:
    def setup_method(self):
        self.timeline = TimelineView(None)

    def test_get_author_dates_augustine(self):
        dates = self.timeline.get_author_dates("Augustine")
        assert dates == (354, 430)

    def test_get_author_dates_irenaeus(self):
        dates = self.timeline.get_author_dates("Irenaeus of Lyon")
        assert dates == (130, 202)

    def test_get_author_dates_unknown(self):
        dates = self.timeline.get_author_dates("Unknown Author")
        assert dates is None

    def test_get_century(self):
        assert self.timeline._get_century((354, 430)) == "4th century"
        assert self.timeline._get_century((130, 202)) == "2nd century"


class TestExportManager:
    def setup_method(self):
        self.export = ExportManager(None)

    def test_export_to_markdown(self):
        results = {
            "query": "test query",
            "interpretation": {"topic": "christology"},
            "semantic_results": [
                {
                    "score": 0.95,
                    "metadata": {
                        "author": "Augustine",
                        "work": "Confessions",
                        "period": "Nicene",
                        "reference": "1.1.1",
                        "topics": "soteriology",
                        "text_preview": "Test preview text"
                    }
                }
            ]
        }

        filepath = self.export.export_to_markdown(results, "test_export_md")
        assert filepath.exists()

        content = filepath.read_text()
        assert "test query" in content
        assert "Augustine" in content
        assert "Confessions" in content

        filepath.unlink()

    def test_export_to_json(self):
        results = {"query": "test", "semantic_results": []}
        filepath = self.export.export_to_json(results, "test_export_json")
        assert filepath.exists()

        with open(filepath) as f:
            data = json.load(f)
        assert data["query"] == "test"

        filepath.unlink()

    def test_export_to_html(self):
        results = {
            "query": "test query",
            "semantic_results": [
                {
                    "score": 0.9,
                    "metadata": {
                        "author": "Jerome",
                        "work": "Vulgate",
                        "period": "Nicene",
                        "reference": "1.1",
                        "topics": "ecclesiology",
                        "text_preview": "Sample text"
                    }
                }
            ]
        }

        filepath = self.export.export_to_html(results, "test_export_html")
        assert filepath.exists()

        content = filepath.read_text()
        assert "<html>" in content
        assert "Jerome" in content

        filepath.unlink()


@pytest.fixture
def rag_instance():
    try:
        from rag_system import PatrologiaRAG
        rag = PatrologiaRAG()
        rag.init_chroma()
        if rag.collection.count() > 0:
            rag.load_model()
            rag.load_indices()
            return rag
    except Exception as e:
        pytest.skip(f"RAG system not available: {e}")
    return None


class TestCrossReferenceSearch:
    def test_find_cross_references(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        cross_ref = CrossReferenceSearch(rag_instance)
        results = cross_ref.find_cross_references("Trinity", n_per_author=2)

        assert "query" in results
        assert "authors_found" in results
        assert "by_author" in results
        assert results["authors_found"] > 0


class TestTimelineViewIntegration:
    def test_chronological_search(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        timeline = TimelineView(rag_instance)
        results = timeline.chronological_search("baptism", n_results=10)

        assert "topic" in results
        assert "results" in results
        assert "by_century" in results

    def test_doctrine_development(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        timeline = TimelineView(rag_instance)
        results = timeline.doctrine_development("grace")

        assert "doctrine" in results
        assert "periods" in results
        assert "ante_nicene" in results["periods"]
        assert "nicene" in results["periods"]
        assert "post_nicene" in results["periods"]


class TestSimilarPassages:
    def test_find_similar(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        similar = SimilarPassages(rag_instance)
        results = similar.find_similar(
            "In the beginning was the Word, and the Word was with God",
            n_results=5
        )

        assert isinstance(results, list)
        assert len(results) <= 5


class TestCoverageReport:
    def test_bible_book_coverage(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        coverage = CoverageReport(rag_instance)
        report = coverage.bible_book_coverage()

        assert "total_references" in report
        assert "unique_verses" in report
        assert "old_testament" in report
        assert "new_testament" in report
        assert report["total_references"] > 0

    def test_author_coverage(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        coverage = CoverageReport(rag_instance)
        report = coverage.author_coverage()

        assert "total_sections" in report
        assert "authors" in report
        assert len(report["authors"]) > 0


class TestTopicHeatmap:
    def test_generate_heatmap_data(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        heatmap = TopicHeatmap(rag_instance)
        data = heatmap.generate_heatmap_data()

        assert "by_author" in data
        assert "by_period" in data
        assert "topics" in data
        assert "authors" in data
        assert len(data["topics"]) > 0

    def test_get_top_authors_for_topic(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        heatmap = TopicHeatmap(rag_instance)
        authors = heatmap.get_top_authors_for_topic("christology", n=5)

        assert isinstance(authors, list)

    def test_get_author_profile(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        heatmap = TopicHeatmap(rag_instance)
        data = heatmap.generate_heatmap_data()

        if data["authors"]:
            first_author = data["authors"][0]
            profile = heatmap.get_author_profile(first_author)
            assert "author" in profile
            assert "topics" in profile


class TestEnhancedPatrologiaRAG:
    def test_cached_search(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        enhanced = EnhancedPatrologiaRAG(rag_instance)
        enhanced.cache.clear()

        results1 = enhanced.cached_search("Trinity", n_results=5)
        assert results1.get("from_cache") is False

        results2 = enhanced.cached_search("Trinity", n_results=5)
        assert results2.get("from_cache") is True

    def test_enhanced_search_with_timeline(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        enhanced = EnhancedPatrologiaRAG(rag_instance)
        results = enhanced.enhanced_search("grace", n_results=5, include_timeline=True)

        assert "timeline" in results
        assert results["timeline"]["topic"] == "grace"

    def test_enhanced_search_with_cross_refs(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        enhanced = EnhancedPatrologiaRAG(rag_instance)
        results = enhanced.enhanced_search("baptism", n_results=5, include_cross_refs=True)

        assert "cross_references" in results

    def test_save_and_retrieve_search(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        enhanced = EnhancedPatrologiaRAG(rag_instance)
        results = enhanced.cached_search("incarnation")

        search_id = enhanced.save_current_search("incarnation", results, "Test Incarnation")
        saved = enhanced.saved_searches.get_search(search_id)

        assert saved is not None
        assert saved["name"] == "Test Incarnation"

        enhanced.saved_searches.delete_search(search_id)

    def test_get_full_statistics(self, rag_instance):
        if rag_instance is None:
            pytest.skip("RAG not initialized")

        enhanced = EnhancedPatrologiaRAG(rag_instance)
        stats = enhanced.get_full_statistics()

        assert "vector_store_count" in stats
        assert "bible_coverage" in stats
        assert "author_coverage" in stats
        assert "topic_heatmap" in stats


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
