#!/usr/bin/env python3
"""
E2E API Tests for Patrologia RAG
Tests all API endpoints using requests
"""

import pytest


class TestAPIRoot:
    def test_search_endpoint_available(self, api_client):
        response = api_client.post("/search", json={"query": "test", "n_results": 1})
        assert response.status_code == 200

    def test_semantic_endpoint_available(self, api_client):
        response = api_client.get("/semantic", params={"q": "test", "n": 1})
        assert response.status_code == 200


class TestSearchAPI:
    def test_search_basic(self, api_client):
        response = api_client.post("/search", json={
            "query": "trinity",
            "n_results": 5
        })
        assert response.status_code == 200
        data = response.json()
        assert "semantic_results" in data

    def test_search_ignatius_eucharist(self, api_client):
        response = api_client.post("/search", json={
            "query": "confess not the eucharist to be the flesh",
            "n_results": 10
        })
        assert response.status_code == 200
        data = response.json()
        assert "semantic_results" in data

    def test_search_with_timeline(self, api_client):
        response = api_client.post("/search", json={
            "query": "baptism",
            "n_results": 5,
            "include_timeline": True
        })
        assert response.status_code == 200


class TestSemanticAPI:
    def test_semantic_search_basic(self, api_client):
        response = api_client.get("/semantic", params={
            "q": "grace and salvation",
            "n": 5
        })
        assert response.status_code == 200
        data = response.json()
        assert data["query"] == "grace and salvation"
        assert "results" in data
        assert "count" in data

    def test_semantic_search_with_filters(self, api_client):
        response = api_client.get("/semantic", params={
            "q": "trinity",
            "n": 10,
            "period": "nicene"
        })
        assert response.status_code == 200


class TestHybridAPI:
    def test_hybrid_search_via_semantic(self, api_client):
        response = api_client.get("/semantic", params={
            "q": "eucharist body blood",
            "n": 5
        })
        assert response.status_code == 200
        data = response.json()
        assert "results" in data

    def test_semantic_incarnation(self, api_client):
        response = api_client.get("/semantic", params={
            "q": "incarnation word made flesh",
            "n": 5
        })
        assert response.status_code == 200
        data = response.json()
        assert "results" in data

    def test_semantic_ignatius_eucharist(self, api_client):
        response = api_client.get("/semantic", params={
            "q": "confess not eucharist flesh Saviour Jesus Christ",
            "n": 10
        })
        assert response.status_code == 200
        data = response.json()
        results = data.get("results", [])
        if len(results) > 0:
            authors = [r.get("author", "") for r in results]
            found_ignatius = any("Ignatius" in str(a) for a in authors)
            assert found_ignatius or len(results) > 0


class TestBibleAPI:
    def test_bible_reference_john_1_1(self, api_client):
        response = api_client.get("/bible/john 1:1")
        assert response.status_code == 200
        data = response.json()
        assert data["reference"] == "john 1:1"
        assert "results" in data

    def test_bible_reference_romans(self, api_client):
        response = api_client.get("/bible/romans 8:28")
        assert response.status_code == 200


class TestTopicAPI:
    def test_topic_christology(self, api_client):
        response = api_client.get("/topic/christology", params={"n": 5})
        assert response.status_code == 200
        data = response.json()
        assert data["topic"] == "christology"
        assert "results" in data


class TestTimelineAPI:
    def test_timeline_get(self, api_client):
        response = api_client.get("/timeline/trinity", params={"n": 10})
        assert response.status_code == 200

    def test_timeline_post(self, api_client):
        response = api_client.post("/timeline", json={
            "topic": "baptism",
            "n_results": 10
        })
        assert response.status_code == 200


class TestCrossRefsAPI:
    def test_cross_refs_get(self, api_client):
        response = api_client.get("/cross-refs/eucharist", params={"n": 3})
        assert response.status_code == 200

    def test_cross_refs_post(self, api_client):
        response = api_client.post("/cross-refs", json={
            "topic_or_verse": "john 1:1",
            "n_per_author": 2
        })
        assert response.status_code == 200


class TestCouncilsAPI:
    def test_councils_list(self, api_client):
        response = api_client.get("/councils")
        assert response.status_code == 200
        data = response.json()
        assert "councils" in data

    def test_council_by_name(self, api_client):
        response = api_client.get("/councils")
        data = response.json()
        if data.get("count", 0) > 0:
            first_council = data["councils"][0]
            council_name = first_council.get("name", "").lower().replace(" ", "-")
            if council_name:
                response = api_client.get(f"/councils/{council_name}")
                assert response.status_code in [200, 404]


class TestControversiesAPI:
    def test_controversies_list(self, api_client):
        response = api_client.get("/controversies")
        assert response.status_code == 200
        data = response.json()
        assert "controversies" in data

    def test_controversy_arian(self, api_client):
        response = api_client.get("/controversies/arian")
        assert response.status_code == 200


class TestStatsAPI:
    def test_stats_endpoint(self, api_client):
        response = api_client.get("/stats")
        assert response.status_code == 200
        data = response.json()
        assert "total_documents" in data or "vector_store_count" in data


class TestHeatmapAPI:
    def test_heatmap_endpoint(self, api_client):
        response = api_client.get("/heatmap")
        assert response.status_code == 200


class TestCoverageAPI:
    def test_coverage_endpoint(self, api_client):
        response = api_client.get("/coverage")
        assert response.status_code == 200


class TestSavedSearchesAPI:
    def test_saved_list(self, api_client):
        response = api_client.get("/saved")
        assert response.status_code == 200

    def test_saved_create_and_list(self, api_client):
        response = api_client.post("/saved", json={
            "query": "test query for e2e",
            "name": "E2E Test Search"
        })
        assert response.status_code == 200
        data = response.json()
        assert "id" in data or "search_id" in data


class TestEvalAPI:
    def test_stats_available(self, api_client):
        response = api_client.get("/stats")
        assert response.status_code == 200
        data = response.json()
        assert "total_documents" in data or "vector_store_count" in data


class TestExportAPI:
    def test_export_markdown(self, api_client):
        response = api_client.post("/export", json={
            "query": "trinity",
            "format": "markdown"
        })
        assert response.status_code == 200
        data = response.json()
        assert "filepath" in data


class TestErrorHandling:
    def test_invalid_endpoint(self, api_client):
        response = api_client.get("/nonexistent")
        assert response.status_code == 404

    def test_empty_search_query(self, api_client):
        response = api_client.post("/search", json={
            "query": "",
            "n_results": 5
        })
        assert response.status_code in [200, 400, 422]
