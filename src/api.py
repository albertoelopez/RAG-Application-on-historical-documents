#!/usr/bin/env python3

import json
from pathlib import Path
from typing import Optional, List
from datetime import datetime

try:
    from fastapi import FastAPI, HTTPException, Query, BackgroundTasks, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse, HTMLResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False
    print("Warning: FastAPI not installed. Run: pip install fastapi uvicorn")

from rag_system import PatrologiaRAG

try:
    from observability import trace_query, get_observability_stats, get_recent_queries
    OBSERVABILITY_AVAILABLE = True
except ImportError:
    OBSERVABILITY_AVAILABLE = False

try:
    from caching import rag_cache
    CACHING_AVAILABLE = True
except ImportError:
    CACHING_AVAILABLE = False

try:
    from feedback import record_feedback, get_feedback_stats, FeedbackType
    FEEDBACK_AVAILABLE = True
except ImportError:
    FEEDBACK_AVAILABLE = False

try:
    from rate_limiter import RateLimitMiddleware, rate_limiter
    RATE_LIMITER_AVAILABLE = True
except ImportError:
    RATE_LIMITER_AVAILABLE = False
from enhanced_features import (
    EnhancedPatrologiaRAG,
    QueryCache,
    SavedSearches,
    CrossReferenceSearch,
    TimelineView,
    SimilarPassages,
    CouncilTagger,
    ControversyMapper,
    CoverageReport,
    TopicHeatmap,
    ExportManager,
    COUNCILS,
    CONTROVERSIES
)

try:
    from rag_enhanced import EnhancedRAG, QueryExpander
    ENHANCED_RAG_AVAILABLE = True
except ImportError:
    ENHANCED_RAG_AVAILABLE = False

try:
    from query_enhancement import expand_query, get_search_queries, query_expander
    QUERY_ENHANCEMENT_AVAILABLE = True
except ImportError:
    QUERY_ENHANCEMENT_AVAILABLE = False

try:
    from hyde import generate_hypothetical_document, generate_multiple_hypotheticals, HyDEGenerator
    HYDE_AVAILABLE = True
except ImportError:
    HYDE_AVAILABLE = False

try:
    from embedding_config import get_available_models, get_recommended_config, embedding_manager
    EMBEDDING_CONFIG_AVAILABLE = True
except ImportError:
    EMBEDDING_CONFIG_AVAILABLE = False

BASE_DIR = Path(__file__).parent.parent


class SearchRequest(BaseModel):
    query: str
    n_results: int = 10
    filter_author: Optional[str] = None
    filter_period: Optional[str] = None
    filter_topic: Optional[str] = None
    include_timeline: bool = False
    include_cross_refs: bool = False


class SaveSearchRequest(BaseModel):
    query: str
    name: Optional[str] = None


class ExportRequest(BaseModel):
    query: str
    format: str = "markdown"
    filename: Optional[str] = None


class SimilarRequest(BaseModel):
    text: str
    n_results: int = 10
    exclude_same_work: bool = True


class CrossRefRequest(BaseModel):
    topic_or_verse: str
    n_per_author: int = 3


class TimelineRequest(BaseModel):
    topic: str
    n_results: int = 20


class HybridSearchRequest(BaseModel):
    query: str
    n_results: int = 10
    use_reranking: bool = True
    use_query_expansion: bool = True
    semantic_weight: float = 0.7
    bm25_weight: float = 0.3


class EnhancedSearchRequest(BaseModel):
    query: str
    n_results: int = 10
    use_reranking: bool = True
    use_query_expansion: bool = True
    use_hyde: bool = False
    initial_k: int = 50
    author_filter: Optional[str] = None
    work_filter: Optional[str] = None


class HyDERequest(BaseModel):
    query: str
    n_results: int = 10
    num_hypotheticals: int = 1


class QueryExpansionRequest(BaseModel):
    query: str
    author_filter: Optional[str] = None
    work_filter: Optional[str] = None


class FeedbackRequest(BaseModel):
    query: str
    result_id: str
    result_rank: int
    feedback_type: str
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    comment: Optional[str] = None


def create_app() -> "FastAPI":
    if not FASTAPI_AVAILABLE:
        raise ImportError("FastAPI is required. Install with: pip install fastapi uvicorn")

    app = FastAPI(
        title="Patrologia RAG API",
        description="REST API for searching Church Fathers writings",
        version="1.0.0"
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if RATE_LIMITER_AVAILABLE:
        app.add_middleware(RateLimitMiddleware)

    static_dir = BASE_DIR / "src" / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/ui", response_class=HTMLResponse)
    async def serve_ui():
        index_path = static_dir / "index.html"
        if index_path.exists():
            return index_path.read_text()
        return HTMLResponse("<h1>UI not found</h1>", status_code=404)

    rag = PatrologiaRAG()
    rag.init_chroma()
    rag.load_model()
    rag.load_indices()

    enhanced = EnhancedPatrologiaRAG(rag)

    hybrid_rag = None
    if ENHANCED_RAG_AVAILABLE:
        try:
            hybrid_rag = EnhancedRAG(use_reranker=True, use_bm25=True)
            hybrid_rag.build_bm25_index()
            print("Hybrid RAG with reranking initialized")
        except Exception as e:
            print(f"Warning: Could not initialize hybrid RAG: {e}")

    @app.get("/")
    async def root():
        return {
            "name": "Patrologia RAG API",
            "version": "1.1.0",
            "features": {
                "reranking": hybrid_rag is not None and hybrid_rag.reranker is not None,
                "hybrid_search": hybrid_rag is not None and hybrid_rag.bm25 is not None
            },
            "endpoints": {
                "search": "/api/search",
                "hybrid": "/api/hybrid",
                "semantic": "/api/semantic",
                "bible": "/api/bible/{reference}",
                "topic": "/api/topic/{topic}",
                "timeline": "/api/timeline",
                "cross-refs": "/api/cross-refs",
                "similar": "/api/similar",
                "councils": "/api/councils",
                "controversies": "/api/controversies",
                "coverage": "/api/coverage",
                "heatmap": "/api/heatmap",
                "stats": "/api/stats",
                "saved": "/api/saved",
                "export": "/api/export",
                "eval": "/api/eval"
            }
        }

    @app.post("/api/search")
    async def search(request: SearchRequest):
        try:
            results = enhanced.enhanced_search(
                request.query,
                n_results=request.n_results,
                include_timeline=request.include_timeline,
                include_cross_refs=request.include_cross_refs
            )
            return results
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/semantic")
    async def semantic_search(
        q: str = Query(..., description="Search query"),
        n: int = Query(10, description="Number of results"),
        author: Optional[str] = Query(None, description="Filter by author"),
        period: Optional[str] = Query(None, description="Filter by period"),
        topic: Optional[str] = Query(None, description="Filter by topic")
    ):
        try:
            results = rag.semantic_search(
                q,
                n_results=n,
                filter_author=author,
                filter_period=period,
                filter_topic=topic
            )
            return {"query": q, "results": results, "count": len(results)}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/hybrid")
    async def hybrid_search(request: HybridSearchRequest):
        if not hybrid_rag:
            raise HTTPException(status_code=503, detail="Hybrid search not available")
        try:
            results = hybrid_rag.hybrid_search(
                request.query,
                n_results=request.n_results,
                semantic_weight=request.semantic_weight,
                bm25_weight=request.bm25_weight,
                use_query_expansion=request.use_query_expansion,
                use_reranking=request.use_reranking
            )
            formatted = []
            for r in results:
                formatted.append({
                    "id": r.get("id"),
                    "author": r.get("metadata", {}).get("author"),
                    "work": r.get("metadata", {}).get("work"),
                    "chapter": r.get("metadata", {}).get("chapter"),
                    "text": r.get("text", "")[:500],
                    "score": r.get("rerank_score", r.get("hybrid_score", 0)),
                    "semantic_score": r.get("semantic_score", 0),
                    "bm25_score": r.get("bm25_score", 0)
                })
            return {
                "query": request.query,
                "config": {
                    "reranking": request.use_reranking,
                    "query_expansion": request.use_query_expansion,
                    "semantic_weight": request.semantic_weight,
                    "bm25_weight": request.bm25_weight
                },
                "results": formatted,
                "count": len(formatted)
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/hybrid")
    async def hybrid_search_get(
        q: str = Query(..., description="Search query"),
        n: int = Query(10, description="Number of results"),
        rerank: bool = Query(True, description="Use reranking"),
        expand: bool = Query(True, description="Use query expansion")
    ):
        if not hybrid_rag:
            raise HTTPException(status_code=503, detail="Hybrid search not available")
        try:
            results = hybrid_rag.hybrid_search(
                q, n_results=n, use_query_expansion=expand, use_reranking=rerank
            )
            formatted = [{
                "author": r.get("metadata", {}).get("author"),
                "work": r.get("metadata", {}).get("work"),
                "chapter": r.get("metadata", {}).get("chapter"),
                "text": r.get("text", "")[:300],
                "score": r.get("rerank_score", r.get("hybrid_score", 0))
            } for r in results]
            return {"query": q, "results": formatted, "count": len(formatted)}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/bible/{reference}")
    async def bible_search(reference: str):
        try:
            results = rag.search_by_bible_reference(reference)
            return {
                "reference": reference,
                "results": results,
                "count": len(results)
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/topic/{topic}")
    async def topic_search(topic: str, n: int = Query(10)):
        try:
            results = rag.search_by_topic(topic, n_results=n)
            return {"topic": topic, "results": results, "count": len(results)}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/timeline")
    async def timeline_search(request: TimelineRequest):
        try:
            results = enhanced.timeline.chronological_search(
                request.topic,
                n_results=request.n_results
            )
            return results
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/timeline/{topic}")
    async def timeline_get(topic: str, n: int = Query(20)):
        try:
            results = enhanced.timeline.chronological_search(topic, n_results=n)
            return results
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/doctrine/{doctrine}")
    async def doctrine_development(doctrine: str):
        try:
            results = enhanced.timeline.doctrine_development(doctrine)
            return results
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/cross-refs")
    async def cross_references(request: CrossRefRequest):
        try:
            results = enhanced.cross_ref.find_cross_references(
                request.topic_or_verse,
                n_per_author=request.n_per_author
            )
            return results
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/cross-refs/{topic}")
    async def cross_refs_get(topic: str, n: int = Query(3)):
        try:
            results = enhanced.cross_ref.find_cross_references(topic, n_per_author=n)
            return results
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/similar")
    async def similar_passages(request: SimilarRequest):
        try:
            results = enhanced.similar.find_similar(
                request.text,
                n_results=request.n_results,
                exclude_same_work=request.exclude_same_work
            )
            return {"text_excerpt": request.text[:100], "results": results}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/similar/{section_id}")
    async def similar_by_id(section_id: str, n: int = Query(10)):
        try:
            results = enhanced.similar.find_similar_by_id(section_id, n_results=n)
            return {"section_id": section_id, "results": results}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/councils")
    async def list_councils():
        return {
            "councils": enhanced.councils.list_councils(),
            "count": len(COUNCILS)
        }

    @app.get("/api/councils/{council_id}")
    async def get_council(council_id: str):
        council = enhanced.councils.get_council_info(council_id)
        if not council:
            raise HTTPException(status_code=404, detail="Council not found")
        return council

    @app.get("/api/controversies")
    async def list_controversies():
        return {
            "controversies": enhanced.controversies.list_controversies(),
            "count": len(CONTROVERSIES)
        }

    @app.get("/api/controversies/{controversy_id}")
    async def get_controversy(controversy_id: str):
        controversy = enhanced.controversies.get_controversy_info(controversy_id)
        if not controversy:
            raise HTTPException(status_code=404, detail="Controversy not found")
        return controversy

    @app.get("/api/author/{author}/influences")
    async def author_influences(author: str):
        try:
            network = enhanced.citations.get_influence_network(author)
            return network
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/coverage")
    async def coverage_report():
        try:
            return {
                "bible": enhanced.coverage.bible_book_coverage(),
                "authors": enhanced.coverage.author_coverage()
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/coverage/bible")
    async def bible_coverage():
        try:
            return enhanced.coverage.bible_book_coverage()
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/coverage/authors")
    async def author_coverage():
        try:
            return enhanced.coverage.author_coverage()
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/heatmap")
    async def topic_heatmap():
        try:
            return enhanced.heatmap.generate_heatmap_data()
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/heatmap/topic/{topic}")
    async def top_authors_for_topic(topic: str, n: int = Query(10)):
        try:
            authors = enhanced.heatmap.get_top_authors_for_topic(topic, n)
            return {"topic": topic, "top_authors": authors}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/heatmap/author/{author}")
    async def author_profile(author: str):
        try:
            profile = enhanced.heatmap.get_author_profile(author)
            return profile
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/stats")
    async def statistics():
        try:
            return enhanced.get_full_statistics()
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/saved")
    async def list_saved_searches():
        return {
            "searches": enhanced.saved_searches.list_searches(),
            "count": len(enhanced.saved_searches.searches)
        }

    @app.post("/api/saved")
    async def save_search(request: SaveSearchRequest):
        try:
            results = enhanced.cached_search(request.query)
            search_id = enhanced.save_current_search(request.query, results, request.name)
            return {"id": search_id, "message": "Search saved successfully"}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/saved/{search_id}")
    async def get_saved_search(search_id: str):
        saved = enhanced.saved_searches.get_search(search_id)
        if not saved:
            raise HTTPException(status_code=404, detail="Saved search not found")
        return saved

    @app.delete("/api/saved/{search_id}")
    async def delete_saved_search(search_id: str):
        if enhanced.saved_searches.delete_search(search_id):
            return {"message": "Search deleted successfully"}
        raise HTTPException(status_code=404, detail="Saved search not found")

    @app.post("/api/export")
    async def export_results(request: ExportRequest):
        try:
            results = enhanced.cached_search(request.query)
            filename = request.filename or f"export_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

            if request.format == "markdown":
                filepath = enhanced.export.export_to_markdown(results, filename)
            elif request.format == "json":
                filepath = enhanced.export.export_to_json(results, filename)
            elif request.format == "html":
                filepath = enhanced.export.export_to_html(results, filename)
            else:
                raise HTTPException(status_code=400, detail="Invalid format. Use: markdown, json, html")

            return {"filepath": str(filepath), "format": request.format}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/export/download/{filename}")
    async def download_export(filename: str):
        exports_dir = BASE_DIR / "exports"
        for ext in ['.md', '.json', '.html']:
            filepath = exports_dir / f"{filename}{ext}"
            if filepath.exists():
                return FileResponse(filepath)

        filepath = exports_dir / filename
        if filepath.exists():
            return FileResponse(filepath)

        raise HTTPException(status_code=404, detail="Export file not found")

    @app.post("/api/cache/clear")
    async def clear_cache():
        enhanced.cache.clear()
        return {"message": "Cache cleared successfully"}

    @app.get("/api/eval")
    async def get_eval_status():
        try:
            from rag_eval import RAGEvaluator, DataQualityAuditor
            evaluator = RAGEvaluator(use_reranker=hybrid_rag is not None)
            auditor = DataQualityAuditor()
            audit = auditor.audit_author_coverage()
            return {
                "status": "available",
                "collection_size": evaluator.collection.count(),
                "coverage": audit["coverage"],
                "missing_works": audit["missing"]
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    @app.post("/api/eval/run")
    async def run_evaluation(background_tasks: BackgroundTasks):
        try:
            from rag_eval import RAGEvaluator, GROUND_TRUTH_TEST_CASES
            evaluator = RAGEvaluator(use_reranker=hybrid_rag is not None)
            report = evaluator.run_full_evaluation(use_reranking=hybrid_rag is not None)
            return {
                "status": "completed",
                "summary": report["summary"],
                "metrics": report["metrics"],
                "by_category": report["by_category"]
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/feedback")
    async def submit_feedback(request: FeedbackRequest):
        if not FEEDBACK_AVAILABLE:
            raise HTTPException(status_code=503, detail="Feedback system not available")
        try:
            result = record_feedback(
                query=request.query,
                result_id=request.result_id,
                result_rank=request.result_rank,
                feedback_type=request.feedback_type,
                user_id=request.user_id,
                session_id=request.session_id,
                comment=request.comment
            )
            return {"status": "recorded", "feedback": result}
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/feedback/stats")
    async def feedback_statistics():
        if not FEEDBACK_AVAILABLE:
            raise HTTPException(status_code=503, detail="Feedback system not available")
        return get_feedback_stats()

    @app.get("/api/observability/stats")
    async def observability_statistics():
        if not OBSERVABILITY_AVAILABLE:
            raise HTTPException(status_code=503, detail="Observability not available")
        return get_observability_stats()

    @app.get("/api/observability/queries")
    async def recent_queries(limit: int = Query(100, le=500)):
        if not OBSERVABILITY_AVAILABLE:
            raise HTTPException(status_code=503, detail="Observability not available")
        return {"queries": get_recent_queries(limit)}

    @app.get("/api/cache/stats")
    async def cache_statistics():
        if not CACHING_AVAILABLE:
            return {"status": "not available", "backend": "none"}
        return rag_cache.stats()

    @app.get("/api/rate-limit/status")
    async def rate_limit_status(request: Request):
        if not RATE_LIMITER_AVAILABLE:
            return {"status": "not available"}
        client_id = request.client.host if request.client else "unknown"
        return rate_limiter.get_client_stats(client_id)

    @app.post("/api/search/enhanced")
    async def enhanced_search_endpoint(request: EnhancedSearchRequest):
        if not hybrid_rag:
            raise HTTPException(status_code=503, detail="Enhanced search not available")
        try:
            query = request.query

            if QUERY_ENHANCEMENT_AVAILABLE and request.use_query_expansion:
                enhanced = expand_query(query)
                query = enhanced.expanded
                expansion_info = {
                    "original": request.query,
                    "expanded": enhanced.expanded,
                    "terms_added": enhanced.terms_added,
                    "concepts_detected": enhanced.detected_concepts
                }
            else:
                expansion_info = None

            hyde_info = None
            if HYDE_AVAILABLE and request.use_hyde:
                hyde_result = generate_hypothetical_document(request.query)
                hyde_info = {
                    "hypothetical_document": hyde_result.hypothetical_document,
                    "method": hyde_result.method,
                    "concepts": hyde_result.concepts_detected
                }

            results = hybrid_rag.hybrid_search(
                query,
                n_results=request.n_results,
                use_query_expansion=False,
                use_reranking=request.use_reranking
            )

            formatted = [{
                "id": r.get("id"),
                "author": r.get("metadata", {}).get("author"),
                "work": r.get("metadata", {}).get("work"),
                "text": r.get("text", "")[:500],
                "score": r.get("rerank_score") or r.get("hybrid_score", 0)
            } for r in results]

            return {
                "query": request.query,
                "results": formatted,
                "count": len(formatted),
                "enhancements": {
                    "query_expansion": expansion_info,
                    "hyde": hyde_info,
                    "reranking_used": request.use_reranking
                }
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/hyde")
    async def hyde_search(request: HyDERequest):
        if not HYDE_AVAILABLE:
            raise HTTPException(status_code=503, detail="HyDE not available")
        try:
            if request.num_hypotheticals == 1:
                hyde_result = generate_hypothetical_document(request.query)
                hypotheticals = [hyde_result]
            else:
                hypotheticals = generate_multiple_hypotheticals(request.query, request.num_hypotheticals)

            return {
                "query": request.query,
                "hypothetical_documents": [
                    {
                        "text": h.hypothetical_document,
                        "method": h.method,
                        "concepts": h.concepts_detected
                    } for h in hypotheticals
                ]
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/query/expand")
    async def expand_query_endpoint(request: QueryExpansionRequest):
        if not QUERY_ENHANCEMENT_AVAILABLE:
            raise HTTPException(status_code=503, detail="Query enhancement not available")
        try:
            result = get_search_queries(
                request.query,
                author=request.author_filter,
                work=request.work_filter
            )
            return result
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/query/expand")
    async def expand_query_get(
        q: str = Query(..., description="Query to expand"),
        author: Optional[str] = Query(None, description="Author filter")
    ):
        if not QUERY_ENHANCEMENT_AVAILABLE:
            raise HTTPException(status_code=503, detail="Query enhancement not available")
        try:
            result = get_search_queries(q, author=author)
            return result
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/embedding/models")
    async def list_embedding_models():
        if not EMBEDDING_CONFIG_AVAILABLE:
            return {"models": [], "current": "all-MiniLM-L6-v2"}
        return {
            "models": get_available_models(),
            "current": embedding_manager.config.model_name,
            "current_info": embedding_manager.get_model_info()
        }

    @app.get("/api/embedding/config")
    async def get_embedding_config():
        if not EMBEDDING_CONFIG_AVAILABLE:
            return {"available": False}
        return {
            "available": True,
            "model": embedding_manager.config.model_name,
            "model_info": embedding_manager.get_model_info(),
            "retrieval_config": {
                "initial_k": embedding_manager.config.retrieval.initial_k,
                "rerank_k": embedding_manager.config.retrieval.rerank_k,
                "use_reranking": embedding_manager.config.retrieval.use_reranking,
                "use_hybrid_search": embedding_manager.config.retrieval.use_hybrid_search,
                "use_hyde": embedding_manager.config.retrieval.use_hyde,
                "use_query_expansion": embedding_manager.config.retrieval.use_query_expansion
            }
        }

    @app.get("/api/health")
    async def health_check():
        return {
            "status": "healthy",
            "features": {
                "observability": OBSERVABILITY_AVAILABLE,
                "caching": CACHING_AVAILABLE,
                "feedback": FEEDBACK_AVAILABLE,
                "rate_limiting": RATE_LIMITER_AVAILABLE,
                "hybrid_search": hybrid_rag is not None,
                "query_enhancement": QUERY_ENHANCEMENT_AVAILABLE,
                "hyde": HYDE_AVAILABLE,
                "embedding_config": EMBEDDING_CONFIG_AVAILABLE
            }
        }

    return app


app = create_app() if FASTAPI_AVAILABLE else None


def run_server(host: str = "0.0.0.0", port: int = 8000):
    if not FASTAPI_AVAILABLE:
        print("FastAPI is required. Install with: pip install fastapi uvicorn")
        return

    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()
