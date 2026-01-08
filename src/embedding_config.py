#!/usr/bin/env python3
import os
from typing import List, Dict, Optional, Any, Callable
from dataclasses import dataclass, field
from enum import Enum


class EmbeddingModel(Enum):
    MINILM = "all-MiniLM-L6-v2"
    MPNET = "all-mpnet-base-v2"
    BGE_SMALL = "BAAI/bge-small-en-v1.5"
    BGE_BASE = "BAAI/bge-base-en-v1.5"
    BGE_LARGE = "BAAI/bge-large-en-v1.5"
    E5_SMALL = "intfloat/e5-small-v2"
    E5_BASE = "intfloat/e5-base-v2"
    E5_LARGE = "intfloat/e5-large-v2"


@dataclass
class ModelInfo:
    name: str
    dimensions: int
    max_sequence_length: int
    requires_prefix: bool = False
    query_prefix: str = ""
    document_prefix: str = ""
    speed: str = "fast"
    quality: str = "good"


MODEL_REGISTRY: Dict[str, ModelInfo] = {
    "all-MiniLM-L6-v2": ModelInfo(
        name="all-MiniLM-L6-v2",
        dimensions=384,
        max_sequence_length=256,
        speed="very_fast",
        quality="good"
    ),
    "all-mpnet-base-v2": ModelInfo(
        name="all-mpnet-base-v2",
        dimensions=768,
        max_sequence_length=384,
        speed="fast",
        quality="very_good"
    ),
    "BAAI/bge-small-en-v1.5": ModelInfo(
        name="BAAI/bge-small-en-v1.5",
        dimensions=384,
        max_sequence_length=512,
        requires_prefix=True,
        query_prefix="Represent this sentence for searching relevant passages: ",
        speed="fast",
        quality="very_good"
    ),
    "BAAI/bge-base-en-v1.5": ModelInfo(
        name="BAAI/bge-base-en-v1.5",
        dimensions=768,
        max_sequence_length=512,
        requires_prefix=True,
        query_prefix="Represent this sentence for searching relevant passages: ",
        speed="medium",
        quality="excellent"
    ),
    "BAAI/bge-large-en-v1.5": ModelInfo(
        name="BAAI/bge-large-en-v1.5",
        dimensions=1024,
        max_sequence_length=512,
        requires_prefix=True,
        query_prefix="Represent this sentence for searching relevant passages: ",
        speed="slow",
        quality="excellent"
    ),
    "intfloat/e5-small-v2": ModelInfo(
        name="intfloat/e5-small-v2",
        dimensions=384,
        max_sequence_length=512,
        requires_prefix=True,
        query_prefix="query: ",
        document_prefix="passage: ",
        speed="fast",
        quality="very_good"
    ),
    "intfloat/e5-base-v2": ModelInfo(
        name="intfloat/e5-base-v2",
        dimensions=768,
        max_sequence_length=512,
        requires_prefix=True,
        query_prefix="query: ",
        document_prefix="passage: ",
        speed="medium",
        quality="excellent"
    ),
    "intfloat/e5-large-v2": ModelInfo(
        name="intfloat/e5-large-v2",
        dimensions=1024,
        max_sequence_length=512,
        requires_prefix=True,
        query_prefix="query: ",
        document_prefix="passage: ",
        speed="slow",
        quality="excellent"
    ),
}


@dataclass
class RetrievalConfig:
    initial_k: int = 50
    rerank_k: int = 10
    use_reranking: bool = True
    use_hybrid_search: bool = True
    hybrid_alpha: float = 0.7
    use_hyde: bool = False
    use_query_expansion: bool = True
    use_multi_query: bool = False
    num_query_variants: int = 3


@dataclass
class EmbeddingConfig:
    model_name: str = "BAAI/bge-base-en-v1.5"
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)

    @property
    def model_info(self) -> ModelInfo:
        return MODEL_REGISTRY.get(
            self.model_name,
            MODEL_REGISTRY["all-MiniLM-L6-v2"]
        )

    def prepare_query(self, query: str) -> str:
        info = self.model_info
        if info.requires_prefix and info.query_prefix:
            return f"{info.query_prefix}{query}"
        return query

    def prepare_document(self, document: str) -> str:
        info = self.model_info
        if info.requires_prefix and info.document_prefix:
            return f"{info.document_prefix}{document}"
        return document


class EmbeddingManager:
    def __init__(self, config: Optional[EmbeddingConfig] = None):
        self.config = config or EmbeddingConfig()
        self._model = None
        self._model_name = None

    def _load_model(self):
        if self._model is None or self._model_name != self.config.model_name:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.config.model_name)
            self._model_name = self.config.model_name
        return self._model

    def embed_query(self, query: str) -> List[float]:
        model = self._load_model()
        prepared = self.config.prepare_query(query)
        embedding = model.encode(prepared, convert_to_numpy=True)
        return embedding.tolist()

    def embed_document(self, document: str) -> List[float]:
        model = self._load_model()
        prepared = self.config.prepare_document(document)
        embedding = model.encode(prepared, convert_to_numpy=True)
        return embedding.tolist()

    def embed_documents(self, documents: List[str], batch_size: int = 32) -> List[List[float]]:
        model = self._load_model()
        prepared = [self.config.prepare_document(doc) for doc in documents]
        embeddings = model.encode(prepared, batch_size=batch_size, convert_to_numpy=True)
        return embeddings.tolist()

    def get_model_info(self) -> Dict[str, Any]:
        info = self.config.model_info
        return {
            "model_name": info.name,
            "dimensions": info.dimensions,
            "max_sequence_length": info.max_sequence_length,
            "requires_prefix": info.requires_prefix,
            "speed": info.speed,
            "quality": info.quality
        }


def get_recommended_config(priority: str = "balanced") -> EmbeddingConfig:
    configs = {
        "speed": EmbeddingConfig(
            model_name="all-MiniLM-L6-v2",
            retrieval=RetrievalConfig(
                initial_k=30,
                rerank_k=10,
                use_hyde=False,
                use_query_expansion=True
            )
        ),
        "quality": EmbeddingConfig(
            model_name="BAAI/bge-large-en-v1.5",
            retrieval=RetrievalConfig(
                initial_k=100,
                rerank_k=15,
                use_hyde=True,
                use_query_expansion=True,
                use_multi_query=True
            )
        ),
        "balanced": EmbeddingConfig(
            model_name="BAAI/bge-base-en-v1.5",
            retrieval=RetrievalConfig(
                initial_k=50,
                rerank_k=10,
                use_hyde=False,
                use_query_expansion=True
            )
        )
    }
    return configs.get(priority, configs["balanced"])


def get_available_models() -> List[Dict[str, Any]]:
    return [
        {
            "id": name,
            "dimensions": info.dimensions,
            "speed": info.speed,
            "quality": info.quality,
            "requires_prefix": info.requires_prefix
        }
        for name, info in MODEL_REGISTRY.items()
    ]


embedding_config = EmbeddingConfig()
embedding_manager = EmbeddingManager(embedding_config)
