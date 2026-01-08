#!/usr/bin/env python3
"""
Enhanced RAG System for Patrologia
Implements: Reranking, Hybrid Search (Semantic + BM25), Query Expansion
"""

import json
import math
import re
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
from collections import Counter
from dataclasses import dataclass
import hashlib

try:
    import chromadb
    from sentence_transformers import SentenceTransformer, CrossEncoder
    import numpy as np
    DEPS_AVAILABLE = True
except ImportError:
    DEPS_AVAILABLE = False

from bs4 import BeautifulSoup

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma_db"
EXTRACTED_DIR = BASE_DIR / "extracted" / "fathers"
OUTPUT_DIR = BASE_DIR / "output"


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus = []
        self.doc_freqs = Counter()
        self.doc_lens = []
        self.avg_doc_len = 0
        self.n_docs = 0
        self.idf = {}

    def fit(self, corpus: List[str]):
        self.corpus = corpus
        self.n_docs = len(corpus)
        self.doc_lens = []

        for doc in corpus:
            tokens = self._tokenize(doc)
            self.doc_lens.append(len(tokens))
            unique_tokens = set(tokens)
            for token in unique_tokens:
                self.doc_freqs[token] += 1

        self.avg_doc_len = sum(self.doc_lens) / self.n_docs if self.n_docs > 0 else 0

        for token, freq in self.doc_freqs.items():
            self.idf[token] = math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1)

    def _tokenize(self, text: str) -> List[str]:
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        return text.split()

    def score(self, query: str, doc_idx: int) -> float:
        query_tokens = self._tokenize(query)
        doc_tokens = self._tokenize(self.corpus[doc_idx])
        doc_len = self.doc_lens[doc_idx]

        token_counts = Counter(doc_tokens)
        score = 0.0

        for token in query_tokens:
            if token not in self.idf:
                continue

            tf = token_counts.get(token, 0)
            idf = self.idf[token]

            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_len)
            score += idf * numerator / denominator

        return score

    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        scores = [(i, self.score(query, i)) for i in range(self.n_docs)]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


class QueryExpander:
    THEOLOGICAL_SYNONYMS = {
        "eucharist": ["communion", "lord's supper", "body and blood", "real presence", "sacrament"],
        "trinity": ["triune", "three persons", "godhead", "father son spirit"],
        "baptism": ["christening", "immersion", "regeneration", "washing"],
        "salvation": ["redemption", "justification", "atonement", "soteriology"],
        "grace": ["divine favor", "unmerited", "charis"],
        "faith": ["belief", "trust", "pistis", "fides"],
        "heresy": ["heterodox", "false teaching", "error"],
        "incarnation": ["word made flesh", "enfleshed", "became man"],
        "resurrection": ["rising", "raised", "anastasis"],
        "virgin": ["theotokos", "mother of god", "mary", "blessed virgin"],
        "bishop": ["episcopos", "overseer", "shepherd"],
        "church": ["ecclesia", "body of christ", "bride of christ"],
        "scripture": ["bible", "word of god", "sacred writings"],
        "apostle": ["apostolic", "twelve", "sent ones"],
        "holy spirit": ["paraclete", "comforter", "pneuma"],
    }

    AUTHOR_ALIASES = {
        "augustine": ["augustine of hippo", "st augustine", "bishop of hippo"],
        "chrysostom": ["john chrysostom", "golden mouth"],
        "athanasius": ["athanasius of alexandria", "athanasius the great"],
        "jerome": ["st jerome", "hieronymus"],
        "basil": ["basil the great", "basil of caesarea"],
        "gregory": ["gregory nazianzen", "gregory of nazianzus", "gregory of nyssa"],
        "origen": ["origen of alexandria"],
        "tertullian": ["quintus septimius florens tertullianus"],
        "irenaeus": ["irenaeus of lyons", "st irenaeus"],
        "ignatius": ["ignatius of antioch", "st ignatius"],
        "cyprian": ["cyprian of carthage", "st cyprian"],
        "ambrose": ["ambrose of milan", "st ambrose"],
        "leo": ["leo the great", "pope leo"],
    }

    @classmethod
    def expand_query(cls, query: str) -> str:
        query_lower = query.lower()
        expansions = []

        for term, synonyms in cls.THEOLOGICAL_SYNONYMS.items():
            if term in query_lower:
                expansions.extend(synonyms[:2])

        for name, aliases in cls.AUTHOR_ALIASES.items():
            if name in query_lower:
                expansions.extend(aliases[:1])

        if expansions:
            return f"{query} {' '.join(expansions)}"
        return query


class EnhancedRAG:
    def __init__(self, use_reranker: bool = True, use_bm25: bool = True):
        if not DEPS_AVAILABLE:
            raise ImportError("Required dependencies not available")

        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = self.client.get_collection("patrologia")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        self.reranker = None
        if use_reranker:
            try:
                self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
                print("Reranker loaded: cross-encoder/ms-marco-MiniLM-L-6-v2")
            except Exception as e:
                print(f"Warning: Could not load reranker: {e}")

        self.bm25 = None
        self.bm25_ids = []
        self.use_bm25 = use_bm25

    def build_bm25_index(self):
        if not self.use_bm25:
            return

        print("Building BM25 index...")
        results = self.collection.get(
            limit=self.collection.count(),
            include=['documents']
        )

        self.bm25_ids = results['ids']
        self.bm25 = BM25()
        self.bm25.fit(results['documents'])
        print(f"BM25 index built with {len(self.bm25_ids)} documents")

    def semantic_search(self, query: str, n_results: int = 50) -> List[Dict]:
        query_embedding = self.model.encode([query])[0].tolist()

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )

        formatted = []
        if results['ids'] and results['ids'][0]:
            for i, doc_id in enumerate(results['ids'][0]):
                formatted.append({
                    'id': doc_id,
                    'text': results['documents'][0][i] if results['documents'] else '',
                    'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                    'semantic_score': 1 - results['distances'][0][i] if results['distances'] else 0
                })

        return formatted

    def bm25_search(self, query: str, n_results: int = 50) -> List[Dict]:
        if not self.bm25:
            return []

        bm25_results = self.bm25.search(query, top_k=n_results)

        formatted = []
        for idx, score in bm25_results:
            doc_id = self.bm25_ids[idx]

            doc_data = self.collection.get(ids=[doc_id], include=['documents', 'metadatas'])
            if doc_data['ids']:
                formatted.append({
                    'id': doc_id,
                    'text': doc_data['documents'][0] if doc_data['documents'] else '',
                    'metadata': doc_data['metadatas'][0] if doc_data['metadatas'] else {},
                    'bm25_score': score
                })

        return formatted

    def hybrid_search(
        self,
        query: str,
        n_results: int = 20,
        semantic_weight: float = 0.7,
        bm25_weight: float = 0.3,
        use_query_expansion: bool = True,
        use_reranking: bool = True
    ) -> List[Dict]:
        if use_query_expansion:
            expanded_query = QueryExpander.expand_query(query)
        else:
            expanded_query = query

        fetch_count = n_results * 3

        semantic_results = self.semantic_search(expanded_query, n_results=fetch_count)

        bm25_results = []
        if self.bm25:
            bm25_results = self.bm25_search(query, n_results=fetch_count)

        combined = {}

        if semantic_results:
            max_sem = max(r['semantic_score'] for r in semantic_results)
            min_sem = min(r['semantic_score'] for r in semantic_results)
            sem_range = max_sem - min_sem if max_sem > min_sem else 1

            for r in semantic_results:
                norm_score = (r['semantic_score'] - min_sem) / sem_range
                combined[r['id']] = {
                    **r,
                    'norm_semantic_score': norm_score,
                    'norm_bm25_score': 0
                }

        if bm25_results:
            max_bm25 = max(r['bm25_score'] for r in bm25_results)
            min_bm25 = min(r['bm25_score'] for r in bm25_results)
            bm25_range = max_bm25 - min_bm25 if max_bm25 > min_bm25 else 1

            for r in bm25_results:
                norm_score = (r['bm25_score'] - min_bm25) / bm25_range
                if r['id'] in combined:
                    combined[r['id']]['norm_bm25_score'] = norm_score
                    combined[r['id']]['bm25_score'] = r['bm25_score']
                else:
                    combined[r['id']] = {
                        **r,
                        'norm_semantic_score': 0,
                        'norm_bm25_score': norm_score,
                        'semantic_score': 0
                    }

        for doc_id, doc in combined.items():
            doc['hybrid_score'] = (
                semantic_weight * doc['norm_semantic_score'] +
                bm25_weight * doc['norm_bm25_score']
            )

        results = sorted(combined.values(), key=lambda x: x['hybrid_score'], reverse=True)

        if use_reranking and self.reranker:
            candidates = results[:n_results * 2]

            if candidates:
                pairs = [(query, doc['text'][:512]) for doc in candidates]
                rerank_scores = self.reranker.predict(pairs)

                for i, doc in enumerate(candidates):
                    doc['rerank_score'] = float(rerank_scores[i])

                results = sorted(candidates, key=lambda x: x['rerank_score'], reverse=True)

        return results[:n_results]

    def search(
        self,
        query: str,
        n_results: int = 10,
        mode: str = "hybrid",
        **kwargs
    ) -> List[Dict]:
        if mode == "semantic":
            return self.semantic_search(query, n_results)
        elif mode == "bm25":
            return self.bm25_search(query, n_results)
        else:
            return self.hybrid_search(query, n_results, **kwargs)


class DocumentFixer:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = self.client.get_collection("patrologia")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def parse_ignatius_html(self, filepath: Path) -> Dict:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()

        soup = BeautifulSoup(content, 'html.parser')

        title_tag = soup.find('title')
        title = ""
        author = "Ignatius of Antioch"
        if title_tag:
            title_text = title_tag.get_text()
            title = title_text.replace('CHURCH FATHERS:', '').strip()
            if '(' in title:
                title = title.split('(')[0].strip()

        main_content = soup.find('div', id='springfield2')
        if not main_content:
            return None

        h1 = main_content.find('h1')
        if h1:
            title = h1.get_text().strip()

        sections = []
        current_section = None

        for elem in main_content.find_all(['h2', 'p']):
            if elem.name == 'h2':
                if current_section and current_section['text'].strip():
                    sections.append(current_section)
                current_section = {
                    'heading': elem.get_text().strip(),
                    'text': ''
                }
            elif elem.name == 'p' and current_section:
                text = elem.get_text().strip()
                if text and not text.startswith('Source.'):
                    current_section['text'] += ' ' + text

        if current_section and current_section['text'].strip():
            sections.append(current_section)

        return {
            'title': title,
            'author': author,
            'sections': sections,
            'filepath': str(filepath)
        }

    def add_missing_ignatius(self) -> int:
        ignatius_files = {
            '0103.htm': 'Epistle to the Ephesians',
            '0104.htm': 'Epistle to the Magnesians',
            '0105.htm': 'Epistle to the Trallians',
            '0106.htm': 'Epistle to the Romans',
            '0107.htm': 'Epistle to the Philadelphians',
            '0109.htm': 'Epistle to the Smyrnaeans',
            '0110.htm': 'Epistle to Polycarp',
            '0111.htm': 'The Martyrdom of Ignatius',
        }

        added = 0

        for filename, work_title in ignatius_files.items():
            filepath = EXTRACTED_DIR / filename

            if not filepath.exists():
                print(f"  File not found: {filepath}")
                continue

            print(f"  Processing: {work_title}")

            parsed = self.parse_ignatius_html(filepath)
            if not parsed or not parsed['sections']:
                print(f"    No sections found in {filename}")
                continue

            for i, section in enumerate(parsed['sections']):
                text = section['text'].strip()
                if len(text) < 50:
                    continue

                doc_id = f"ignatius-{filename.replace('.htm', '')}-{i}"

                existing = self.collection.get(ids=[doc_id])
                if existing['ids']:
                    continue

                embedding = self.model.encode([text[:8000]])[0].tolist()

                metadata = {
                    'author': 'Ignatius of Antioch',
                    'author_id': 'ignatius',
                    'work': work_title,
                    'work_id': filename.replace('.htm', ''),
                    'period': 'Ante-Nicene Fathers',
                    'period_id': 'ante-nicene',
                    'genre': 'Epistles',
                    'genre_id': 'epistles',
                    'dates': 'c. 35-107',
                    'chapter': section['heading'],
                    'text_preview': text[:500],
                    'topics': 'ecclesiology'
                }

                self.collection.add(
                    ids=[doc_id],
                    embeddings=[embedding],
                    documents=[text[:8000]],
                    metadatas=[metadata]
                )

                added += 1

        return added

    def fix_missing_documents(self) -> Dict:
        results = {
            'ignatius_added': 0,
            'total_added': 0,
            'errors': []
        }

        print("Fixing missing Ignatius of Antioch documents...")
        try:
            results['ignatius_added'] = self.add_missing_ignatius()
            results['total_added'] += results['ignatius_added']
            print(f"  Added {results['ignatius_added']} Ignatius sections")
        except Exception as e:
            results['errors'].append(f"Ignatius fix error: {str(e)}")
            print(f"  Error: {e}")

        return results


def main():
    import sys

    if len(sys.argv) > 1:
        command = sys.argv[1].lower()

        if command == 'fix':
            print("Fixing missing documents...")
            fixer = DocumentFixer()
            results = fixer.fix_missing_documents()
            print(f"\nResults: {json.dumps(results, indent=2)}")

        elif command == 'search':
            if len(sys.argv) < 3:
                print("Usage: rag_enhanced.py search <query>")
                return

            query = ' '.join(sys.argv[2:])
            print(f"Searching: {query}")

            rag = EnhancedRAG(use_reranker=True, use_bm25=True)
            rag.build_bm25_index()

            results = rag.hybrid_search(query, n_results=5)

            print(f"\nResults ({len(results)} found):")
            for i, r in enumerate(results, 1):
                meta = r['metadata']
                score = r.get('rerank_score', r.get('hybrid_score', 0))
                print(f"\n{i}. [{score:.3f}] {meta.get('author', 'Unknown')}")
                print(f"   Work: {meta.get('work', 'Unknown')}")
                print(f"   Chapter: {meta.get('chapter', 'N/A')}")
                print(f"   Preview: {r['text'][:150]}...")

        elif command == 'test-bm25':
            print("Testing BM25 search...")
            rag = EnhancedRAG(use_reranker=False, use_bm25=True)
            rag.build_bm25_index()

            query = "eucharist flesh blood christ"
            results = rag.bm25_search(query, n_results=5)

            print(f"\nBM25 Results for: {query}")
            for i, r in enumerate(results, 1):
                meta = r['metadata']
                print(f"{i}. [{r['bm25_score']:.3f}] {meta.get('author')}: {meta.get('work')}")

        else:
            print("Usage: rag_enhanced.py [fix|search <query>|test-bm25]")
    else:
        print("Enhanced RAG System")
        print("Usage: rag_enhanced.py [fix|search <query>|test-bm25]")


if __name__ == "__main__":
    main()
