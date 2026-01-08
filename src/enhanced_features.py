#!/usr/bin/env python3

import json
import re
import os
import hashlib
import pickle
from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple
from datetime import datetime
from collections import defaultdict
from functools import lru_cache

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
SAVED_SEARCHES_DIR = DATA_DIR / "saved_searches"
EXPORTS_DIR = BASE_DIR / "exports"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
SAVED_SEARCHES_DIR.mkdir(parents=True, exist_ok=True)
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

AUTHOR_DATES = {
    "clement of rome": (35, 99),
    "ignatius of antioch": (35, 108),
    "polycarp": (69, 155),
    "justin martyr": (100, 165),
    "irenaeus": (130, 202),
    "clement of alexandria": (150, 215),
    "tertullian": (155, 240),
    "origen": (184, 253),
    "cyprian": (210, 258),
    "athanasius": (296, 373),
    "basil": (330, 379),
    "basil the great": (330, 379),
    "gregory of nazianzus": (329, 390),
    "gregory nazianzen": (329, 390),
    "gregory of nyssa": (335, 395),
    "ambrose": (340, 397),
    "john chrysostom": (347, 407),
    "jerome": (347, 420),
    "augustine": (354, 430),
    "cyril of alexandria": (376, 444),
    "leo the great": (400, 461),
    "gregory the great": (540, 604),
}

COUNCILS = {
    "nicaea_i": {
        "name": "First Council of Nicaea",
        "year": 325,
        "keywords": ["nicaea", "nicene", "homoousios", "consubstantial", "arian", "arius", "creed"],
        "topics": ["trinity", "christology", "arian controversy"]
    },
    "constantinople_i": {
        "name": "First Council of Constantinople",
        "year": 381,
        "keywords": ["constantinople", "holy spirit", "pneumatomachi", "macedonius", "nicene creed"],
        "topics": ["pneumatology", "trinity"]
    },
    "ephesus": {
        "name": "Council of Ephesus",
        "year": 431,
        "keywords": ["ephesus", "theotokos", "nestorius", "nestorian", "mother of god", "cyril"],
        "topics": ["christology", "mariology"]
    },
    "chalcedon": {
        "name": "Council of Chalcedon",
        "year": 451,
        "keywords": ["chalcedon", "two natures", "hypostatic union", "eutyches", "monophysite", "leo"],
        "topics": ["christology"]
    },
    "constantinople_ii": {
        "name": "Second Council of Constantinople",
        "year": 553,
        "keywords": ["three chapters", "justinian", "origen condemned"],
        "topics": ["christology"]
    },
    "constantinople_iii": {
        "name": "Third Council of Constantinople",
        "year": 681,
        "keywords": ["monothelite", "two wills", "sergius"],
        "topics": ["christology"]
    },
    "nicaea_ii": {
        "name": "Second Council of Nicaea",
        "year": 787,
        "keywords": ["iconoclasm", "icons", "images", "veneration"],
        "topics": ["worship", "icons"]
    }
}

CONTROVERSIES = {
    "arian": {
        "name": "Arian Controversy",
        "years": (318, 381),
        "keywords": ["arius", "arian", "homoousios", "homoiousios", "anomoean", "semi-arian",
                    "nicaea", "athanasius", "subordination", "created", "begotten not made"],
        "description": "Debate over the divine nature of Christ and his relationship to the Father"
    },
    "pelagian": {
        "name": "Pelagian Controversy",
        "years": (410, 431),
        "keywords": ["pelagius", "pelagian", "original sin", "free will", "grace", "predestination",
                    "semi-pelagian", "augustine", "human nature", "total depravity"],
        "description": "Debate over grace, free will, and original sin"
    },
    "donatist": {
        "name": "Donatist Controversy",
        "years": (311, 411),
        "keywords": ["donatist", "donatus", "traditor", "rebaptism", "validity of sacraments",
                    "purity of church", "augustine"],
        "description": "Debate over the validity of sacraments administered by unworthy ministers"
    },
    "nestorian": {
        "name": "Nestorian Controversy",
        "years": (428, 451),
        "keywords": ["nestorius", "nestorian", "theotokos", "christotokos", "two persons",
                    "cyril", "ephesus", "union of natures"],
        "description": "Debate over the unity of Christ's divine and human natures"
    },
    "monophysite": {
        "name": "Monophysite Controversy",
        "years": (448, 553),
        "keywords": ["monophysite", "eutyches", "one nature", "miaphysite", "chalcedon",
                    "two natures", "hypostatic union"],
        "description": "Debate over whether Christ has one or two natures"
    },
    "iconoclast": {
        "name": "Iconoclast Controversy",
        "years": (726, 843),
        "keywords": ["iconoclasm", "iconoclast", "icon", "image", "idol", "veneration",
                    "john of damascus", "nicaea ii"],
        "description": "Debate over the veneration of religious images"
    },
    "filioque": {
        "name": "Filioque Controversy",
        "years": (589, 1054),
        "keywords": ["filioque", "and the son", "procession", "holy spirit", "east west",
                    "double procession", "photius"],
        "description": "Debate over whether the Holy Spirit proceeds from the Father alone or from both Father and Son"
    },
    "gnostic": {
        "name": "Gnostic Controversy",
        "years": (100, 300),
        "keywords": ["gnostic", "gnosis", "demiurge", "pleroma", "aeon", "valentinus",
                    "marcion", "irenaeus", "secret knowledge", "dualism"],
        "description": "Early church conflict with various gnostic movements"
    },
    "montanist": {
        "name": "Montanist Controversy",
        "years": (156, 400),
        "keywords": ["montanus", "montanist", "new prophecy", "phrygian", "tertullian",
                    "prophets", "paraclete", "ecstasy"],
        "description": "Debate over continuing prophetic revelation and rigorism"
    }
}

FATHER_CITATIONS = {
    "augustine": ["ambrose", "cyprian", "jerome", "origen", "athanasius", "basil", "gregory nazianzen"],
    "jerome": ["origen", "cyprian", "tertullian", "athanasius", "basil", "gregory nazianzen"],
    "athanasius": ["origen", "irenaeus", "clement of alexandria"],
    "basil": ["origen", "athanasius", "gregory thaumaturgus"],
    "gregory of nyssa": ["origen", "basil", "gregory nazianzen"],
    "john chrysostom": ["paul of samosata", "origen"],
    "cyril of alexandria": ["athanasius", "origen", "basil"],
    "leo the great": ["athanasius", "cyril of alexandria", "augustine"],
    "irenaeus": ["polycarp", "justin martyr", "papias"],
    "tertullian": ["irenaeus", "justin martyr"],
    "origen": ["clement of alexandria", "irenaeus"],
    "cyprian": ["tertullian"],
}


class QueryCache:
    def __init__(self, max_size: int = 1000, ttl_seconds: int = 3600):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self.cache_file = CACHE_DIR / "query_cache.pkl"
        self.cache = self._load_cache()

    def _load_cache(self) -> Dict:
        if self.cache_file.exists():
            try:
                with open(self.cache_file, 'rb') as f:
                    cache = pickle.load(f)
                    now = datetime.now().timestamp()
                    cache = {k: v for k, v in cache.items()
                            if now - v.get('timestamp', 0) < self.ttl_seconds}
                    return cache
            except Exception:
                return {}
        return {}

    def _save_cache(self):
        try:
            with open(self.cache_file, 'wb') as f:
                pickle.dump(self.cache, f)
        except Exception:
            pass

    def _make_key(self, query: str, **kwargs) -> str:
        key_data = f"{query}:{json.dumps(kwargs, sort_keys=True)}"
        return hashlib.md5(key_data.encode()).hexdigest()

    def get(self, query: str, **kwargs) -> Optional[Any]:
        key = self._make_key(query, **kwargs)
        if key in self.cache:
            entry = self.cache[key]
            if datetime.now().timestamp() - entry['timestamp'] < self.ttl_seconds:
                import copy
                return copy.deepcopy(entry['data'])
            else:
                del self.cache[key]
        return None

    def set(self, query: str, data: Any, **kwargs):
        key = self._make_key(query, **kwargs)
        self.cache[key] = {
            'data': data,
            'timestamp': datetime.now().timestamp()
        }
        if len(self.cache) > self.max_size:
            oldest = min(self.cache.items(), key=lambda x: x[1]['timestamp'])
            del self.cache[oldest[0]]
        self._save_cache()

    def clear(self):
        self.cache = {}
        if self.cache_file.exists():
            self.cache_file.unlink()


class SavedSearches:
    def __init__(self):
        self.searches_file = SAVED_SEARCHES_DIR / "searches.json"
        self.searches = self._load()

    def _load(self) -> List[Dict]:
        if self.searches_file.exists():
            try:
                with open(self.searches_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception:
                return []
        return []

    def _save(self):
        with open(self.searches_file, 'w', encoding='utf-8') as f:
            json.dump(self.searches, f, indent=2, default=str)

    def save_search(self, query: str, results: Dict, name: Optional[str] = None) -> str:
        search_id = hashlib.md5(f"{query}{datetime.now()}".encode()).hexdigest()[:8]
        saved = {
            'id': search_id,
            'name': name or query[:50],
            'query': query,
            'timestamp': datetime.now().isoformat(),
            'result_count': len(results.get('semantic_results', [])),
            'results': results
        }
        self.searches.append(saved)
        self._save()
        return search_id

    def get_search(self, search_id: str) -> Optional[Dict]:
        for search in self.searches:
            if search['id'] == search_id:
                return search
        return None

    def list_searches(self) -> List[Dict]:
        return [{'id': s['id'], 'name': s['name'], 'query': s['query'],
                 'timestamp': s['timestamp'], 'result_count': s['result_count']}
                for s in self.searches]

    def delete_search(self, search_id: str) -> bool:
        original_len = len(self.searches)
        self.searches = [s for s in self.searches if s['id'] != search_id]
        if len(self.searches) < original_len:
            self._save()
            return True
        return False


class CrossReferenceSearch:
    def __init__(self, rag_instance):
        self.rag = rag_instance

    def find_cross_references(self, topic_or_verse: str, n_per_author: int = 3) -> Dict:
        results = self.rag.natural_language_search(topic_or_verse, n_results=50)

        by_author = defaultdict(list)
        for r in results.get('semantic_results', []):
            author = r['metadata'].get('author', 'Unknown')
            if len(by_author[author]) < n_per_author:
                by_author[author].append(r)

        cross_refs = {
            'query': topic_or_verse,
            'authors_found': len(by_author),
            'by_author': dict(by_author),
            'common_themes': self._extract_common_themes(list(by_author.values()))
        }

        return cross_refs

    def _extract_common_themes(self, author_results: List[List[Dict]]) -> List[str]:
        all_topics = []
        for results in author_results:
            for r in results:
                topics = r['metadata'].get('topics', '').split(',')
                all_topics.extend(topics)

        topic_counts = defaultdict(int)
        for t in all_topics:
            if t.strip():
                topic_counts[t.strip()] += 1

        return [t for t, c in sorted(topic_counts.items(), key=lambda x: -x[1]) if c > 1][:5]

    def compare_authors_on_topic(self, topic: str, authors: List[str]) -> Dict:
        comparison = {
            'topic': topic,
            'authors': {},
            'similarities': [],
            'differences': []
        }

        for author in authors:
            query = f"{topic} {author}"
            results = self.rag.semantic_search(query, n_results=5)
            comparison['authors'][author] = results

        return comparison


class TimelineView:
    def __init__(self, rag_instance):
        self.rag = rag_instance

    def get_author_dates(self, author_name: str) -> Optional[Tuple[int, int]]:
        author_lower = author_name.lower()
        for name, dates in AUTHOR_DATES.items():
            if name in author_lower or author_lower in name:
                return dates
        return None

    def chronological_search(self, topic: str, n_results: int = 20) -> Dict:
        results = self.rag.semantic_search(topic, n_results=n_results)

        timeline_results = []
        for r in results:
            author = r['metadata'].get('author', 'Unknown')
            dates = self.get_author_dates(author)

            timeline_results.append({
                **r,
                'author_dates': dates,
                'century': self._get_century(dates) if dates else 'Unknown'
            })

        timeline_results.sort(key=lambda x: (x['author_dates'][0] if x['author_dates'] else 9999))

        by_century = defaultdict(list)
        for r in timeline_results:
            by_century[r['century']].append(r)

        return {
            'topic': topic,
            'results': timeline_results,
            'by_century': dict(by_century),
            'date_range': self._get_date_range(timeline_results)
        }

    def _get_century(self, dates: Tuple[int, int]) -> str:
        if not dates:
            return 'Unknown'
        birth = dates[0]
        century = (birth // 100) + 1
        return f"{century}th century"

    def _get_date_range(self, results: List[Dict]) -> Dict:
        valid_dates = [r['author_dates'] for r in results if r.get('author_dates')]
        if not valid_dates:
            return {'earliest': None, 'latest': None}

        return {
            'earliest': min(d[0] for d in valid_dates),
            'latest': max(d[1] for d in valid_dates)
        }

    def doctrine_development(self, doctrine: str) -> Dict:
        timeline = self.chronological_search(doctrine, n_results=30)

        development = {
            'doctrine': doctrine,
            'periods': {
                'ante_nicene': [],
                'nicene': [],
                'post_nicene': []
            },
            'key_developments': []
        }

        for r in timeline['results']:
            period = r['metadata'].get('period_id', '')
            if 'ante' in period:
                development['periods']['ante_nicene'].append(r)
            elif 'post' in period:
                development['periods']['post_nicene'].append(r)
            else:
                development['periods']['nicene'].append(r)

        return development


class SimilarPassages:
    def __init__(self, rag_instance):
        self.rag = rag_instance

    def find_similar(self, passage_text: str, n_results: int = 10,
                     exclude_same_work: bool = True) -> List[Dict]:
        results = self.rag.semantic_search(passage_text, n_results=n_results + 5)

        if exclude_same_work and results:
            first_work = results[0]['metadata'].get('work_id', '')
            results = [r for r in results if r['metadata'].get('work_id', '') != first_work]

        return results[:n_results]

    def find_similar_by_id(self, section_id: str, n_results: int = 10) -> List[Dict]:
        self.rag.init_chroma()

        try:
            doc = self.rag.collection.get(ids=[section_id], include=['documents'])
            if doc and doc['documents']:
                text = doc['documents'][0]
                return self.find_similar(text, n_results)
        except Exception:
            pass

        return []


class CouncilTagger:
    def __init__(self):
        self.councils = COUNCILS

    def tag_councils(self, text: str) -> List[Dict]:
        text_lower = text.lower()
        matched_councils = []

        for council_id, council_data in self.councils.items():
            score = 0
            matched_keywords = []

            for keyword in council_data['keywords']:
                if keyword in text_lower:
                    score += 1
                    matched_keywords.append(keyword)

            if score >= 2:
                matched_councils.append({
                    'id': council_id,
                    'name': council_data['name'],
                    'year': council_data['year'],
                    'score': score,
                    'matched_keywords': matched_keywords
                })

        return sorted(matched_councils, key=lambda x: -x['score'])

    def get_council_info(self, council_id: str) -> Optional[Dict]:
        return self.councils.get(council_id)

    def list_councils(self) -> List[Dict]:
        return [{'id': cid, **cdata} for cid, cdata in self.councils.items()]


class ControversyMapper:
    def __init__(self):
        self.controversies = CONTROVERSIES

    def detect_controversies(self, text: str) -> List[Dict]:
        text_lower = text.lower()
        matched = []

        for controversy_id, data in self.controversies.items():
            score = 0
            matched_keywords = []

            for keyword in data['keywords']:
                if keyword in text_lower:
                    score += 1
                    matched_keywords.append(keyword)

            if score >= 2:
                matched.append({
                    'id': controversy_id,
                    'name': data['name'],
                    'years': data['years'],
                    'description': data['description'],
                    'score': score,
                    'matched_keywords': matched_keywords
                })

        return sorted(matched, key=lambda x: -x['score'])

    def get_controversy_info(self, controversy_id: str) -> Optional[Dict]:
        return self.controversies.get(controversy_id)

    def list_controversies(self) -> List[Dict]:
        return [{'id': cid, **cdata} for cid, cdata in self.controversies.items()]


class CrossAuthorCitations:
    def __init__(self, rag_instance):
        self.rag = rag_instance
        self.citation_patterns = FATHER_CITATIONS

    def find_citations(self, text: str) -> List[str]:
        text_lower = text.lower()
        cited_authors = []

        for author in AUTHOR_DATES.keys():
            if author in text_lower:
                cited_authors.append(author)

        citation_phrases = ["as", "says", "writes", "according to", "quotes",
                          "mentioned by", "taught by", "following"]

        for phrase in citation_phrases:
            for author in AUTHOR_DATES.keys():
                pattern = f"{phrase}\\s+(?:the\\s+blessed\\s+)?{author}"
                if re.search(pattern, text_lower):
                    if author not in cited_authors:
                        cited_authors.append(author)

        return cited_authors

    def get_influence_network(self, author: str) -> Dict:
        author_lower = author.lower()

        influences = self.citation_patterns.get(author_lower, [])
        influenced_by = []

        for a, cites in self.citation_patterns.items():
            if author_lower in [c.lower() for c in cites]:
                influenced_by.append(a)

        return {
            'author': author,
            'influences': influences,
            'influenced_by': influenced_by
        }


class CoverageReport:
    def __init__(self, rag_instance):
        self.rag = rag_instance

    def bible_book_coverage(self) -> Dict:
        self.rag.load_indices()

        from rag_system import BIBLE_BOOK_PATTERNS

        book_counts = defaultdict(int)
        for ref in self.rag.bible_index.keys():
            book = ref.split('.')[0] if '.' in ref else ref
            book_counts[book] += len(self.rag.bible_index[ref])

        ot_books = ['genesis', 'exodus', 'leviticus', 'numbers', 'deuteronomy',
                   'joshua', 'judges', 'ruth', '1samuel', '2samuel', '1kings', '2kings',
                   '1chronicles', '2chronicles', 'ezra', 'nehemiah', 'esther', 'job',
                   'psalms', 'proverbs', 'ecclesiastes', 'songofsolomon', 'isaiah',
                   'jeremiah', 'lamentations', 'ezekiel', 'daniel', 'hosea', 'joel',
                   'amos', 'obadiah', 'jonah', 'micah', 'nahum', 'habakkuk',
                   'zephaniah', 'haggai', 'zechariah', 'malachi']

        nt_books = ['matthew', 'mark', 'luke', 'john', 'acts', 'romans',
                   '1corinthians', '2corinthians', 'galatians', 'ephesians',
                   'philippians', 'colossians', '1thessalonians', '2thessalonians',
                   '1timothy', '2timothy', 'titus', 'philemon', 'hebrews', 'james',
                   '1peter', '2peter', '1john', '2john', '3john', 'jude', 'revelation']

        ot_coverage = {book: book_counts.get(book, 0) for book in ot_books}
        nt_coverage = {book: book_counts.get(book, 0) for book in nt_books}

        return {
            'total_references': sum(len(v) for v in self.rag.bible_index.values()),
            'unique_verses': len(self.rag.bible_index),
            'old_testament': {
                'books': ot_coverage,
                'total': sum(ot_coverage.values()),
                'most_cited': sorted(ot_coverage.items(), key=lambda x: -x[1])[:10]
            },
            'new_testament': {
                'books': nt_coverage,
                'total': sum(nt_coverage.values()),
                'most_cited': sorted(nt_coverage.items(), key=lambda x: -x[1])[:10]
            }
        }

    def author_coverage(self) -> Dict:
        self.rag.init_chroma()

        sample = self.rag.collection.get(limit=10000, include=['metadatas'])

        author_counts = defaultdict(int)
        author_works = defaultdict(set)

        for meta in sample.get('metadatas', []):
            author = meta.get('author', 'Unknown')
            work = meta.get('work', 'Unknown')
            author_counts[author] += 1
            author_works[author].add(work)

        return {
            'total_sections': len(sample.get('metadatas', [])),
            'authors': {
                author: {
                    'sections': count,
                    'works': len(author_works[author]),
                    'work_list': list(author_works[author])
                }
                for author, count in sorted(author_counts.items(), key=lambda x: -x[1])
            }
        }


class TopicHeatmap:
    def __init__(self, rag_instance):
        self.rag = rag_instance

    def generate_heatmap_data(self) -> Dict:
        self.rag.init_chroma()
        self.rag.load_indices()

        sample = self.rag.collection.get(limit=10000, include=['metadatas'])

        author_topic_matrix = defaultdict(lambda: defaultdict(int))
        period_topic_matrix = defaultdict(lambda: defaultdict(int))

        for meta in sample.get('metadatas', []):
            author = meta.get('author', 'Unknown')
            period = meta.get('period', 'Unknown')
            topics = meta.get('topics', 'general').split(',')

            for topic in topics:
                topic = topic.strip()
                if topic:
                    author_topic_matrix[author][topic] += 1
                    period_topic_matrix[period][topic] += 1

        return {
            'by_author': {a: dict(topics) for a, topics in author_topic_matrix.items()},
            'by_period': {p: dict(topics) for p, topics in period_topic_matrix.items()},
            'topics': list(set(
                topic for topics in author_topic_matrix.values()
                for topic in topics.keys()
            )),
            'authors': list(author_topic_matrix.keys()),
            'periods': list(period_topic_matrix.keys())
        }

    def get_top_authors_for_topic(self, topic: str, n: int = 10) -> List[Tuple[str, int]]:
        heatmap = self.generate_heatmap_data()

        author_scores = []
        for author, topics in heatmap['by_author'].items():
            score = topics.get(topic, 0)
            if score > 0:
                author_scores.append((author, score))

        return sorted(author_scores, key=lambda x: -x[1])[:n]

    def get_author_profile(self, author: str) -> Dict:
        heatmap = self.generate_heatmap_data()

        if author in heatmap['by_author']:
            topics = heatmap['by_author'][author]
            total = sum(topics.values())
            return {
                'author': author,
                'topics': topics,
                'total_sections': total,
                'primary_topics': sorted(topics.items(), key=lambda x: -x[1])[:5],
                'percentages': {t: (c/total)*100 for t, c in topics.items()} if total > 0 else {}
            }
        return {'author': author, 'topics': {}, 'total_sections': 0}


class ExportManager:
    def __init__(self, rag_instance):
        self.rag = rag_instance

    def export_to_markdown(self, results: Dict, filename: str) -> Path:
        filepath = EXPORTS_DIR / f"{filename}.md"

        lines = []
        lines.append(f"# Search Results: {results.get('query', 'Unknown Query')}")
        lines.append(f"\nGenerated: {datetime.now().isoformat()}\n")

        if results.get('interpretation'):
            lines.append("## Query Interpretation\n")
            for key, value in results['interpretation'].items():
                lines.append(f"- **{key}**: {value}")
            lines.append("")

        if results.get('semantic_results'):
            lines.append("## Results\n")
            for i, r in enumerate(results['semantic_results'], 1):
                meta = r.get('metadata', {})
                lines.append(f"### {i}. {meta.get('author', 'Unknown')} - {meta.get('work', 'Unknown')}")
                lines.append(f"\n**Score**: {r.get('score', 0):.3f}")
                lines.append(f"\n**Period**: {meta.get('period', 'Unknown')}")
                lines.append(f"\n**Reference**: {meta.get('reference', 'N/A')}")
                lines.append(f"\n**Topics**: {meta.get('topics', 'general')}")
                lines.append(f"\n#### Excerpt\n")
                lines.append(f"> {meta.get('text_preview', r.get('text', '')[:500])}")
                lines.append("\n---\n")

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))

        return filepath

    def export_to_json(self, results: Dict, filename: str) -> Path:
        filepath = EXPORTS_DIR / f"{filename}.json"

        export_data = {
            'exported_at': datetime.now().isoformat(),
            'query': results.get('query', ''),
            'results': results
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, default=str)

        return filepath

    def export_to_html(self, results: Dict, filename: str) -> Path:
        filepath = EXPORTS_DIR / f"{filename}.html"

        html = ['<!DOCTYPE html>', '<html>', '<head>',
                '<meta charset="UTF-8">',
                f'<title>Search Results: {results.get("query", "")}</title>',
                '<style>',
                'body { font-family: Georgia, serif; max-width: 800px; margin: 0 auto; padding: 20px; }',
                '.result { border-bottom: 1px solid #ccc; padding: 20px 0; }',
                '.score { color: #666; }',
                '.excerpt { background: #f5f5f5; padding: 15px; border-left: 3px solid #333; margin: 10px 0; }',
                '.meta { color: #888; font-size: 0.9em; }',
                '</style>',
                '</head>', '<body>',
                f'<h1>Search Results</h1>',
                f'<p><strong>Query:</strong> {results.get("query", "")}</p>',
                f'<p><strong>Generated:</strong> {datetime.now().isoformat()}</p>']

        for i, r in enumerate(results.get('semantic_results', []), 1):
            meta = r.get('metadata', {})
            html.append('<div class="result">')
            html.append(f'<h2>{i}. {meta.get("author", "Unknown")}</h2>')
            html.append(f'<h3>{meta.get("work", "Unknown")}</h3>')
            html.append(f'<p class="score">Score: {r.get("score", 0):.3f}</p>')
            html.append(f'<p class="meta">Period: {meta.get("period", "Unknown")} | '
                       f'Reference: {meta.get("reference", "N/A")} | '
                       f'Topics: {meta.get("topics", "general")}</p>')
            html.append(f'<div class="excerpt">{meta.get("text_preview", r.get("text", "")[:500])}</div>')
            html.append('</div>')

        html.extend(['</body>', '</html>'])

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write('\n'.join(html))

        return filepath


class EnhancedPatrologiaRAG:
    def __init__(self, rag_instance):
        self.rag = rag_instance
        self.cache = QueryCache()
        self.saved_searches = SavedSearches()
        self.cross_ref = CrossReferenceSearch(rag_instance)
        self.timeline = TimelineView(rag_instance)
        self.similar = SimilarPassages(rag_instance)
        self.councils = CouncilTagger()
        self.controversies = ControversyMapper()
        self.citations = CrossAuthorCitations(rag_instance)
        self.coverage = CoverageReport(rag_instance)
        self.heatmap = TopicHeatmap(rag_instance)
        self.export = ExportManager(rag_instance)

    def cached_search(self, query: str, n_results: int = 10, **kwargs) -> Dict:
        cached = self.cache.get(query, n_results=n_results, **kwargs)
        if cached:
            cached['from_cache'] = True
            return cached

        results = self.rag.natural_language_search(query, n_results=n_results)

        for r in results.get('semantic_results', []):
            text = r.get('text', '') or r['metadata'].get('text_preview', '')
            r['councils'] = self.councils.tag_councils(text)
            r['controversies'] = self.controversies.detect_controversies(text)
            r['cited_authors'] = self.citations.find_citations(text)

        self.cache.set(query, results, n_results=n_results, **kwargs)
        results['from_cache'] = False
        return results

    def enhanced_search(self, query: str, n_results: int = 10,
                       include_timeline: bool = False,
                       include_cross_refs: bool = False) -> Dict:
        results = self.cached_search(query, n_results)

        if include_timeline:
            results['timeline'] = self.timeline.chronological_search(query, n_results)

        if include_cross_refs:
            results['cross_references'] = self.cross_ref.find_cross_references(query)

        return results

    def save_current_search(self, query: str, results: Dict, name: Optional[str] = None) -> str:
        return self.saved_searches.save_search(query, results, name)

    def get_full_statistics(self) -> Dict:
        base_stats = self.rag.get_statistics()

        return {
            **base_stats,
            'bible_coverage': self.coverage.bible_book_coverage(),
            'author_coverage': self.coverage.author_coverage(),
            'topic_heatmap': self.heatmap.generate_heatmap_data(),
            'cache_size': len(self.cache.cache),
            'saved_searches': len(self.saved_searches.searches)
        }
