#!/usr/bin/env python3

import json
import re
import os
from pathlib import Path
from typing import List, Dict, Optional, Any
from datetime import datetime
import hashlib

try:
    import chromadb
    from chromadb.config import Settings
    from sentence_transformers import SentenceTransformer
    DEPS_AVAILABLE = True
except ImportError:
    DEPS_AVAILABLE = False
    print("Warning: chromadb or sentence-transformers not installed")

BASE_DIR = Path(__file__).parent.parent
OUTPUT_DIR = BASE_DIR / "output"
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma_db"
INDEX_DIR = DATA_DIR / "indices"

THEOLOGICAL_TOPICS = {
    "theology_proper": {
        "name": "Theology Proper",
        "keywords": ["god", "divine", "trinity", "father", "creator", "omnipotent", "omniscient",
                    "eternal", "immutable", "sovereignty", "providence", "theophany"]
    },
    "christology": {
        "name": "Christology",
        "keywords": ["christ", "jesus", "son of god", "incarnation", "logos", "word made flesh",
                    "two natures", "hypostatic", "messiah", "savior", "redeemer", "mediator"]
    },
    "pneumatology": {
        "name": "Pneumatology",
        "keywords": ["holy spirit", "spirit of god", "paraclete", "comforter", "gifts of the spirit",
                    "procession", "filioque", "pentecost", "inspiration"]
    },
    "soteriology": {
        "name": "Soteriology",
        "keywords": ["salvation", "grace", "faith", "justification", "redemption", "atonement",
                    "predestination", "election", "regeneration", "sanctification", "perseverance"]
    },
    "ecclesiology": {
        "name": "Ecclesiology",
        "keywords": ["church", "body of christ", "bride of christ", "sacrament", "baptism",
                    "eucharist", "communion", "bishop", "priest", "deacon", "ordination", "apostolic"]
    },
    "eschatology": {
        "name": "Eschatology",
        "keywords": ["resurrection", "last judgment", "second coming", "parousia", "heaven", "hell",
                    "eternal life", "kingdom of god", "millennium", "antichrist", "apocalypse"]
    },
    "ethics": {
        "name": "Christian Ethics",
        "keywords": ["virtue", "sin", "repentance", "penance", "fasting", "almsgiving", "prayer",
                    "marriage", "virginity", "celibacy", "martyrdom", "persecution"]
    },
    "apologetics": {
        "name": "Apologetics",
        "keywords": ["heresy", "heretic", "gnostic", "arian", "pelagian", "donatist", "manichean",
                    "pagan", "idol", "philosophy", "reason", "defense of faith"]
    }
}

BIBLE_BOOK_PATTERNS = {
    "genesis": ["gen", "genesis"],
    "exodus": ["exod", "exodus", "ex"],
    "leviticus": ["lev", "leviticus"],
    "numbers": ["num", "numbers"],
    "deuteronomy": ["deut", "deuteronomy"],
    "joshua": ["josh", "joshua"],
    "judges": ["judg", "judges"],
    "ruth": ["ruth"],
    "1samuel": ["1sam", "1 sam", "1 samuel", "i samuel"],
    "2samuel": ["2sam", "2 sam", "2 samuel", "ii samuel"],
    "1kings": ["1kgs", "1 kgs", "1 kings", "i kings"],
    "2kings": ["2kgs", "2 kgs", "2 kings", "ii kings"],
    "1chronicles": ["1chr", "1 chr", "1 chronicles", "i chronicles"],
    "2chronicles": ["2chr", "2 chr", "2 chronicles", "ii chronicles"],
    "ezra": ["ezra"],
    "nehemiah": ["neh", "nehemiah"],
    "esther": ["esth", "esther"],
    "job": ["job"],
    "psalms": ["ps", "pss", "psalm", "psalms"],
    "proverbs": ["prov", "proverbs"],
    "ecclesiastes": ["eccl", "ecclesiastes", "qoh"],
    "songofsolomon": ["song", "song of solomon", "canticles", "cant"],
    "isaiah": ["isa", "isaiah", "is"],
    "jeremiah": ["jer", "jeremiah"],
    "lamentations": ["lam", "lamentations"],
    "ezekiel": ["ezek", "ezekiel"],
    "daniel": ["dan", "daniel"],
    "hosea": ["hos", "hosea"],
    "joel": ["joel"],
    "amos": ["amos"],
    "obadiah": ["obad", "obadiah"],
    "jonah": ["jonah"],
    "micah": ["mic", "micah"],
    "nahum": ["nah", "nahum"],
    "habakkuk": ["hab", "habakkuk"],
    "zephaniah": ["zeph", "zephaniah"],
    "haggai": ["hag", "haggai"],
    "zechariah": ["zech", "zechariah"],
    "malachi": ["mal", "malachi"],
    "matthew": ["matt", "matthew", "mt"],
    "mark": ["mark", "mk"],
    "luke": ["luke", "lk"],
    "john": ["john", "jn"],
    "acts": ["acts"],
    "romans": ["rom", "romans"],
    "1corinthians": ["1cor", "1 cor", "1 corinthians", "i corinthians"],
    "2corinthians": ["2cor", "2 cor", "2 corinthians", "ii corinthians"],
    "galatians": ["gal", "galatians"],
    "ephesians": ["eph", "ephesians"],
    "philippians": ["phil", "philippians"],
    "colossians": ["col", "colossians"],
    "1thessalonians": ["1thess", "1 thess", "1 thessalonians", "i thessalonians"],
    "2thessalonians": ["2thess", "2 thess", "2 thessalonians", "ii thessalonians"],
    "1timothy": ["1tim", "1 tim", "1 timothy", "i timothy"],
    "2timothy": ["2tim", "2 tim", "2 timothy", "ii timothy"],
    "titus": ["titus"],
    "philemon": ["phlm", "philemon"],
    "hebrews": ["heb", "hebrews"],
    "james": ["jas", "james"],
    "1peter": ["1pet", "1 pet", "1 peter", "i peter"],
    "2peter": ["2pet", "2 pet", "2 peter", "ii peter"],
    "1john": ["1john", "1 john", "i john"],
    "2john": ["2john", "2 john", "ii john"],
    "3john": ["3john", "3 john", "iii john"],
    "jude": ["jude"],
    "revelation": ["rev", "revelation", "apocalypse"]
}


class PatrologiaRAG:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        if not DEPS_AVAILABLE:
            raise ImportError("Please install chromadb and sentence-transformers")

        self.model_name = model_name
        self.model = None
        self.client = None
        self.collection = None
        self.bible_index = {}
        self.topic_index = {}
        self.data = None

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        INDEX_DIR.mkdir(parents=True, exist_ok=True)

    def load_model(self):
        if self.model is None:
            print(f"Loading embedding model: {self.model_name}...")
            self.model = SentenceTransformer(self.model_name)
            print("Model loaded.")
        return self.model

    def load_data(self) -> Dict:
        if self.data is None:
            json_path = OUTPUT_DIR / "json" / "patrologia_complete.json"
            print(f"Loading data from {json_path}...")
            with open(json_path, 'r', encoding='utf-8') as f:
                self.data = json.load(f)
            print("Data loaded.")
        return self.data

    def init_chroma(self):
        if self.client is None:
            print(f"Initializing Chroma DB at {CHROMA_DIR}...")
            self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
            self.collection = self.client.get_or_create_collection(
                name="patrologia",
                metadata={"hnsw:space": "cosine"}
            )
            print(f"Chroma initialized. Collection has {self.collection.count()} documents.")
        return self.collection

    def extract_sections_with_metadata(self) -> List[Dict]:
        data = self.load_data()
        sections = []
        seen_ids = set()
        counter = 0

        for period in data.get('periods', []):
            period_name = period.get('name', '')
            period_id = period.get('id', '')

            for genre in period.get('genres', []):
                genre_name = genre.get('name', '')
                genre_id = genre.get('id', '')

                for author in genre.get('authors', []):
                    author_name = author.get('name', '')
                    author_id = author.get('id', '')
                    author_dates = author.get('dates', '')

                    for work in author.get('works', []):
                        work_title = work.get('title', '')
                        work_id = work.get('id', '')

                        if 'books' in work:
                            for book in work['books']:
                                book_num = book.get('number', 0)
                                for chapter in book.get('chapters', []):
                                    chapter_num = chapter.get('number', 0)
                                    for section in chapter.get('sections', []):
                                        text = section.get('text', '').strip()
                                        if text and len(text) > 50:
                                            counter += 1
                                            base_id = f"{author_id}-{work_id}-{book_num}-{chapter_num}-{section.get('number', 0)}"
                                            unique_id = base_id if base_id not in seen_ids else f"{base_id}-{counter}"
                                            seen_ids.add(unique_id)
                                            sections.append({
                                                'id': unique_id,
                                                'text': text[:8000],
                                                'reference': section.get('reference', ''),
                                                'author': author_name,
                                                'author_id': author_id,
                                                'work': work_title,
                                                'work_id': work_id,
                                                'period': period_name,
                                                'period_id': period_id,
                                                'genre': genre_name,
                                                'genre_id': genre_id,
                                                'dates': author_dates,
                                                'book': book_num,
                                                'chapter': chapter_num,
                                                'section': section.get('number', 0)
                                            })

                        elif 'chapters' in work:
                            for chapter in work['chapters']:
                                chapter_num = chapter.get('number', 0)
                                for section in chapter.get('sections', []):
                                    text = section.get('text', '').strip()
                                    if text and len(text) > 50:
                                        counter += 1
                                        base_id = f"{author_id}-{work_id}-{chapter_num}-{section.get('number', 0)}"
                                        unique_id = base_id if base_id not in seen_ids else f"{base_id}-{counter}"
                                        seen_ids.add(unique_id)
                                        sections.append({
                                            'id': unique_id,
                                            'text': text[:8000],
                                            'reference': section.get('reference', ''),
                                            'author': author_name,
                                            'author_id': author_id,
                                            'work': work_title,
                                            'work_id': work_id,
                                            'period': period_name,
                                            'period_id': period_id,
                                            'genre': genre_name,
                                            'genre_id': genre_id,
                                            'dates': author_dates,
                                            'book': 0,
                                            'chapter': chapter_num,
                                            'section': section.get('number', 0)
                                        })

                        elif 'sections' in work:
                            for section in work['sections']:
                                text = section.get('text', '').strip()
                                if text and len(text) > 50:
                                    counter += 1
                                    base_id = f"{author_id}-{work_id}-{section.get('number', 0)}"
                                    unique_id = base_id if base_id not in seen_ids else f"{base_id}-{counter}"
                                    seen_ids.add(unique_id)
                                    sections.append({
                                        'id': unique_id,
                                        'text': text[:8000],
                                        'reference': section.get('reference', ''),
                                        'author': author_name,
                                        'author_id': author_id,
                                        'work': work_title,
                                        'work_id': work_id,
                                        'period': period_name,
                                        'period_id': period_id,
                                        'genre': genre_name,
                                        'genre_id': genre_id,
                                        'dates': author_dates,
                                        'book': 0,
                                        'chapter': 0,
                                        'section': section.get('number', 0)
                                    })

        return sections

    def classify_topics(self, text: str) -> List[str]:
        text_lower = text.lower()
        topics = []

        for topic_id, topic_data in THEOLOGICAL_TOPICS.items():
            score = 0
            for keyword in topic_data['keywords']:
                if keyword in text_lower:
                    score += 1
            if score >= 2:
                topics.append(topic_id)

        return topics if topics else ['general']

    def extract_bible_references(self, text: str) -> List[str]:
        refs = []

        patterns = [
            r'(\d?\s*[A-Za-z]+)\s+(\d+):(\d+)(?:-(\d+))?',
            r'(\d?\s*[A-Za-z]+)\s+(\d+)\s*,\s*(\d+)',
        ]

        for pattern in patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                book = match[0].strip().lower()
                chapter = match[1]
                verse = match[2]

                normalized_book = None
                for std_book, aliases in BIBLE_BOOK_PATTERNS.items():
                    for alias in aliases:
                        if book == alias or book.replace(" ", "") == alias.replace(" ", ""):
                            normalized_book = std_book
                            break
                    if normalized_book:
                        break

                if normalized_book:
                    ref = f"{normalized_book}.{chapter}.{verse}"
                    refs.append(ref)

        return list(set(refs))

    def build_indices(self, sections: List[Dict]):
        print("Building topic and Bible indices...")

        self.bible_index = {}
        self.topic_index = {}

        for section in sections:
            text = section.get('text', '')
            section_id = section.get('id', '')

            topics = self.classify_topics(text)
            for topic in topics:
                if topic not in self.topic_index:
                    self.topic_index[topic] = []
                self.topic_index[topic].append(section_id)

            bible_refs = self.extract_bible_references(text)
            for ref in bible_refs:
                if ref not in self.bible_index:
                    self.bible_index[ref] = []
                self.bible_index[ref].append({
                    'section_id': section_id,
                    'author': section.get('author', ''),
                    'work': section.get('work', ''),
                    'reference': section.get('reference', '')
                })

        bible_index_path = INDEX_DIR / "bible_index.json"
        with open(bible_index_path, 'w', encoding='utf-8') as f:
            json.dump(self.bible_index, f, indent=2)

        topic_index_path = INDEX_DIR / "topic_index.json"
        with open(topic_index_path, 'w', encoding='utf-8') as f:
            json.dump(self.topic_index, f, indent=2)

        print(f"Bible index: {len(self.bible_index)} unique references")
        print(f"Topic index: {len(self.topic_index)} topics")

    def load_indices(self):
        bible_index_path = INDEX_DIR / "bible_index.json"
        if bible_index_path.exists():
            with open(bible_index_path, 'r', encoding='utf-8') as f:
                self.bible_index = json.load(f)

        topic_index_path = INDEX_DIR / "topic_index.json"
        if topic_index_path.exists():
            with open(topic_index_path, 'r', encoding='utf-8') as f:
                self.topic_index = json.load(f)

    def build_vector_store(self, batch_size: int = 500):
        self.load_model()
        self.init_chroma()

        if self.collection.count() > 0:
            print(f"Vector store already has {self.collection.count()} documents. Skipping rebuild.")
            return

        print("Extracting sections...")
        sections = self.extract_sections_with_metadata()
        print(f"Found {len(sections)} sections to embed")

        self.build_indices(sections)

        print(f"Embedding and storing in batches of {batch_size}...")

        for i in range(0, len(sections), batch_size):
            batch = sections[i:i+batch_size]

            texts = [s['text'] for s in batch]
            ids = [s['id'] for s in batch]

            embeddings = self.model.encode(texts, show_progress_bar=False).tolist()

            metadatas = []
            for s in batch:
                topics = self.classify_topics(s['text'])
                metadatas.append({
                    'reference': s['reference'],
                    'author': s['author'],
                    'author_id': s['author_id'],
                    'work': s['work'],
                    'work_id': s['work_id'],
                    'period': s['period'],
                    'period_id': s['period_id'],
                    'genre': s['genre'],
                    'genre_id': s['genre_id'],
                    'dates': s['dates'],
                    'topics': ','.join(topics),
                    'text_preview': s['text'][:500]
                })

            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=texts
            )

            print(f"  Processed {min(i+batch_size, len(sections))}/{len(sections)} sections")

        print(f"Vector store built with {self.collection.count()} documents")

    def semantic_search(
        self,
        query: str,
        n_results: int = 10,
        filter_author: Optional[str] = None,
        filter_period: Optional[str] = None,
        filter_genre: Optional[str] = None,
        filter_topic: Optional[str] = None
    ) -> List[Dict]:
        self.load_model()
        self.init_chroma()

        query_embedding = self.model.encode([query])[0].tolist()

        where_filter = None
        conditions = []

        if filter_author:
            pass
        if filter_period:
            conditions.append({"period_id": filter_period})
        if filter_genre:
            conditions.append({"genre_id": filter_genre})
        if filter_topic:
            pass

        if len(conditions) == 1:
            where_filter = conditions[0]
        elif len(conditions) > 1:
            where_filter = {"$and": conditions}

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )

        formatted_results = []
        if results['ids'] and results['ids'][0]:
            for i, doc_id in enumerate(results['ids'][0]):
                formatted_results.append({
                    'id': doc_id,
                    'text': results['documents'][0][i] if results['documents'] else '',
                    'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                    'score': 1 - results['distances'][0][i] if results['distances'] else 0
                })

        return formatted_results

    def search_by_bible_reference(self, bible_ref: str) -> List[Dict]:
        self.load_indices()

        normalized_ref = bible_ref.lower().replace(" ", "")

        for std_book, aliases in BIBLE_BOOK_PATTERNS.items():
            for alias in aliases:
                if normalized_ref.startswith(alias.replace(" ", "")):
                    rest = normalized_ref[len(alias.replace(" ", "")):]
                    match = re.match(r'\.?(\d+)[:\.](\d+)', rest)
                    if match:
                        normalized_ref = f"{std_book}.{match.group(1)}.{match.group(2)}"
                        break
            else:
                continue
            break

        results = []
        for ref_key, citations in self.bible_index.items():
            if normalized_ref in ref_key or ref_key.startswith(normalized_ref):
                for citation in citations:
                    results.append({
                        'bible_reference': ref_key,
                        **citation
                    })

        return results[:20]

    def search_by_topic(self, topic: str, n_results: int = 10) -> List[Dict]:
        topic_lower = topic.lower()

        matched_topic = None
        for topic_id, topic_data in THEOLOGICAL_TOPICS.items():
            if topic_lower in topic_id or topic_lower in topic_data['name'].lower():
                matched_topic = topic_id
                break
            for keyword in topic_data['keywords']:
                if topic_lower in keyword:
                    matched_topic = topic_id
                    break
            if matched_topic:
                break

        if matched_topic:
            return self.semantic_search(topic, n_results=n_results, filter_topic=matched_topic)
        else:
            return self.semantic_search(topic, n_results=n_results)

    def natural_language_search(self, query: str, n_results: int = 10) -> Dict:
        query_lower = query.lower()

        results = {
            'query': query,
            'interpretation': {},
            'semantic_results': [],
            'bible_results': [],
            'filtered': False
        }

        bible_match = re.search(r'(\d?\s*[a-z]+)\s+(\d+):(\d+)', query_lower)
        if bible_match:
            bible_ref = f"{bible_match.group(1)} {bible_match.group(2)}:{bible_match.group(3)}"
            results['interpretation']['bible_reference'] = bible_ref
            results['bible_results'] = self.search_by_bible_reference(bible_ref)

        author_filter = None
        author_keywords = ['augustine', 'chrysostom', 'jerome', 'athanasius', 'basil',
                          'gregory', 'ambrose', 'origen', 'tertullian', 'irenaeus', 'cyprian']
        for author in author_keywords:
            if author in query_lower:
                author_filter = author.capitalize()
                results['interpretation']['author_filter'] = author_filter
                results['filtered'] = True
                break

        period_filter = None
        if 'ante-nicene' in query_lower or 'ante nicene' in query_lower or 'early' in query_lower:
            period_filter = 'ante-nicene'
            results['interpretation']['period_filter'] = 'Ante-Nicene'
            results['filtered'] = True
        elif 'nicene' in query_lower and 'post' not in query_lower:
            period_filter = 'nicene'
            results['interpretation']['period_filter'] = 'Nicene'
            results['filtered'] = True
        elif 'post-nicene' in query_lower or 'post nicene' in query_lower or 'later' in query_lower:
            period_filter = 'post-nicene'
            results['interpretation']['period_filter'] = 'Post-Nicene'
            results['filtered'] = True

        topic_filter = None
        for topic_id, topic_data in THEOLOGICAL_TOPICS.items():
            if topic_id.replace('_', ' ') in query_lower or topic_data['name'].lower() in query_lower:
                topic_filter = topic_id
                results['interpretation']['topic_filter'] = topic_data['name']
                results['filtered'] = True
                break

        results['semantic_results'] = self.semantic_search(
            query,
            n_results=n_results,
            filter_author=author_filter,
            filter_period=period_filter,
            filter_topic=topic_filter
        )

        return results

    def get_statistics(self) -> Dict:
        self.init_chroma()
        self.load_indices()

        return {
            'vector_store_count': self.collection.count(),
            'bible_references': len(self.bible_index),
            'topics': len(self.topic_index),
            'topic_distribution': {k: len(v) for k, v in self.topic_index.items()}
        }


def get_source_url(author: str, work: str) -> Optional[str]:
    try:
        import sys
        src_dir = str(Path(__file__).parent)
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from source_linker import SourceLinker
        linker = SourceLinker()
        return linker.get_source_url(author, work)
    except Exception:
        return None


def get_markdown_link(author: str, work: str, period: str, reference: str = "") -> str:
    try:
        import sys
        src_dir = str(Path(__file__).parent)
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from source_linker import SourceLinker
        linker = SourceLinker()
        base_path = linker.get_markdown_path(author, work, period)

        book = chapter = section = 0
        if reference:
            parts = reference.split('.')
            if len(parts) >= 3:
                try:
                    chapter = int(parts[-2])
                    section = int(parts[-1])
                except ValueError:
                    pass
            if len(parts) >= 4:
                try:
                    book = int(parts[-3])
                except ValueError:
                    pass

        anchor = linker.get_markdown_anchor(book, chapter, section)
        return base_path + anchor
    except ImportError:
        return ""


def interactive_search():
    print("=" * 60)
    print("PATROLOGIA RAG - Natural Language Search")
    print("=" * 60)

    rag = PatrologiaRAG()

    print("\nChecking if vector store exists...")
    rag.init_chroma()

    if rag.collection.count() == 0:
        print("\nVector store is empty. Building now (this may take several minutes)...")
        rag.build_vector_store()
    else:
        print(f"Vector store ready with {rag.collection.count()} documents")
        rag.load_indices()

    rag.load_model()

    print("\n" + "=" * 60)
    print("Ready for queries!")
    print("=" * 60)
    print("\nExamples:")
    print("  - What did the fathers say about the Trinity?")
    print("  - Find commentary on John 1:1")
    print("  - How did Augustine view grace?")
    print("  - Ante-Nicene views on baptism")
    print("  - Christology in the Nicene fathers")
    print("\nType 'quit' to exit, 'stats' for statistics")

    while True:
        print("\n" + "-" * 40)
        try:
            query = input("Query: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not query:
            continue

        if query.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break

        if query.lower() == 'stats':
            stats = rag.get_statistics()
            print(f"\nStatistics:")
            print(f"  Documents in vector store: {stats['vector_store_count']}")
            print(f"  Bible references indexed: {stats['bible_references']}")
            print(f"  Topic categories: {stats['topics']}")
            continue

        print(f"\nSearching for: {query}")
        results = rag.natural_language_search(query, n_results=5)

        if results['interpretation']:
            print(f"\nQuery interpretation:")
            for key, value in results['interpretation'].items():
                print(f"  - {key}: {value}")

        if results['bible_results']:
            print(f"\n📖 Bible Reference Results ({len(results['bible_results'])} found):")
            for i, r in enumerate(results['bible_results'][:3], 1):
                print(f"\n  {i}. {r['bible_reference']}")
                print(f"     Author: {r['author']}")
                print(f"     Work: {r['work']}")
                print(f"     Ref: {r['reference']}")
                source_url = get_source_url(r['author'], r['work'])
                if source_url:
                    print(f"     🌐 Source: {source_url}")

        if results['semantic_results']:
            print(f"\n🔍 Semantic Search Results:")
            for i, r in enumerate(results['semantic_results'], 1):
                meta = r['metadata']
                author = meta.get('author', 'Unknown')
                work = meta.get('work', 'Unknown')
                period = meta.get('period', 'Unknown')
                reference = meta.get('reference', '')

                print(f"\n  {i}. [{r['score']:.3f}] {author}")
                print(f"     Work: {work}")
                print(f"     Period: {period}")
                print(f"     Reference: {reference}")
                print(f"     Topics: {meta.get('topics', 'general')}")

                source_url = get_source_url(author, work)
                if source_url:
                    print(f"     🌐 Source: {source_url}")

                md_link = get_markdown_link(author, work, period, reference)
                if md_link:
                    print(f"     📖 Local: {md_link}")

                preview = meta.get('text_preview', r['text'][:200])
                print(f"     Preview: {preview[:150]}...")


def main():
    import sys

    if len(sys.argv) > 1:
        command = sys.argv[1].lower()

        if command == 'build':
            print("Building vector store...")
            rag = PatrologiaRAG()
            rag.build_vector_store()
            print("Done!")

        elif command == 'stats':
            rag = PatrologiaRAG()
            stats = rag.get_statistics()
            print(json.dumps(stats, indent=2))

        elif command == 'search' and len(sys.argv) > 2:
            query = ' '.join(sys.argv[2:])
            rag = PatrologiaRAG()
            rag.init_chroma()
            rag.load_model()
            rag.load_indices()
            results = rag.natural_language_search(query)
            print(json.dumps(results, indent=2, default=str))

        elif command == 'interactive':
            interactive_search()

        else:
            print("Usage: rag_system.py [build|stats|search <query>|interactive]")
    else:
        interactive_search()


if __name__ == "__main__":
    main()
