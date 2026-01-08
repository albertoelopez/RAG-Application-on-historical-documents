#!/usr/bin/env python3
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import chromadb
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import json
import time
import re

from chapter_extractor import (
    ChapterExtractor, ExtractedDocument, create_chunks_with_chapters
)
from semantic_chunker import SemanticChunker


@dataclass
class IngestionStats:
    files_processed: int = 0
    files_skipped: int = 0
    chunks_created: int = 0
    chapters_extracted: int = 0
    works_with_chapters: int = 0
    works_without_chapters: int = 0
    errors: List[Dict] = None

    def __post_init__(self):
        if self.errors is None:
            self.errors = []

    def to_dict(self) -> Dict:
        return {
            'files_processed': self.files_processed,
            'files_skipped': self.files_skipped,
            'chunks_created': self.chunks_created,
            'chapters_extracted': self.chapters_extracted,
            'works_with_chapters': self.works_with_chapters,
            'works_without_chapters': self.works_without_chapters,
            'chapter_coverage': self.works_with_chapters / max(1, self.works_with_chapters + self.works_without_chapters),
            'error_count': len(self.errors)
        }


class ChapterAwareIngester:
    TITLE_CHAPTER_PATTERNS = [
        re.compile(r'Homily\s+(\d+|[IVXLCDM]+)', re.IGNORECASE),
        re.compile(r'Sermon\s+(\d+|[IVXLCDM]+)', re.IGNORECASE),
        re.compile(r'Letter\s+(\d+|[IVXLCDM]+)', re.IGNORECASE),
        re.compile(r'Epistle\s+(\d+|[IVXLCDM]+)', re.IGNORECASE),
        re.compile(r'Tractate\s+(\d+|[IVXLCDM]+)', re.IGNORECASE),
        re.compile(r'Book\s+(\d+|[IVXLCDM]+)', re.IGNORECASE),
        re.compile(r'Discourse\s+(\d+|[IVXLCDM]+)', re.IGNORECASE),
        re.compile(r'\(Book\s+(\d+|[IVXLCDM]+)\)', re.IGNORECASE),
        re.compile(r'Psalm\s+(\d+)', re.IGNORECASE),
    ]

    def __init__(
        self,
        fathers_dir: str = "extracted/fathers",
        chroma_path: str = "chroma_db",
        collection_name: str = "church_fathers",
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        batch_size: int = 100
    ):
        self.fathers_dir = Path(fathers_dir)
        self.chroma_path = Path(chroma_path)
        self.collection_name = collection_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.batch_size = batch_size

        self.extractor = ChapterExtractor()
        self.chunker = SemanticChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_context_prefix=True
        )
        self.stats = IngestionStats()

        self.client = None
        self.collection = None

    def _connect_db(self):
        self.client = chromadb.PersistentClient(path=str(self.chroma_path))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def _extract_chapter_from_title(self, title: str, work_title: str) -> Optional[str]:
        for pattern in self.TITLE_CHAPTER_PATTERNS:
            match = pattern.search(title) or pattern.search(work_title)
            if match:
                num = match.group(1)
                chapter_type = pattern.pattern.split('\\s')[0].replace('\\(', '').title()
                return f"{chapter_type} {num}"
        return None

    def _extract_work_series(self, work_title: str) -> Optional[str]:
        series_patterns = [
            (r'(.+?)\s+\(Book\s+', 'book'),
            (r'(.+?),?\s+Book\s+\d+', 'book'),
            (r'Homil\w*\s+on\s+(.+)', 'homilies'),
            (r'(.+?),?\s+Homily\s+\d+', 'homilies'),
            (r'Exposition\s+on\s+(.+)', 'exposition'),
        ]

        for pattern, series_type in series_patterns:
            match = re.search(pattern, work_title, re.IGNORECASE)
            if match:
                return match.group(1).strip()

        return None

    def process_file(self, filepath: Path) -> List[Dict[str, Any]]:
        try:
            doc = self.extractor.extract_from_file(str(filepath))

            if not doc.full_text or len(doc.full_text.strip()) < 50:
                self.stats.files_skipped += 1
                return []

            chapter_from_title = self._extract_chapter_from_title(
                doc.metadata.get('page_title', ''),
                doc.work_title
            )

            has_valid_chapter = False

            if len(doc.chapters) == 1 and chapter_from_title:
                doc.chapters[0]['chapter_info'].chapter_title = chapter_from_title
                doc.chapters[0]['chapter_info'].raw_marker = chapter_from_title
                has_valid_chapter = True
            elif len(doc.chapters) > 1:
                has_valid_chapter = True
            elif doc.chapters and doc.chapters[0]['chapter_info'].chapter_title != 'Full Text':
                has_valid_chapter = True

            if has_valid_chapter:
                self.stats.works_with_chapters += 1
            else:
                self.stats.works_without_chapters += 1

            work_series = self._extract_work_series(doc.work_title)

            chunks = []
            for chapter_data in doc.chapters:
                chapter_info = chapter_data['chapter_info']
                chapter_text = chapter_data['text']

                if not chapter_text.strip():
                    continue

                chapter_label = chapter_info.raw_marker or chapter_info.chapter_title
                if chapter_info.chapter_number and chapter_label == 'Full Text':
                    chapter_label = f"{chapter_info.chapter_type.title()} {chapter_info.chapter_number}"

                chapter_chunks = self.chunker.chunk_document(
                    text=chapter_text,
                    author=doc.author,
                    work=doc.work_title,
                    chapter=chapter_label,
                    additional_metadata={
                        'chapter_number': chapter_info.chapter_number,
                        'chapter_type': chapter_info.chapter_type,
                        'source_file': doc.filename,
                        'work_series': work_series,
                        'has_chapter_structure': has_valid_chapter
                    }
                )

                chunks.extend(chapter_chunks)
                self.stats.chapters_extracted += 1

            self.stats.files_processed += 1
            self.stats.chunks_created += len(chunks)

            return chunks

        except Exception as e:
            self.stats.errors.append({
                'file': str(filepath),
                'error': str(e)
            })
            return []

    def ingest_all(
        self,
        clear_existing: bool = False,
        progress_callback=None
    ) -> IngestionStats:
        self._connect_db()

        if clear_existing:
            try:
                self.client.delete_collection(self.collection_name)
                self.collection = self.client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"}
                )
            except Exception:
                pass

        files = list(self.fathers_dir.glob("*.htm"))
        total_files = len(files)

        all_chunks = []
        batch_ids = []
        batch_documents = []
        batch_metadatas = []

        for idx, filepath in enumerate(files):
            chunks = self.process_file(filepath)

            for chunk in chunks:
                chunk_id = f"{chunk['id']}_{int(time.time() * 1000)}"
                batch_ids.append(chunk_id)
                batch_documents.append(chunk.get('text_for_embedding', chunk['text']))
                batch_metadatas.append({
                    'author': chunk['metadata'].get('author', 'Unknown'),
                    'work': chunk['metadata'].get('work', 'Unknown'),
                    'chapter': chunk['metadata'].get('chapter', 'Unknown'),
                    'chapter_number': chunk['metadata'].get('chapter_number') or 0,
                    'chapter_type': chunk['metadata'].get('chapter_type', 'unknown'),
                    'chunk_index': chunk['metadata'].get('chunk_index', 0),
                    'source_file': chunk['metadata'].get('source_file', ''),
                    'text': chunk['text']
                })

            if len(batch_ids) >= self.batch_size:
                self._store_batch(batch_ids, batch_documents, batch_metadatas)
                batch_ids = []
                batch_documents = []
                batch_metadatas = []

            if progress_callback and idx % 100 == 0:
                progress_callback(idx, total_files, self.stats)

        if batch_ids:
            self._store_batch(batch_ids, batch_documents, batch_metadatas)

        return self.stats

    def _store_batch(
        self,
        ids: List[str],
        documents: List[str],
        metadatas: List[Dict]
    ):
        try:
            self.collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas
            )
        except Exception as e:
            self.stats.errors.append({
                'batch_size': len(ids),
                'error': str(e)
            })

    def get_coverage_report(self) -> Dict:
        self._connect_db()

        total_docs = self.collection.count()

        sample = self.collection.get(
            limit=1000,
            include=['metadatas']
        )

        chapters_with_metadata = 0
        chapters_unknown = 0
        authors = set()
        works = set()
        chapter_types = {}

        for meta in sample['metadatas']:
            chapter = meta.get('chapter', 'Unknown')
            author = meta.get('author', 'Unknown')
            work = meta.get('work', 'Unknown')
            chapter_type = meta.get('chapter_type', 'unknown')

            authors.add(author)
            works.add(work)

            if chapter and chapter != 'Unknown':
                chapters_with_metadata += 1
            else:
                chapters_unknown += 1

            chapter_types[chapter_type] = chapter_types.get(chapter_type, 0) + 1

        sample_size = len(sample['metadatas'])
        coverage = chapters_with_metadata / max(1, sample_size)

        return {
            'total_documents': total_docs,
            'sample_size': sample_size,
            'chapters_with_metadata': chapters_with_metadata,
            'chapters_unknown': chapters_unknown,
            'chapter_coverage': coverage,
            'unique_authors': len(authors),
            'unique_works': len(works),
            'chapter_types': chapter_types,
            'meets_80_percent_goal': coverage >= 0.80
        }


def run_ingestion(
    fathers_dir: str = "extracted/fathers",
    chroma_path: str = "chroma_db",
    clear_existing: bool = True
) -> Dict:
    def progress(current, total, stats):
        pct = (current / total) * 100
        print(f"Progress: {current}/{total} ({pct:.1f}%) - Chunks: {stats.chunks_created}")

    ingester = ChapterAwareIngester(
        fathers_dir=fathers_dir,
        chroma_path=chroma_path
    )

    print("Starting re-ingestion with chapter metadata extraction...")
    print(f"Source: {fathers_dir}")
    print(f"Target: {chroma_path}")

    stats = ingester.ingest_all(
        clear_existing=clear_existing,
        progress_callback=progress
    )

    print("\n=== Ingestion Complete ===")
    print(json.dumps(stats.to_dict(), indent=2))

    print("\n=== Coverage Report ===")
    report = ingester.get_coverage_report()
    print(json.dumps(report, indent=2))

    return {
        'stats': stats.to_dict(),
        'coverage': report
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Re-ingest Church Fathers with chapter metadata")
    parser.add_argument("--fathers-dir", default="extracted/fathers", help="Path to HTML files")
    parser.add_argument("--chroma-path", default="chroma_db", help="Path to ChromaDB")
    parser.add_argument("--no-clear", action="store_true", help="Don't clear existing data")
    parser.add_argument("--report-only", action="store_true", help="Only show coverage report")

    args = parser.parse_args()

    if args.report_only:
        ingester = ChapterAwareIngester(
            fathers_dir=args.fathers_dir,
            chroma_path=args.chroma_path
        )
        report = ingester.get_coverage_report()
        print(json.dumps(report, indent=2))
    else:
        result = run_ingestion(
            fathers_dir=args.fathers_dir,
            chroma_path=args.chroma_path,
            clear_existing=not args.no_clear
        )
