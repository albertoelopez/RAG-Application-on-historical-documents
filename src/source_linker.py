#!/usr/bin/env python3
import json
import re
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).parent.parent
OUTPUT_DIR = BASE_DIR / "output"
EXTRACTED_DIR = BASE_DIR / "extracted" / "fathers"

NEW_ADVENT_BASE = "https://www.newadvent.org/fathers"


class SourceLinker:
    def __init__(self):
        self.work_to_files = {}
        self.file_to_work = {}
        self.work_metadata = {}
        self._build_mappings()

    def _build_mappings(self):
        if not EXTRACTED_DIR.exists():
            return

        for html_file in EXTRACTED_DIR.glob("*.htm"):
            filename = html_file.name
            file_id = html_file.stem

            try:
                with open(html_file, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read(5000)

                title_match = re.search(r'<title>CHURCH FATHERS:\s*([^<]+)</title>', content)
                if title_match:
                    full_title = title_match.group(1).strip()

                    author_match = re.search(r'\(([^)]+)\)\s*$', full_title)
                    author = author_match.group(1) if author_match else ""
                    work_title = re.sub(r'\s*\([^)]+\)\s*$', '', full_title).strip()

                    work_id = self._normalize_id(work_title)
                    author_id = self._normalize_id(author)

                    key = f"{author_id}.{work_id}"

                    if key not in self.work_to_files:
                        self.work_to_files[key] = []
                        self.work_metadata[key] = {
                            'author': author,
                            'work': work_title,
                            'base_url': f"{NEW_ADVENT_BASE}/{filename}"
                        }

                    self.work_to_files[key].append(filename)
                    self.file_to_work[filename] = key

            except Exception:
                continue

    def _normalize_id(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', '', text)
        text = re.sub(r'\s+', '-', text.strip())
        return text

    def get_source_url(self, author: str, work: str, book: int = 0, chapter: int = 0) -> Optional[str]:
        author_id = self._normalize_id(author)
        work_id = self._normalize_id(work)
        key = f"{author_id}.{work_id}"

        if key in self.work_metadata:
            return self.work_metadata[key]['base_url']

        author_parts = author_id.split('-')
        work_parts = work_id.split('-')

        best_match = None
        best_score = 0

        for stored_key in self.work_to_files:
            score = 0

            for part in author_parts[:2]:
                if len(part) > 2 and part in stored_key:
                    score += 2

            for part in work_parts[:3]:
                if len(part) > 3 and part in stored_key:
                    score += 1

            if score > best_score:
                best_score = score
                best_match = stored_key

        if best_match and best_score >= 3:
            return self.work_metadata[best_match]['base_url']

        return None

    def get_markdown_path(self, author: str, work: str, period: str) -> str:
        period_id = self._normalize_id(period)
        author_id = self._normalize_id(author)
        work_id = self._normalize_id(work)

        if "ante" in period.lower():
            period_dir = "ante-nicene"
        elif "post" in period.lower():
            period_dir = "post-nicene"
        else:
            period_dir = "nicene"

        return f"output/markdown/{period_dir}/{author_id}/{work_id}.md"

    def get_markdown_anchor(self, book: int = 0, chapter: int = 0, section: int = 0) -> str:
        parts = []
        if book > 0:
            parts.append(f"book-{book}")
        if chapter > 0:
            parts.append(f"chapter-{chapter}")
        if section > 0:
            parts.append(f"section-{section}")

        if parts:
            return "#" + "-".join(parts)
        return ""

    def format_reference(self, author: str, work: str, book: int = 0,
                        chapter: int = 0, section: int = 0) -> str:
        ref = f"{author}, {work}"
        parts = []
        if book > 0:
            parts.append(f"Book {book}")
        if chapter > 0:
            parts.append(f"Chapter {chapter}")
        if section > 0:
            parts.append(f"Section {section}")

        if parts:
            ref += " " + ".".join(parts)

        return ref


class EnhancedSearchResult:
    def __init__(self, result: Dict, linker: SourceLinker):
        self.result = result
        self.linker = linker
        self.metadata = result.get('metadata', {})

    @property
    def author(self) -> str:
        return self.metadata.get('author', 'Unknown')

    @property
    def work(self) -> str:
        return self.metadata.get('work', 'Unknown')

    @property
    def period(self) -> str:
        return self.metadata.get('period', '')

    @property
    def reference(self) -> str:
        return self.metadata.get('reference', '')

    @property
    def score(self) -> float:
        return self.result.get('score', 0)

    @property
    def text_preview(self) -> str:
        preview = self.metadata.get('text_preview', '')
        if not preview:
            preview = self.result.get('text', '')[:300]
        return preview

    @property
    def topics(self) -> List[str]:
        topics_str = self.metadata.get('topics', 'general')
        return topics_str.split(',')

    @property
    def source_url(self) -> Optional[str]:
        return self.linker.get_source_url(self.author, self.work)

    @property
    def markdown_path(self) -> str:
        return self.linker.get_markdown_path(self.author, self.work, self.period)

    @property
    def markdown_anchor(self) -> str:
        book = 0
        chapter = 0
        section = 0

        ref = self.reference
        book_match = re.search(r'\.(\d+)\.', ref)
        if book_match:
            book = int(book_match.group(1))

        parts = ref.split('.')
        if len(parts) >= 3:
            try:
                chapter = int(parts[-2])
                section = int(parts[-1])
            except ValueError:
                pass

        return self.linker.get_markdown_anchor(book, chapter, section)

    @property
    def full_markdown_link(self) -> str:
        return self.markdown_path + self.markdown_anchor

    def to_dict(self) -> Dict:
        return {
            'author': self.author,
            'work': self.work,
            'period': self.period,
            'reference': self.reference,
            'score': self.score,
            'text_preview': self.text_preview[:200] + "..." if len(self.text_preview) > 200 else self.text_preview,
            'topics': self.topics,
            'links': {
                'source_url': self.source_url,
                'markdown_path': self.markdown_path,
                'markdown_anchor': self.markdown_anchor,
                'full_markdown_link': self.full_markdown_link
            }
        }

    def format_display(self) -> str:
        lines = []
        lines.append(f"[{self.score:.3f}] {self.author}")
        lines.append(f"   Work: {self.work}")
        lines.append(f"   Period: {self.period}")
        lines.append(f"   Reference: {self.reference}")
        lines.append(f"   Topics: {', '.join(self.topics)}")

        if self.source_url:
            lines.append(f"   🌐 Source: {self.source_url}")

        lines.append(f"   📖 Local: {self.full_markdown_link}")
        lines.append(f"   Preview: {self.text_preview[:150]}...")

        return "\n".join(lines)


class BibleReferenceResult:
    def __init__(self, result: Dict, linker: SourceLinker):
        self.result = result
        self.linker = linker

    @property
    def bible_reference(self) -> str:
        return self.result.get('bible_reference', '')

    @property
    def author(self) -> str:
        return self.result.get('author', 'Unknown')

    @property
    def work(self) -> str:
        return self.result.get('work', 'Unknown')

    @property
    def section_reference(self) -> str:
        return self.result.get('reference', '')

    @property
    def source_url(self) -> Optional[str]:
        return self.linker.get_source_url(self.author, self.work)

    def format_display(self) -> str:
        lines = []
        lines.append(f"📜 {self.bible_reference}")
        lines.append(f"   Author: {self.author}")
        lines.append(f"   Work: {self.work}")
        lines.append(f"   Reference: {self.section_reference}")

        if self.source_url:
            lines.append(f"   🌐 Source: {self.source_url}")

        return "\n".join(lines)


def format_enhanced_results(query: str, results: Dict, linker: SourceLinker) -> str:
    output = []
    output.append("=" * 60)
    output.append(f"Query: {query}")
    output.append("=" * 60)

    interpretation = results.get('interpretation', {})
    if interpretation:
        output.append("\nQuery Interpretation:")
        for key, value in interpretation.items():
            output.append(f"  • {key}: {value}")

    bible_results = results.get('bible_results', [])
    if bible_results:
        output.append(f"\n📖 Bible Reference Matches ({len(bible_results)} found):")
        for i, r in enumerate(bible_results[:5], 1):
            br = BibleReferenceResult(r, linker)
            output.append(f"\n  {i}. {br.format_display()}")

    semantic_results = results.get('semantic_results', [])
    if semantic_results:
        output.append(f"\n🔍 Semantic Search Results ({len(semantic_results)} found):")
        for i, r in enumerate(semantic_results, 1):
            er = EnhancedSearchResult(r, linker)
            output.append(f"\n  {i}. {er.format_display()}")

    return "\n".join(output)


if __name__ == "__main__":
    linker = SourceLinker()
    print(f"Loaded {len(linker.work_to_files)} work mappings")

    test_url = linker.get_source_url("Augustine", "On the Trinity")
    print(f"Augustine On the Trinity URL: {test_url}")

    test_path = linker.get_markdown_path("Augustine", "On the Trinity", "Nicene")
    print(f"Markdown path: {test_path}")

    anchor = linker.get_markdown_anchor(1, 6, 9)
    print(f"Anchor: {anchor}")
