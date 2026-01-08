#!/usr/bin/env python3
import re
import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from bs4 import BeautifulSoup
import html


@dataclass
class ChapterInfo:
    chapter_number: Optional[int]
    chapter_title: str
    chapter_type: str
    raw_marker: str


@dataclass
class ExtractedDocument:
    filename: str
    author: str
    work_title: str
    full_text: str
    chapters: List[Dict[str, Any]]
    metadata: Dict[str, Any]


class ChapterExtractor:
    CHAPTER_PATTERNS = [
        re.compile(r'^Chapter\s+(\d+|[IVXLCDM]+)\.?\s*(.*)$', re.IGNORECASE),
        re.compile(r'^CHAPTER\s+(\d+|[IVXLCDM]+)\.?\s*(.*)$'),
        re.compile(r'^Book\s+(\d+|[IVXLCDM]+)\.?\s*(.*)$', re.IGNORECASE),
        re.compile(r'^BOOK\s+(\d+|[IVXLCDM]+)\.?\s*(.*)$'),
        re.compile(r'^Homily\s+(\d+|[IVXLCDM]+)\.?\s*(.*)$', re.IGNORECASE),
        re.compile(r'^Sermon\s+(\d+|[IVXLCDM]+)\.?\s*(.*)$', re.IGNORECASE),
        re.compile(r'^Epistle\s+(\d+|[IVXLCDM]+)\.?\s*(.*)$', re.IGNORECASE),
        re.compile(r'^Letter\s+(\d+|[IVXLCDM]+)\.?\s*(.*)$', re.IGNORECASE),
        re.compile(r'^Tractate\s+(\d+|[IVXLCDM]+)\.?\s*(.*)$', re.IGNORECASE),
        re.compile(r'^Discourse\s+(\d+|[IVXLCDM]+)\.?\s*(.*)$', re.IGNORECASE),
        re.compile(r'^Part\s+(\d+|[IVXLCDM]+)\.?\s*(.*)$', re.IGNORECASE),
        re.compile(r'^Section\s+(\d+|[IVXLCDM]+)\.?\s*(.*)$', re.IGNORECASE),
        re.compile(r'^(?:(\d+)\.\s*)(.+)$'),
    ]

    ROMAN_NUMERALS = {
        'I': 1, 'II': 2, 'III': 3, 'IV': 4, 'V': 5,
        'VI': 6, 'VII': 7, 'VIII': 8, 'IX': 9, 'X': 10,
        'XI': 11, 'XII': 12, 'XIII': 13, 'XIV': 14, 'XV': 15,
        'XVI': 16, 'XVII': 17, 'XVIII': 18, 'XIX': 19, 'XX': 20,
        'XXI': 21, 'XXII': 22, 'XXIII': 23, 'XXIV': 24, 'XXV': 25,
        'XXX': 30, 'XL': 40, 'L': 50, 'LX': 60, 'LXX': 70,
        'LXXX': 80, 'XC': 90, 'C': 100
    }

    AUTHOR_PATTERNS = {
        'augustine': ['Augustine', 'St. Augustine', 'Saint Augustine'],
        'chrysostom': ['Chrysostom', 'John Chrysostom', 'St. John Chrysostom'],
        'jerome': ['Jerome', 'St. Jerome'],
        'ambrose': ['Ambrose', 'St. Ambrose'],
        'athanasius': ['Athanasius', 'St. Athanasius'],
        'basil': ['Basil', 'Basil the Great', 'St. Basil'],
        'gregory_nyssa': ['Gregory of Nyssa', 'Gregory, Bishop of Nyssa'],
        'gregory_nazianzen': ['Gregory Nazianzen', 'Gregory of Nazianzus'],
        'origen': ['Origen'],
        'tertullian': ['Tertullian'],
        'cyprian': ['Cyprian', 'St. Cyprian'],
        'irenaeus': ['Irenaeus', 'St. Irenaeus'],
        'justin': ['Justin Martyr', 'Justin', 'St. Justin'],
        'clement_alexandria': ['Clement of Alexandria', 'Clement'],
        'clement_rome': ['Clement of Rome', '1 Clement'],
        'ignatius': ['Ignatius', 'St. Ignatius'],
        'polycarp': ['Polycarp', 'St. Polycarp'],
        'eusebius': ['Eusebius', 'Eusebius of Caesarea'],
        'cyril_jerusalem': ['Cyril of Jerusalem'],
        'cyril_alexandria': ['Cyril of Alexandria'],
        'leo': ['Leo the Great', 'Pope Leo'],
        'gregory_great': ['Gregory the Great', 'Pope Gregory'],
        'hilary': ['Hilary of Poitiers', 'Hilary'],
        'lactantius': ['Lactantius'],
        'theodoret': ['Theodoret'],
        'ephrem': ['Ephrem', 'Ephraim', 'St. Ephrem'],
    }

    def __init__(self):
        self.stats = {
            'files_processed': 0,
            'chapters_found': 0,
            'authors_identified': 0,
            'works_identified': 0,
            'errors': []
        }

    def _roman_to_int(self, roman: str) -> Optional[int]:
        roman = roman.upper().strip()
        if roman in self.ROMAN_NUMERALS:
            return self.ROMAN_NUMERALS[roman]

        try:
            result = 0
            i = 0
            values = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}
            while i < len(roman):
                if i + 1 < len(roman) and values.get(roman[i], 0) < values.get(roman[i + 1], 0):
                    result += values.get(roman[i + 1], 0) - values.get(roman[i], 0)
                    i += 2
                else:
                    result += values.get(roman[i], 0)
                    i += 1
            return result if result > 0 else None
        except (KeyError, ValueError):
            return None

    def _parse_chapter_number(self, num_str: str) -> Optional[int]:
        num_str = num_str.strip()
        if num_str.isdigit():
            return int(num_str)
        return self._roman_to_int(num_str)

    def _extract_chapter_type(self, text: str) -> str:
        text_lower = text.lower()
        if 'book' in text_lower:
            return 'book'
        elif 'homily' in text_lower:
            return 'homily'
        elif 'sermon' in text_lower:
            return 'sermon'
        elif 'epistle' in text_lower or 'letter' in text_lower:
            return 'letter'
        elif 'tractate' in text_lower:
            return 'tractate'
        elif 'discourse' in text_lower:
            return 'discourse'
        elif 'part' in text_lower:
            return 'part'
        elif 'section' in text_lower:
            return 'section'
        return 'chapter'

    def _parse_chapter_marker(self, text: str) -> Optional[ChapterInfo]:
        text = text.strip()
        if not text:
            return None

        for pattern in self.CHAPTER_PATTERNS:
            match = pattern.match(text)
            if match:
                groups = match.groups()
                num_str = groups[0] if groups else None
                title = groups[1].strip() if len(groups) > 1 else ''

                chapter_num = self._parse_chapter_number(num_str) if num_str else None
                chapter_type = self._extract_chapter_type(text)

                return ChapterInfo(
                    chapter_number=chapter_num,
                    chapter_title=title,
                    chapter_type=chapter_type,
                    raw_marker=text
                )

        return None

    def _extract_author_from_title(self, title: str) -> Optional[str]:
        for canonical, aliases in self.AUTHOR_PATTERNS.items():
            for alias in aliases:
                if alias.lower() in title.lower():
                    return aliases[0]

        paren_match = re.search(r'\(([^)]+)\)', title)
        if paren_match:
            potential_author = paren_match.group(1).strip()
            if len(potential_author) > 2 and not potential_author.isdigit():
                return potential_author

        return None

    SKIP_HEADERS = [
        'about this page',
        'source',
        'contact information',
        'copyright',
        'notes',
        'footnotes',
        'bibliography',
        'references'
    ]

    def _should_skip_header(self, text: str) -> bool:
        text_lower = text.lower().strip()
        return any(skip in text_lower for skip in self.SKIP_HEADERS)

    def _is_toc_page(self, soup: BeautifulSoup) -> bool:
        body = soup.find('body') or soup
        paragraphs = body.find_all('p')

        if not paragraphs:
            return True

        link_only_paragraphs = 0
        content_paragraphs = 0

        for p in paragraphs:
            text = p.get_text(strip=True)
            links = p.find_all('a')

            if not text:
                continue

            link_text = ' '.join([a.get_text(strip=True) for a in links])
            non_link_text = text.replace(link_text, '').strip()

            if len(non_link_text) < 20 and links:
                link_only_paragraphs += 1
            elif len(text) > 50:
                content_paragraphs += 1

        if content_paragraphs == 0 and link_only_paragraphs > 0:
            return True

        return False

    def _extract_work_from_h1(self, soup: BeautifulSoup) -> Optional[str]:
        h1 = soup.find('h1')
        if h1:
            return h1.get_text(strip=True)
        return None

    def _clean_text(self, text: str) -> str:
        text = html.unescape(text)
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        return text

    def extract_from_html(self, html_content: str, filename: str = "") -> ExtractedDocument:
        soup = BeautifulSoup(html_content, 'html.parser')

        title_tag = soup.find('title')
        page_title = title_tag.get_text(strip=True) if title_tag else ""
        page_title = page_title.replace('CHURCH FATHERS:', '').strip()

        author = self._extract_author_from_title(page_title)
        work_title = self._extract_work_from_h1(soup) or page_title

        if author and work_title:
            work_title = work_title.replace(f'({author})', '').strip()

        for script in soup(["script", "style", "nav", "header", "footer"]):
            script.decompose()

        if self._is_toc_page(soup):
            return ExtractedDocument(
                filename=filename,
                author=author or "Unknown",
                work_title=work_title or "Unknown",
                full_text="",
                chapters=[],
                metadata={
                    'page_title': page_title,
                    'is_toc_page': True,
                    'total_chapters': 0,
                    'total_words': 0,
                    'has_structure': False
                }
            )

        chapters = []
        current_chapter = None
        current_content = []

        h2_tags = soup.find_all('h2')

        if h2_tags:
            body_content = soup.find('body') or soup

            for element in body_content.descendants:
                if element.name == 'h2':
                    if current_chapter is not None:
                        chapter_text = self._clean_text(' '.join(current_content))
                        if chapter_text:
                            chapters.append({
                                'chapter_info': current_chapter,
                                'text': chapter_text,
                                'word_count': len(chapter_text.split())
                            })

                    h2_text = element.get_text(strip=True)

                    if self._should_skip_header(h2_text):
                        continue

                    chapter_info = self._parse_chapter_marker(h2_text)

                    if chapter_info:
                        current_chapter = chapter_info
                        current_content = []
                    else:
                        current_chapter = ChapterInfo(
                            chapter_number=len(chapters) + 1,
                            chapter_title=h2_text,
                            chapter_type='section',
                            raw_marker=h2_text
                        )
                        current_content = []

                elif hasattr(element, 'name') and element.name in ['p', 'div', 'blockquote']:
                    if current_chapter is not None:
                        text = element.get_text(strip=True)
                        if text:
                            current_content.append(text)

            if current_chapter is not None and current_content:
                chapter_text = self._clean_text(' '.join(current_content))
                if chapter_text:
                    chapters.append({
                        'chapter_info': current_chapter,
                        'text': chapter_text,
                        'word_count': len(chapter_text.split())
                    })

        if not chapters:
            full_text = self._clean_text(soup.get_text())
            if full_text:
                chapter_label = work_title or page_title or 'Full Text'
                chapter_info = self._parse_chapter_marker(chapter_label)
                if not chapter_info:
                    chapter_info = ChapterInfo(
                        chapter_number=1,
                        chapter_title=chapter_label,
                        chapter_type='document',
                        raw_marker=chapter_label
                    )
                chapters.append({
                    'chapter_info': chapter_info,
                    'text': full_text,
                    'word_count': len(full_text.split())
                })

        full_text = ' '.join([ch['text'] for ch in chapters])

        self.stats['files_processed'] += 1
        self.stats['chapters_found'] += len(chapters)
        if author:
            self.stats['authors_identified'] += 1
        if work_title:
            self.stats['works_identified'] += 1

        return ExtractedDocument(
            filename=filename,
            author=author or "Unknown",
            work_title=work_title or "Unknown",
            full_text=full_text,
            chapters=chapters,
            metadata={
                'page_title': page_title,
                'total_chapters': len(chapters),
                'total_words': len(full_text.split()),
                'has_structure': len(chapters) > 1
            }
        )

    def extract_from_file(self, filepath: str) -> ExtractedDocument:
        path = Path(filepath)
        try:
            with open(path, 'r', encoding='utf-8', errors='replace') as f:
                content = f.read()
            return self.extract_from_html(content, path.name)
        except Exception as e:
            self.stats['errors'].append({'file': str(path), 'error': str(e)})
            return ExtractedDocument(
                filename=path.name,
                author="Unknown",
                work_title="Unknown",
                full_text="",
                chapters=[],
                metadata={'error': str(e)}
            )

    def extract_all_from_directory(self, directory: str, pattern: str = "*.htm") -> List[ExtractedDocument]:
        path = Path(directory)
        documents = []

        for filepath in sorted(path.glob(pattern)):
            doc = self.extract_from_file(str(filepath))
            if doc.full_text:
                documents.append(doc)

        return documents

    def get_stats(self) -> Dict[str, Any]:
        return self.stats.copy()


def create_chunks_with_chapters(
    doc: ExtractedDocument,
    chunk_size: int = 512,
    chunk_overlap: int = 64
) -> List[Dict[str, Any]]:
    from semantic_chunker import SemanticChunker

    chunker = SemanticChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_context_prefix=True
    )

    all_chunks = []

    for chapter_data in doc.chapters:
        chapter_info = chapter_data['chapter_info']
        chapter_text = chapter_data['text']

        if not chapter_text.strip():
            continue

        chapter_label = f"{chapter_info.chapter_type.title()} {chapter_info.chapter_number or ''}"
        if chapter_info.chapter_title:
            chapter_label += f": {chapter_info.chapter_title}"
        chapter_label = chapter_label.strip()

        chunks = chunker.chunk_document(
            text=chapter_text,
            author=doc.author,
            work=doc.work_title,
            chapter=chapter_label,
            additional_metadata={
                'chapter_number': chapter_info.chapter_number,
                'chapter_type': chapter_info.chapter_type,
                'chapter_title': chapter_info.chapter_title,
                'source_file': doc.filename
            }
        )

        all_chunks.extend(chunks)

    return all_chunks


chapter_extractor = ChapterExtractor()


def extract_chapters(html_content: str, filename: str = "") -> ExtractedDocument:
    return chapter_extractor.extract_from_html(html_content, filename)


def extract_chapters_from_file(filepath: str) -> ExtractedDocument:
    return chapter_extractor.extract_from_file(filepath)


def get_extraction_stats() -> Dict[str, Any]:
    return chapter_extractor.get_stats()
