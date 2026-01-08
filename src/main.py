#!/usr/bin/env python3

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).parent))

from parser import parse_html_file, extract_sections, clean_text, extract_biblical_refs
from transformer import (
    build_reference, create_section, create_chapter, create_book,
    create_author, create_genre, create_period, assemble_complete_structure,
    normalize_reference_part
)
from json_generator import JSONGenerator
from markdown_generator import MarkdownGenerator


BASE_DIR = Path(__file__).parent.parent
FATHERS_DIR = BASE_DIR / "extracted" / "fathers"
CONFIG_DIR = BASE_DIR / "config"
OUTPUT_DIR = BASE_DIR / "output"


def load_catalog() -> Dict:
    catalog_path = CONFIG_DIR / "authors_catalog_complete.json"
    with open(catalog_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def find_files_for_work(work_meta: Dict) -> List[Path]:
    files = []
    file_patterns = work_meta.get('files', [])

    for pattern in file_patterns:
        file_path = FATHERS_DIR / pattern
        if file_path.exists():
            files.append(file_path)

    return sorted(files, key=lambda x: x.name)


def parse_work_content(work_files: List[Path], work_meta: Dict) -> Dict:
    structure = work_meta.get('structure', 'section-only')

    if structure == 'book-chapter-section':
        return parse_book_chapter_section_work(work_files, work_meta)
    elif structure == 'chapter-section':
        return parse_chapter_section_work(work_files, work_meta)
    elif structure == 'letter-section':
        return parse_letter_section_work(work_files, work_meta)
    else:
        return parse_simple_work(work_files, work_meta)


def parse_simple_work(work_files: List[Path], work_meta: Dict) -> Dict:
    sections = []

    for file_path in work_files:
        try:
            parsed = parse_html_file(str(file_path))

            for section_data in parsed.get('sections', []):
                paragraphs = section_data.get('paragraphs', [])
                for para in paragraphs:
                    sections.append({
                        'text': para,
                        'heading': section_data.get('heading', ''),
                        'biblicalReferences': []
                    })

            for ref in parsed.get('biblical_references', []):
                if sections:
                    sections[-1].setdefault('biblicalReferences', []).append({
                        'reference': ref.get('reference', ''),
                        'type': 'citation'
                    })
        except Exception as e:
            print(f"  Warning: Could not parse {file_path.name}: {e}")

    return {'sections': sections}


def parse_chapter_section_work(work_files: List[Path], work_meta: Dict) -> Dict:
    chapters = []

    if len(work_files) == 1:
        try:
            parsed = parse_html_file(str(work_files[0]))
            current_chapter = None
            chapter_num = 0

            for section_data in parsed.get('sections', []):
                if section_data.get('level') in ['h1', 'h2']:
                    if current_chapter and current_chapter.get('sections'):
                        chapters.append(current_chapter)

                    chapter_num += 1
                    current_chapter = {
                        'number': chapter_num,
                        'title': section_data.get('heading', ''),
                        'sections': []
                    }
                elif current_chapter:
                    for para in section_data.get('paragraphs', []):
                        current_chapter['sections'].append({
                            'text': para,
                            'biblicalReferences': []
                        })

            if current_chapter and current_chapter.get('sections'):
                chapters.append(current_chapter)

        except Exception as e:
            print(f"  Warning: Could not parse {work_files[0].name}: {e}")
    else:
        for idx, file_path in enumerate(work_files, start=1):
            try:
                parsed = parse_html_file(str(file_path))

                sections = []
                for section_data in parsed.get('sections', []):
                    for para in section_data.get('paragraphs', []):
                        sections.append({
                            'text': para,
                            'biblicalReferences': []
                        })

                if sections:
                    chapters.append({
                        'number': idx,
                        'title': parsed.get('title', f'Chapter {idx}'),
                        'sections': sections
                    })
            except Exception as e:
                print(f"  Warning: Could not parse {file_path.name}: {e}")

    return {'chapters': chapters}


def parse_letter_section_work(work_files: List[Path], work_meta: Dict) -> Dict:
    letters = []

    for idx, file_path in enumerate(work_files, start=1):
        try:
            parsed = parse_html_file(str(file_path))

            sections = []
            for section_data in parsed.get('sections', []):
                for para in section_data.get('paragraphs', []):
                    sections.append({
                        'text': para,
                        'biblicalReferences': []
                    })

            if sections:
                letter_num = idx
                match = re.search(r'(\d+)\.htm$', file_path.name)
                if match:
                    letter_num = int(match.group(1)) % 1000
                    if letter_num == 0:
                        letter_num = idx

                letters.append({
                    'number': letter_num,
                    'title': parsed.get('title', f'Letter {letter_num}'),
                    'sections': sections
                })
        except Exception as e:
            print(f"  Warning: Could not parse {file_path.name}: {e}")

    return {'letters': letters}


def parse_book_chapter_section_work(work_files: List[Path], work_meta: Dict) -> Dict:
    books = []
    num_books = work_meta.get('books', 5)

    files_by_book = {}
    for file_path in work_files:
        match = re.search(r'(\d{4})(\d{2})?(\d+)?\.htm$', file_path.name)
        if match:
            prefix = match.group(1)
            book_num = int(match.group(2)) if match.group(2) else 1
            if book_num not in files_by_book:
                files_by_book[book_num] = []
            files_by_book[book_num].append(file_path)

    if not files_by_book:
        files_by_book[1] = work_files

    for book_num in sorted(files_by_book.keys()):
        book_files = sorted(files_by_book[book_num], key=lambda x: x.name)
        chapters = []

        for chapter_idx, file_path in enumerate(book_files, start=1):
            try:
                parsed = parse_html_file(str(file_path))

                sections = []
                for section_data in parsed.get('sections', []):
                    for para in section_data.get('paragraphs', []):
                        sections.append({
                            'text': para,
                            'biblicalReferences': []
                        })

                if sections:
                    chapters.append({
                        'number': chapter_idx,
                        'title': parsed.get('title', ''),
                        'sections': sections
                    })
            except Exception as e:
                print(f"  Warning: Could not parse {file_path.name}: {e}")

        if chapters:
            books.append({
                'number': book_num,
                'title': f'Book {book_num}',
                'chapters': chapters
            })

    return {'books': books}


def transform_to_bible_structure(
    parsed_content: Dict,
    author_meta: Dict,
    work_meta: Dict
) -> Dict:
    author_name = author_meta['name']
    work_title = work_meta['title']
    structure = work_meta.get('structure', 'section-only')

    work = {
        'id': work_meta.get('id', normalize_reference_part(work_title)),
        'title': work_title,
        'order': work_meta.get('order', 1),
        'structure': structure
    }

    if structure == 'book-chapter-section':
        books = []
        for book_data in parsed_content.get('books', []):
            chapters = []
            for chapter_data in book_data.get('chapters', []):
                sections = []
                for idx, section_data in enumerate(chapter_data.get('sections', []), start=1):
                    ref = f"{author_name}.{work_title}.{book_data['number']}.{chapter_data['number']}.{idx}"
                    sections.append({
                        'number': idx,
                        'text': section_data.get('text', ''),
                        'reference': ref,
                        'biblicalReferences': section_data.get('biblicalReferences', [])
                    })
                if sections:
                    chapters.append({
                        'number': chapter_data['number'],
                        'title': chapter_data.get('title', ''),
                        'sections': sections
                    })
            if chapters:
                books.append({
                    'number': book_data['number'],
                    'title': book_data.get('title', ''),
                    'chapters': chapters
                })
        work['books'] = books

    elif structure in ['chapter-section', 'letter-section']:
        chapters = []
        source_key = 'letters' if structure == 'letter-section' else 'chapters'

        for chapter_data in parsed_content.get(source_key, []):
            sections = []
            for idx, section_data in enumerate(chapter_data.get('sections', []), start=1):
                ref = f"{author_name}.{work_title}.{chapter_data['number']}.{idx}"
                sections.append({
                    'number': idx,
                    'text': section_data.get('text', ''),
                    'reference': ref,
                    'biblicalReferences': section_data.get('biblicalReferences', [])
                })
            if sections:
                chapters.append({
                    'number': chapter_data['number'],
                    'title': chapter_data.get('title', ''),
                    'sections': sections
                })
        work['chapters'] = chapters

    else:
        sections = []
        for idx, section_data in enumerate(parsed_content.get('sections', []), start=1):
            ref = f"{author_name}.{work_title}.{idx}"
            sections.append({
                'number': idx,
                'text': section_data.get('text', ''),
                'reference': ref,
                'biblicalReferences': section_data.get('biblicalReferences', [])
            })
        work['sections'] = sections

    return work


def process_author(author_meta: Dict) -> tuple:
    author_name = author_meta['name']
    print(f"\nProcessing: {author_name}")

    works = []
    work_list = author_meta.get('works', [])

    for work_idx, work_meta in enumerate(work_list, start=1):
        work_title = work_meta.get('title', f'Work {work_idx}')
        print(f"  - {work_title}")

        work_files = find_files_for_work(work_meta)

        if not work_files:
            print(f"    Warning: No files found for {work_title}")
            continue

        print(f"    Found {len(work_files)} file(s)")

        parsed_content = parse_work_content(work_files, work_meta)

        work_meta_enhanced = {**work_meta, 'order': work_idx}
        transformed = transform_to_bible_structure(parsed_content, author_meta, work_meta_enhanced)

        section_count = count_sections(transformed)
        print(f"    Processed {section_count} sections")

        works.append(transformed)

    return (author_meta, works)


def count_sections(work: Dict) -> int:
    count = 0
    if 'books' in work:
        for book in work['books']:
            for chapter in book.get('chapters', []):
                count += len(chapter.get('sections', []))
    elif 'chapters' in work:
        for chapter in work['chapters']:
            count += len(chapter.get('sections', []))
    elif 'sections' in work:
        count += len(work['sections'])
    return count


def build_complete_structure(catalog: Dict) -> Dict:
    periods_meta = {p['id']: p for p in catalog.get('periods', [])}
    genres_meta = {g['id']: g for g in catalog.get('genres', [])}

    periods_data = {}

    for author_meta in catalog.get('authors', []):
        period_id = author_meta.get('period', 'ante-nicene')

        if period_id not in periods_data:
            periods_data[period_id] = {}

        author_with_works = process_author(author_meta)
        author_meta_result, works = author_with_works

        if works:
            genre_id = author_meta.get('genre', 'treatises')
            if genre_id not in periods_data[period_id]:
                periods_data[period_id][genre_id] = []

            author_obj = {
                'id': author_meta.get('id'),
                'name': author_meta.get('name'),
                'abbreviation': author_meta.get('abbreviation'),
                'order': len(periods_data[period_id][genre_id]) + 1,
                'works': works
            }

            if author_meta.get('dates'):
                author_obj['dates'] = author_meta['dates']
            if author_meta.get('titles'):
                author_obj['titles'] = author_meta['titles']
            if author_meta.get('era'):
                author_obj['era'] = author_meta['era']

            periods_data[period_id][genre_id].append(author_obj)

    periods = []
    total_authors = 0
    total_works = 0
    total_sections = 0

    for period_id, genres_data in periods_data.items():
        period_meta = periods_meta.get(period_id, {'id': period_id, 'name': period_id.replace('-', ' ').title()})

        genres = []
        for genre_id, authors in genres_data.items():
            genre_meta = genres_meta.get(genre_id, {'id': genre_id, 'name': genre_id.replace('-', ' ').title()})

            total_authors += len(authors)

            for author in authors:
                total_works += len(author.get('works', []))
                for work in author.get('works', []):
                    total_sections += count_sections(work)

            genres.append({
                'id': genre_id,
                'name': genre_meta.get('name', genre_id),
                'description': genre_meta.get('description', ''),
                'order': genre_meta.get('order', 1),
                'authors': authors
            })

        genres.sort(key=lambda x: x.get('order', 999))

        periods.append({
            'id': period_id,
            'name': period_meta.get('name', period_id),
            'abbreviation': period_meta.get('abbreviation', ''),
            'timeRange': period_meta.get('timeRange', ''),
            'description': period_meta.get('description', ''),
            'order': period_meta.get('order', 1),
            'genres': genres
        })

    periods.sort(key=lambda x: x.get('order', 999))

    return {
        'metadata': {
            'title': 'Patrologia: The Church Fathers Bible',
            'version': '1.0.0',
            'generatedAt': datetime.utcnow().isoformat() + 'Z',
            'source': 'New Advent Church Fathers Collection',
            'license': 'Public Domain',
            'totalAuthors': total_authors,
            'totalWorks': total_works,
            'totalSections': total_sections
        },
        'periods': periods
    }


def main():
    print("=" * 60)
    print("PATROLOGIA: Church Fathers Bible Generator")
    print("=" * 60)
    print(f"\nStarted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    print("\n[1/4] Loading catalog...")
    catalog = load_catalog()
    print(f"  Found {len(catalog.get('authors', []))} authors in catalog")

    print("\n[2/4] Processing Church Fathers...")
    complete_structure = build_complete_structure(catalog)

    print("\n[3/4] Generating JSON output...")
    json_gen = JSONGenerator(str(OUTPUT_DIR / "json"))

    json_files = json_gen.generate(complete_structure, "monolithic")
    print(f"  Generated: {json_files[0]}")

    json_files_by_work = json_gen.generate(complete_structure, "by_work")
    print(f"  Generated {len(json_files_by_work)} work files")

    print("\n[4/4] Generating Markdown output...")
    md_gen = MarkdownGenerator(str(OUTPUT_DIR / "markdown"))
    md_files = md_gen.generate(complete_structure)
    print(f"  Generated {len(md_files)} markdown files")

    print("\n" + "=" * 60)
    print("GENERATION COMPLETE")
    print("=" * 60)
    print(f"\nStatistics:")
    print(f"  - Total Authors: {complete_structure['metadata']['totalAuthors']}")
    print(f"  - Total Works: {complete_structure['metadata']['totalWorks']}")
    print(f"  - Total Sections: {complete_structure['metadata']['totalSections']}")
    print(f"\nOutput locations:")
    print(f"  - JSON: {OUTPUT_DIR / 'json'}")
    print(f"  - Markdown: {OUTPUT_DIR / 'markdown'}")
    print(f"\nFinished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
