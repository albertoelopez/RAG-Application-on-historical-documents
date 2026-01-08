from typing import Dict, List, Optional, Any, Union
from datetime import datetime
import re


def normalize_reference_part(text: str) -> str:
    cleaned = re.sub(r'[^\w\s-]', '', text)
    cleaned = re.sub(r'\s+', '-', cleaned.strip())
    return cleaned.lower()


def build_reference(
    author_name: str,
    work_title: str,
    book_num: Optional[int] = None,
    chapter_num: Optional[int] = None,
    section_num: Optional[int] = None
) -> str:
    author_part = normalize_reference_part(author_name)
    work_part = normalize_reference_part(work_title)

    parts = [author_part, work_part]

    if book_num is not None:
        parts.append(str(book_num))
    if chapter_num is not None:
        parts.append(str(chapter_num))
    if section_num is not None:
        parts.append(str(section_num))

    return '.'.join(parts)


def create_section(
    number: int,
    text: str,
    reference: str,
    biblical_refs: Optional[List[Dict[str, str]]] = None,
    notes: Optional[str] = None
) -> Dict[str, Any]:
    section: Dict[str, Any] = {
        'number': number,
        'text': text,
        'reference': reference
    }

    if biblical_refs:
        section['biblicalReferences'] = biblical_refs

    if notes:
        section['notes'] = notes

    return section


def create_chapter(
    number: int,
    sections: List[Dict[str, Any]],
    title: Optional[str] = None
) -> Dict[str, Any]:
    chapter: Dict[str, Any] = {
        'number': number,
        'sections': sections
    }

    if title:
        chapter['title'] = title

    return chapter


def create_book(
    number: int,
    chapters: List[Dict[str, Any]],
    title: Optional[str] = None
) -> Dict[str, Any]:
    book: Dict[str, Any] = {
        'number': number,
        'chapters': chapters
    }

    if title:
        book['title'] = title

    return book


def transform_section_only_work(
    parsed_content: Dict[str, Any],
    author_meta: Dict[str, Any],
    work_meta: Dict[str, Any]
) -> Dict[str, Any]:
    sections = []
    author_name = author_meta['name']
    work_title = work_meta['title']

    for idx, section_data in enumerate(parsed_content.get('sections', []), start=1):
        reference = build_reference(author_name, work_title, section_num=idx)

        section = create_section(
            number=idx,
            text=section_data.get('text', ''),
            reference=reference,
            biblical_refs=section_data.get('biblicalReferences'),
            notes=section_data.get('notes')
        )
        sections.append(section)

    return {'sections': sections}


def transform_chapter_section_work(
    parsed_content: Dict[str, Any],
    author_meta: Dict[str, Any],
    work_meta: Dict[str, Any]
) -> Dict[str, Any]:
    chapters = []
    author_name = author_meta['name']
    work_title = work_meta['title']

    for chapter_data in parsed_content.get('chapters', []):
        chapter_num = chapter_data.get('number', len(chapters) + 1)
        sections = []

        for idx, section_data in enumerate(chapter_data.get('sections', []), start=1):
            reference = build_reference(
                author_name,
                work_title,
                chapter_num=chapter_num,
                section_num=idx
            )

            section = create_section(
                number=idx,
                text=section_data.get('text', ''),
                reference=reference,
                biblical_refs=section_data.get('biblicalReferences'),
                notes=section_data.get('notes')
            )
            sections.append(section)

        chapter = create_chapter(
            number=chapter_num,
            sections=sections,
            title=chapter_data.get('title')
        )
        chapters.append(chapter)

    return {'chapters': chapters}


def transform_book_chapter_section_work(
    parsed_content: Dict[str, Any],
    author_meta: Dict[str, Any],
    work_meta: Dict[str, Any]
) -> Dict[str, Any]:
    books = []
    author_name = author_meta['name']
    work_title = work_meta['title']

    for book_data in parsed_content.get('books', []):
        book_num = book_data.get('number', len(books) + 1)
        chapters = []

        for chapter_data in book_data.get('chapters', []):
            chapter_num = chapter_data.get('number', len(chapters) + 1)
            sections = []

            for idx, section_data in enumerate(chapter_data.get('sections', []), start=1):
                reference = build_reference(
                    author_name,
                    work_title,
                    book_num=book_num,
                    chapter_num=chapter_num,
                    section_num=idx
                )

                section = create_section(
                    number=idx,
                    text=section_data.get('text', ''),
                    reference=reference,
                    biblical_refs=section_data.get('biblicalReferences'),
                    notes=section_data.get('notes')
                )
                sections.append(section)

            chapter = create_chapter(
                number=chapter_num,
                sections=sections,
                title=chapter_data.get('title')
            )
            chapters.append(chapter)

        book = create_book(
            number=book_num,
            chapters=chapters,
            title=book_data.get('title')
        )
        books.append(book)

    return {'books': books}


def transform_letter_section_work(
    parsed_content: Dict[str, Any],
    author_meta: Dict[str, Any],
    work_meta: Dict[str, Any]
) -> Dict[str, Any]:
    chapters = []
    author_name = author_meta['name']
    work_title = work_meta['title']

    for letter_data in parsed_content.get('letters', []):
        letter_num = letter_data.get('number', len(chapters) + 1)
        sections = []

        for idx, section_data in enumerate(letter_data.get('sections', []), start=1):
            reference = build_reference(
                author_name,
                work_title,
                chapter_num=letter_num,
                section_num=idx
            )

            section = create_section(
                number=idx,
                text=section_data.get('text', ''),
                reference=reference,
                biblical_refs=section_data.get('biblicalReferences'),
                notes=section_data.get('notes')
            )
            sections.append(section)

        chapter = create_chapter(
            number=letter_num,
            sections=sections,
            title=letter_data.get('title', f'Letter {letter_num}')
        )
        chapters.append(chapter)

    return {'chapters': chapters}


def transform_work(
    parsed_content: Dict[str, Any],
    author_meta: Dict[str, Any],
    work_meta: Dict[str, Any]
) -> Dict[str, Any]:
    structure = work_meta.get('structure', 'section-only')

    work: Dict[str, Any] = {
        'id': work_meta.get('id', ''),
        'title': work_meta.get('title', ''),
        'order': work_meta.get('order', 1)
    }

    if 'abbreviation' in work_meta:
        work['abbreviation'] = work_meta['abbreviation']

    if 'alternativeTitles' in work_meta:
        work['alternativeTitles'] = work_meta['alternativeTitles']

    if 'originalLanguage' in work_meta:
        work['originalLanguage'] = work_meta['originalLanguage']

    if 'dateWritten' in work_meta:
        work['dateWritten'] = work_meta['dateWritten']

    if 'genre' in work_meta:
        work['genre'] = work_meta['genre']

    if 'audience' in work_meta:
        work['audience'] = work_meta['audience']

    if 'description' in work_meta:
        work['description'] = work_meta['description']

    if 'sourceReference' in work_meta:
        work['sourceReference'] = work_meta['sourceReference']

    if 'sourceFiles' in work_meta:
        work['sourceFiles'] = work_meta['sourceFiles']

    work['structure'] = structure

    if structure == 'book-chapter-section':
        content = transform_book_chapter_section_work(parsed_content, author_meta, work_meta)
        work['books'] = content.get('books', [])
    elif structure == 'chapter-section':
        content = transform_chapter_section_work(parsed_content, author_meta, work_meta)
        work['chapters'] = content.get('chapters', [])
    elif structure == 'letter-section':
        content = transform_letter_section_work(parsed_content, author_meta, work_meta)
        work['chapters'] = content.get('chapters', [])
    else:
        content = transform_section_only_work(parsed_content, author_meta, work_meta)
        work['sections'] = content.get('sections', [])

    return work


def create_author(
    author_meta: Dict[str, Any],
    works: List[Dict[str, Any]]
) -> Dict[str, Any]:
    author: Dict[str, Any] = {
        'id': author_meta.get('id', ''),
        'name': author_meta.get('name', ''),
        'order': author_meta.get('order', 1),
        'works': works
    }

    if 'abbreviation' in author_meta:
        author['abbreviation'] = author_meta['abbreviation']

    if 'alternativeNames' in author_meta:
        author['alternativeNames'] = author_meta['alternativeNames']

    if 'birthYear' in author_meta:
        author['birthYear'] = author_meta['birthYear']

    if 'deathYear' in author_meta:
        author['deathYear'] = author_meta['deathYear']

    if 'era' in author_meta:
        author['era'] = author_meta['era']

    if 'location' in author_meta:
        author['location'] = author_meta['location']

    if 'titles' in author_meta:
        author['titles'] = author_meta['titles']

    if 'biography' in author_meta:
        author['biography'] = author_meta['biography']

    return author


def create_genre(
    genre_meta: Dict[str, Any],
    authors: List[Dict[str, Any]]
) -> Dict[str, Any]:
    genre: Dict[str, Any] = {
        'id': genre_meta.get('id', ''),
        'name': genre_meta.get('name', ''),
        'order': genre_meta.get('order', 1),
        'authors': authors
    }

    if 'description' in genre_meta:
        genre['description'] = genre_meta['description']

    return genre


def create_period(
    period_meta: Dict[str, Any],
    genres: List[Dict[str, Any]]
) -> Dict[str, Any]:
    period: Dict[str, Any] = {
        'id': period_meta.get('id', ''),
        'name': period_meta.get('name', ''),
        'order': period_meta.get('order', 1),
        'genres': genres
    }

    if 'abbreviation' in period_meta:
        period['abbreviation'] = period_meta['abbreviation']

    if 'timeRange' in period_meta:
        period['timeRange'] = period_meta['timeRange']

    if 'description' in period_meta:
        period['description'] = period_meta['description']

    return period


def assemble_period(
    period_id: str,
    authors_with_works: List[tuple[Dict[str, Any], List[Dict[str, Any]]]],
    period_metadata: Dict[str, Any],
    genre_metadata: List[Dict[str, Any]]
) -> Dict[str, Any]:
    genres_map: Dict[str, List[Dict[str, Any]]] = {}

    for author_meta, works in authors_with_works:
        genre_id = author_meta.get('genre', 'treatises')

        author = create_author(author_meta, works)

        if genre_id not in genres_map:
            genres_map[genre_id] = []

        genres_map[genre_id].append(author)

    genres = []
    for genre_meta in genre_metadata:
        genre_id = genre_meta['id']
        if genre_id in genres_map:
            authors = sorted(genres_map[genre_id], key=lambda a: a.get('order', 999))
            genre = create_genre(genre_meta, authors)
            genres.append(genre)

    genres = sorted(genres, key=lambda g: g.get('order', 999))

    period = create_period(period_metadata, genres)

    return period


def create_metadata(
    total_authors: int,
    total_works: int,
    total_sections: int,
    version: str = '1.0.0'
) -> Dict[str, Any]:
    return {
        'title': 'Patrologia: The Church Fathers Bible',
        'version': version,
        'generatedAt': datetime.utcnow().isoformat() + 'Z',
        'source': 'New Advent Church Fathers Collection',
        'license': 'Public Domain',
        'totalAuthors': total_authors,
        'totalWorks': total_works,
        'totalSections': total_sections
    }


def assemble_complete_structure(
    periods: List[Dict[str, Any]],
    total_authors: int,
    total_works: int,
    total_sections: int,
    version: str = '1.0.0'
) -> Dict[str, Any]:
    return {
        'metadata': create_metadata(total_authors, total_works, total_sections, version),
        'periods': sorted(periods, key=lambda p: p.get('order', 999))
    }


def count_sections_in_work(work: Dict[str, Any]) -> int:
    count = 0

    if 'sections' in work:
        count += len(work['sections'])

    if 'chapters' in work:
        for chapter in work['chapters']:
            count += len(chapter.get('sections', []))

    if 'books' in work:
        for book in work['books']:
            for chapter in book.get('chapters', []):
                count += len(chapter.get('sections', []))

    return count


def validate_work_structure(work: Dict[str, Any]) -> bool:
    structure = work.get('structure', '')

    if structure == 'section-only':
        return 'sections' in work and len(work['sections']) > 0
    elif structure == 'chapter-section':
        return 'chapters' in work and len(work['chapters']) > 0
    elif structure == 'letter-section':
        return 'chapters' in work and len(work['chapters']) > 0
    elif structure == 'book-chapter-section':
        return 'books' in work and len(work['books']) > 0

    return False


def extract_biblical_references(text: str) -> List[Dict[str, str]]:
    references = []

    book_pattern = r'\b(Genesis|Exodus|Leviticus|Numbers|Deuteronomy|Joshua|Judges|Ruth|1\s*Samuel|2\s*Samuel|1\s*Kings|2\s*Kings|1\s*Chronicles|2\s*Chronicles|Ezra|Nehemiah|Esther|Job|Psalms?|Proverbs|Ecclesiastes|Song\s+of\s+Solomon|Isaiah|Jeremiah|Lamentations|Ezekiel|Daniel|Hosea|Joel|Amos|Obadiah|Jonah|Micah|Nahum|Habakkuk|Zephaniah|Haggai|Zechariah|Malachi|Matthew|Mark|Luke|John|Acts|Romans|1\s*Corinthians|2\s*Corinthians|Galatians|Ephesians|Philippians|Colossians|1\s*Thessalonians|2\s*Thessalonians|1\s*Timothy|2\s*Timothy|Titus|Philemon|Hebrews|James|1\s*Peter|2\s*Peter|1\s*John|2\s*John|3\s*John|Jude|Revelation)\s+(\d+)(?::(\d+))?(?:-(\d+))?'

    matches = re.finditer(book_pattern, text, re.IGNORECASE)

    for match in matches:
        book = match.group(1)
        chapter = match.group(2)
        verse_start = match.group(3)
        verse_end = match.group(4)

        ref_text = f"{book} {chapter}"
        if verse_start:
            ref_text += f":{verse_start}"
            if verse_end:
                ref_text += f"-{verse_end}"

        references.append({
            'reference': ref_text,
            'type': 'citation'
        })

    return references
