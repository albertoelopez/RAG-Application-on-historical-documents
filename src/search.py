#!/usr/bin/env python3

import json
import re
import sys
from pathlib import Path
from typing import List, Dict, Optional

BASE_DIR = Path(__file__).parent.parent
OUTPUT_DIR = BASE_DIR / "output"

def load_patrologia() -> Dict:
    json_path = OUTPUT_DIR / "json" / "patrologia_complete.json"
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def search_text(data: Dict, query: str, case_sensitive: bool = False, max_results: int = 50) -> List[Dict]:
    results = []

    if not case_sensitive:
        query = query.lower()

    for period in data.get('periods', []):
        period_name = period.get('name', '')

        for genre in period.get('genres', []):
            genre_name = genre.get('name', '')

            for author in genre.get('authors', []):
                author_name = author.get('name', '')

                for work in author.get('works', []):
                    work_title = work.get('title', '')

                    if 'books' in work:
                        for book in work['books']:
                            for chapter in book.get('chapters', []):
                                for section in chapter.get('sections', []):
                                    text = section.get('text', '')
                                    search_text = text if case_sensitive else text.lower()

                                    if query in search_text:
                                        results.append({
                                            'reference': section.get('reference', ''),
                                            'period': period_name,
                                            'author': author_name,
                                            'work': work_title,
                                            'book': book.get('number'),
                                            'chapter': chapter.get('number'),
                                            'section': section.get('number'),
                                            'text': text[:500] + '...' if len(text) > 500 else text,
                                            'match_context': get_match_context(text, query, case_sensitive)
                                        })

                                        if len(results) >= max_results:
                                            return results

                    elif 'chapters' in work:
                        for chapter in work['chapters']:
                            for section in chapter.get('sections', []):
                                text = section.get('text', '')
                                search_text = text if case_sensitive else text.lower()

                                if query in search_text:
                                    results.append({
                                        'reference': section.get('reference', ''),
                                        'period': period_name,
                                        'author': author_name,
                                        'work': work_title,
                                        'chapter': chapter.get('number'),
                                        'section': section.get('number'),
                                        'text': text[:500] + '...' if len(text) > 500 else text,
                                        'match_context': get_match_context(text, query, case_sensitive)
                                    })

                                    if len(results) >= max_results:
                                        return results

                    elif 'sections' in work:
                        for section in work['sections']:
                            text = section.get('text', '')
                            search_text = text if case_sensitive else text.lower()

                            if query in search_text:
                                results.append({
                                    'reference': section.get('reference', ''),
                                    'period': period_name,
                                    'author': author_name,
                                    'work': work_title,
                                    'section': section.get('number'),
                                    'text': text[:500] + '...' if len(text) > 500 else text,
                                    'match_context': get_match_context(text, query, case_sensitive)
                                })

                                if len(results) >= max_results:
                                    return results

    return results

def get_match_context(text: str, query: str, case_sensitive: bool = False, context_size: int = 100) -> str:
    search_text = text if case_sensitive else text.lower()
    search_query = query if case_sensitive else query.lower()

    pos = search_text.find(search_query)
    if pos == -1:
        return ""

    start = max(0, pos - context_size)
    end = min(len(text), pos + len(query) + context_size)

    context = text[start:end]

    if start > 0:
        context = "..." + context
    if end < len(text):
        context = context + "..."

    return context

def search_by_author(data: Dict, author_query: str) -> List[Dict]:
    results = []
    author_query_lower = author_query.lower()

    for period in data.get('periods', []):
        for genre in period.get('genres', []):
            for author in genre.get('authors', []):
                if author_query_lower in author.get('name', '').lower():
                    results.append({
                        'name': author.get('name'),
                        'period': period.get('name'),
                        'genre': genre.get('name'),
                        'dates': author.get('dates', ''),
                        'titles': author.get('titles', []),
                        'works': [w.get('title') for w in author.get('works', [])]
                    })

    return results

def search_by_work(data: Dict, work_query: str) -> List[Dict]:
    results = []
    work_query_lower = work_query.lower()

    for period in data.get('periods', []):
        for genre in period.get('genres', []):
            for author in genre.get('authors', []):
                for work in author.get('works', []):
                    if work_query_lower in work.get('title', '').lower():
                        section_count = count_sections(work)
                        results.append({
                            'title': work.get('title'),
                            'author': author.get('name'),
                            'period': period.get('name'),
                            'genre': genre.get('name'),
                            'structure': work.get('structure'),
                            'sections': section_count
                        })

    return results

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

def get_reference(data: Dict, reference: str) -> Optional[Dict]:
    parts = reference.split('.')

    if len(parts) < 3:
        return None

    author_query = parts[0].lower().replace('-', ' ')
    work_query = parts[1].lower().replace('-', ' ')

    for period in data.get('periods', []):
        for genre in period.get('genres', []):
            for author in genre.get('authors', []):
                if author_query in author.get('name', '').lower():
                    for work in author.get('works', []):
                        if work_query in work.get('title', '').lower():
                            if len(parts) == 3:
                                section_num = int(parts[2])
                                if 'sections' in work:
                                    for section in work['sections']:
                                        if section.get('number') == section_num:
                                            return section

                            elif len(parts) == 4:
                                chapter_num = int(parts[2])
                                section_num = int(parts[3])
                                if 'chapters' in work:
                                    for chapter in work['chapters']:
                                        if chapter.get('number') == chapter_num:
                                            for section in chapter.get('sections', []):
                                                if section.get('number') == section_num:
                                                    return section

                            elif len(parts) == 5:
                                book_num = int(parts[2])
                                chapter_num = int(parts[3])
                                section_num = int(parts[4])
                                if 'books' in work:
                                    for book in work['books']:
                                        if book.get('number') == book_num:
                                            for chapter in book.get('chapters', []):
                                                if chapter.get('number') == chapter_num:
                                                    for section in chapter.get('sections', []):
                                                        if section.get('number') == section_num:
                                                            return section

    return None

def get_statistics(data: Dict) -> Dict:
    stats = {
        'periods': {},
        'total_authors': 0,
        'total_works': 0,
        'total_sections': 0
    }

    for period in data.get('periods', []):
        period_name = period.get('name', '')
        period_stats = {
            'genres': {},
            'authors': 0,
            'works': 0,
            'sections': 0
        }

        for genre in period.get('genres', []):
            genre_name = genre.get('name', '')
            genre_stats = {
                'authors': len(genre.get('authors', [])),
                'works': 0,
                'sections': 0
            }

            for author in genre.get('authors', []):
                works = author.get('works', [])
                genre_stats['works'] += len(works)

                for work in works:
                    genre_stats['sections'] += count_sections(work)

            period_stats['genres'][genre_name] = genre_stats
            period_stats['authors'] += genre_stats['authors']
            period_stats['works'] += genre_stats['works']
            period_stats['sections'] += genre_stats['sections']

        stats['periods'][period_name] = period_stats
        stats['total_authors'] += period_stats['authors']
        stats['total_works'] += period_stats['works']
        stats['total_sections'] += period_stats['sections']

    return stats

def interactive_search():
    print("Loading Patrologia database...")
    data = load_patrologia()
    print("Database loaded successfully!")
    print()

    stats = get_statistics(data)
    print(f"Database Statistics:")
    print(f"  Total Authors: {stats['total_authors']}")
    print(f"  Total Works: {stats['total_works']}")
    print(f"  Total Sections: {stats['total_sections']}")
    print()

    while True:
        print("\n" + "=" * 60)
        print("PATROLOGIA SEARCH")
        print("=" * 60)
        print("Commands:")
        print("  text <query>      - Search for text in all works")
        print("  author <name>     - Find authors by name")
        print("  work <title>      - Find works by title")
        print("  ref <reference>   - Look up a specific reference")
        print("                     (e.g., Augustine.Confessions.1.1.1)")
        print("  stats             - Show database statistics")
        print("  quit              - Exit")
        print()

        try:
            cmd = input("Enter command: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not cmd:
            continue

        parts = cmd.split(maxsplit=1)
        command = parts[0].lower()
        query = parts[1] if len(parts) > 1 else ""

        if command == 'quit' or command == 'exit':
            print("Goodbye!")
            break

        elif command == 'text' and query:
            print(f"\nSearching for: {query}")
            results = search_text(data, query, max_results=20)
            print(f"Found {len(results)} results:")
            for i, r in enumerate(results, 1):
                print(f"\n{i}. {r['reference']}")
                print(f"   {r['author']} - {r['work']}")
                print(f"   Context: {r['match_context']}")

        elif command == 'author' and query:
            results = search_by_author(data, query)
            print(f"\nFound {len(results)} authors:")
            for r in results:
                print(f"\n- {r['name']}")
                print(f"  Period: {r['period']}")
                print(f"  Genre: {r['genre']}")
                if r['dates']:
                    print(f"  Dates: {r['dates']}")
                print(f"  Works: {len(r['works'])}")
                for w in r['works'][:5]:
                    print(f"    - {w}")
                if len(r['works']) > 5:
                    print(f"    ... and {len(r['works']) - 5} more")

        elif command == 'work' and query:
            results = search_by_work(data, query)
            print(f"\nFound {len(results)} works:")
            for r in results:
                print(f"\n- {r['title']}")
                print(f"  Author: {r['author']}")
                print(f"  Period: {r['period']}")
                print(f"  Sections: {r['sections']}")

        elif command == 'ref' and query:
            result = get_reference(data, query)
            if result:
                print(f"\nReference: {result.get('reference', query)}")
                print(f"\n{result.get('text', 'No text found')}")
            else:
                print(f"\nReference not found: {query}")
                print("Format: Author.Work.Book.Chapter.Section")
                print("Example: Augustine.Confessions.1.1.1")

        elif command == 'stats':
            stats = get_statistics(data)
            print(f"\n{'=' * 40}")
            print("DATABASE STATISTICS")
            print(f"{'=' * 40}")
            print(f"Total Authors: {stats['total_authors']}")
            print(f"Total Works: {stats['total_works']}")
            print(f"Total Sections: {stats['total_sections']}")

            for period_name, period_stats in stats['periods'].items():
                print(f"\n{period_name}:")
                print(f"  Authors: {period_stats['authors']}")
                print(f"  Works: {period_stats['works']}")
                print(f"  Sections: {period_stats['sections']}")

        else:
            print("Unknown command or missing query. Type 'help' for commands.")

def main():
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()

        if command == 'interactive':
            interactive_search()
        elif command == 'stats':
            data = load_patrologia()
            stats = get_statistics(data)
            print(json.dumps(stats, indent=2))
        elif command == 'text' and len(sys.argv) > 2:
            query = ' '.join(sys.argv[2:])
            data = load_patrologia()
            results = search_text(data, query)
            print(json.dumps(results, indent=2))
        elif command == 'author' and len(sys.argv) > 2:
            query = ' '.join(sys.argv[2:])
            data = load_patrologia()
            results = search_by_author(data, query)
            print(json.dumps(results, indent=2))
        elif command == 'work' and len(sys.argv) > 2:
            query = ' '.join(sys.argv[2:])
            data = load_patrologia()
            results = search_by_work(data, query)
            print(json.dumps(results, indent=2))
        elif command == 'ref' and len(sys.argv) > 2:
            reference = sys.argv[2]
            data = load_patrologia()
            result = get_reference(data, reference)
            if result:
                print(json.dumps(result, indent=2))
            else:
                print(f"Reference not found: {reference}")
        else:
            print("Usage: search.py [command] [query]")
            print("Commands: interactive, stats, text, author, work, ref")
    else:
        interactive_search()

if __name__ == "__main__":
    main()
