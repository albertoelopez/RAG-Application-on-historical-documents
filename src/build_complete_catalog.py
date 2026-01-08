#!/usr/bin/env python3

import json
import re
from bs4 import BeautifulSoup
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
FATHERS_DIR = BASE_DIR / "extracted" / "fathers"
CONFIG_DIR = BASE_DIR / "config"

def get_files_for_prefix(prefix):
    files = list(FATHERS_DIR.glob(f"{prefix}*.htm"))
    return sorted([f.name for f in files])

def determine_period(name, dates):
    ante_nicene_authors = [
        'Mathetes', 'Polycarp', 'Ignatius', 'Barnabas', 'Clement of Rome', 'Hermas', 'Papias',
        'Irenaeus', 'Justin', 'Tatian', 'Theophilus', 'Athenagoras',
        'Clement of Alexandria', 'Tertullian', 'Hippolytus', 'Origen',
        'Cyprian', 'Novatian', 'Gregory Thaumaturgus', 'Dionysius the Great',
        'Methodius', 'Arnobius', 'Lactantius', 'Julius Africanus',
        'Caius', 'Commodianus', 'Minucius', 'Peter of Alexandria',
        'Alexander of Alexandria', 'Alexander of Lycopolis', 'Archelaus',
        'Pamphilus', 'Victorinus', 'Malchion', 'Bardesanes', 'Theodotus',
        'Aristides'
    ]

    nicene_authors = [
        'Athanasius', 'Basil', 'Gregory Nazianzen', 'Gregory of Nyssa',
        'John Chrysostom', 'Augustine', 'Jerome', 'Ambrose', 'Cyril of Jerusalem',
        'Hilary', 'Eusebius', 'Ephraim', 'Aphrahat', 'Theodoret',
        'Socrates', 'Sozomen', 'Rufinus', 'Sulpitius', 'John Cassian',
        'Vincent', 'Gennadius', 'Dionysius of Rome'
    ]

    post_nicene_authors = [
        'Leo the Great', 'Gregory the Great', 'John of Damascus', 'Mar Jacob',
        'Moses of Chorene'
    ]

    name_lower = name.lower()

    for author in ante_nicene_authors:
        if author.lower() in name_lower:
            return 'ante-nicene'

    for author in nicene_authors:
        if author.lower() in name_lower:
            return 'nicene'

    for author in post_nicene_authors:
        if author.lower() in name_lower:
            return 'post-nicene'

    if dates:
        year_match = re.search(r'(\d{3,4})', dates)
        if year_match:
            year = int(year_match.group(1))
            if year < 325:
                return 'ante-nicene'
            elif year < 500:
                return 'nicene'
            else:
                return 'post-nicene'

    return 'ante-nicene'

def determine_genre(name, work_titles_str):
    work_titles = work_titles_str.lower()

    if 'homil' in work_titles or 'sermon' in work_titles or 'oration' in work_titles:
        return 'homilies'
    elif 'letter' in work_titles or 'epistle' in work_titles:
        return 'epistles'
    elif 'history' in work_titles or 'ecclesiastical history' in work_titles:
        return 'histories'
    elif 'apolog' in work_titles or 'against the heathen' in work_titles or 'plea' in work_titles:
        return 'apologetics'
    elif 'catechetical' in work_titles or 'catechism' in work_titles:
        return 'catechetical'
    else:
        return 'treatises'

def determine_structure(files):
    count = len(files)
    if count > 100:
        return 'letter-section'
    elif count > 20:
        return 'book-chapter-section'
    elif count > 5:
        return 'chapter-section'
    else:
        return 'chapter-section'

def normalize_id(text):
    text = text.lower()
    text = re.sub(r'[^\w\s-]', '', text)
    text = re.sub(r'\s+', '-', text)
    return text

def parse_index_html():
    index_path = FATHERS_DIR / "index.html"
    with open(index_path, 'r', encoding='utf-8') as f:
        html = f.read()

    author_pattern = re.compile(
        r'<strong>([^<]+)</strong>.*?(?:<font[^>]*>\[SAINT\]</font>)?.*?(?:<font[^>]*>\[DOCTOR\]</font>)?',
        re.DOTALL
    )

    work_pattern = re.compile(
        r'<a href="\.\./fathers/(\d+)\.htm">([^<]+)</a>(?:.*?\[SPURIOUS\])?(?:.*?\[DOCETIC\])?(?:.*?\[GNOSTIC\])?',
        re.DOTALL
    )

    authors = []

    sections = re.split(r'<p\s*(?:align="center")?>\s*<strong>', html)

    main_start = html.find('<div id="springfield2">')
    main_end = html.find('OTHER WORKS', main_start) if 'OTHER WORKS' in html else len(html)
    main_html = html[main_start:main_end]

    author_blocks = re.split(r'(?=<p>\s*<a[^>]*>\s*<strong>|<p>\s*<strong>)', main_html)

    for block in author_blocks:
        if not block.strip():
            continue

        strong_match = re.search(r'<strong>([^<]+)</strong>', block)
        if not strong_match:
            continue

        author_text = strong_match.group(1).strip()

        if author_text in ['OTHER WORKS', 'Liturgies', 'Councils', 'Apocrypha', 'Miscellaneous']:
            continue

        is_saint = '[SAINT]' in block
        is_doctor = '[DOCTOR]' in block

        dates_match = re.search(r'\(([^)]*\d{2,4}[^)]*)\)', author_text)
        dates = dates_match.group(1) if dates_match else ""
        clean_name = re.sub(r'\s*\([^)]*\d{2,4}[^)]*\)\s*', '', author_text).strip()

        if not clean_name:
            continue

        works = []
        work_matches = re.findall(r'<a href="\.\./fathers/(\d+)\.htm">([^<]+)</a>', block)

        for file_prefix, work_title in work_matches:
            work_title = work_title.strip()
            if work_title and work_title != clean_name:
                context = block[block.find(work_title):block.find(work_title)+200] if work_title in block else ""
                is_spurious = '[SPURIOUS]' in context
                is_docetic = '[DOCETIC]' in context
                is_gnostic = '[GNOSTIC]' in context

                works.append({
                    'title': work_title,
                    'file_prefix': file_prefix,
                    'is_spurious': is_spurious,
                    'is_docetic': is_docetic,
                    'is_gnostic': is_gnostic
                })

        if works:
            authors.append({
                'name': clean_name,
                'dates': dates,
                'is_saint': is_saint,
                'is_doctor': is_doctor,
                'works': works,
                'is_special': False
            })

    other_start = html.find('OTHER WORKS')
    if other_start > 0:
        other_html = html[other_start:]

        special_sections = [
            ('Liturgies', 'liturgical'),
            ('Councils', 'conciliar'),
            ('Apocrypha', 'apocryphal'),
            ('Miscellaneous', 'miscellaneous')
        ]

        for section_name, genre in special_sections:
            section_start = other_html.find(f'<strong>{section_name}</strong>')
            if section_start < 0:
                continue

            next_section = len(other_html)
            for other_name, _ in special_sections:
                if other_name == section_name:
                    continue
                pos = other_html.find(f'<strong>{other_name}</strong>', section_start + 1)
                if pos > 0 and pos < next_section:
                    next_section = pos

            section_html = other_html[section_start:next_section]

            works = []
            work_matches = re.findall(r'<a href="\.\./fathers/(\d+)\.htm">([^<]+)</a>', section_html)

            for file_prefix, work_title in work_matches:
                work_title = work_title.strip()
                if work_title:
                    works.append({
                        'title': work_title,
                        'file_prefix': file_prefix,
                        'is_spurious': False,
                        'is_docetic': False,
                        'is_gnostic': False
                    })

            if works:
                authors.append({
                    'name': section_name,
                    'dates': '',
                    'is_saint': False,
                    'is_doctor': False,
                    'works': works,
                    'is_special': True
                })

    return authors

def build_complete_catalog():
    authors_raw = parse_index_html()

    print(f"Parsed {len(authors_raw)} author entries from index.html")

    authors_catalog = []

    for author_data in authors_raw:
        name = author_data['name']
        is_special = author_data.get('is_special', False)

        works = []
        for work_data in author_data.get('works', []):
            prefix = work_data['file_prefix']
            files = get_files_for_prefix(prefix)

            if not files:
                files = [f"{prefix}.htm"]

            work = {
                'id': normalize_id(work_data['title']),
                'title': work_data['title'],
                'files': files,
                'structure': determine_structure(files),
                'is_spurious': work_data.get('is_spurious', False)
            }
            works.append(work)

        if not works:
            continue

        work_titles_str = ' '.join([w['title'] for w in works])
        period = determine_period(name, author_data.get('dates', ''))
        genre = determine_genre(name, work_titles_str)

        if is_special:
            if name == 'Liturgies':
                genre = 'liturgical'
            elif name == 'Councils':
                genre = 'conciliar'
                period = 'nicene'
            elif name == 'Apocrypha':
                genre = 'apocryphal'
            elif name == 'Miscellaneous':
                genre = 'miscellaneous'

        titles = []
        if author_data.get('is_saint'):
            titles.append('Saint')
        if author_data.get('is_doctor'):
            titles.append('Doctor of the Church')

        abbrev_words = [w for w in name.split()[:2] if w]
        abbreviation = ''.join([w[0] for w in abbrev_words]).upper()[:4] if abbrev_words else name[:4].upper()

        author = {
            'id': normalize_id(name),
            'name': name,
            'abbreviation': abbreviation,
            'period': period,
            'era': period.replace('-', ' ').title().replace('Ante ', 'Ante-').replace('Post ', 'Post-'),
            'dates': author_data.get('dates', ''),
            'titles': titles,
            'genre': genre,
            'works': works
        }

        authors_catalog.append(author)

    periods = [
        {
            'id': 'ante-nicene',
            'name': 'Ante-Nicene Fathers',
            'abbreviation': 'ANF',
            'timeRange': 'c. 50-325 AD',
            'description': 'Church Fathers before the Council of Nicaea',
            'order': 1
        },
        {
            'id': 'nicene',
            'name': 'Nicene Fathers',
            'abbreviation': 'NF',
            'timeRange': 'c. 325-451 AD',
            'description': 'Church Fathers from the Council of Nicaea to the Council of Chalcedon',
            'order': 2
        },
        {
            'id': 'post-nicene',
            'name': 'Post-Nicene Fathers',
            'abbreviation': 'PNF',
            'timeRange': 'c. 451-787 AD',
            'description': 'Church Fathers after the Council of Chalcedon',
            'order': 3
        }
    ]

    genres = [
        {'id': 'apologetics', 'name': 'Apologetics', 'description': 'Defenses of the Christian faith', 'order': 1},
        {'id': 'treatises', 'name': 'Treatises', 'description': 'Theological and doctrinal works', 'order': 2},
        {'id': 'homilies', 'name': 'Homilies', 'description': 'Sermons and biblical expositions', 'order': 3},
        {'id': 'epistles', 'name': 'Epistles', 'description': 'Letters and correspondence', 'order': 4},
        {'id': 'histories', 'name': 'Histories', 'description': 'Church histories and chronicles', 'order': 5},
        {'id': 'catechetical', 'name': 'Catechetical', 'description': 'Instructional works for new believers', 'order': 6},
        {'id': 'liturgical', 'name': 'Liturgical', 'description': 'Liturgies and worship texts', 'order': 7},
        {'id': 'conciliar', 'name': 'Conciliar', 'description': 'Council documents and canons', 'order': 8},
        {'id': 'apocryphal', 'name': 'Apocryphal', 'description': 'Apocryphal and pseudepigraphical texts', 'order': 9},
        {'id': 'miscellaneous', 'name': 'Miscellaneous', 'description': 'Other writings', 'order': 10}
    ]

    catalog = {
        'authors': authors_catalog,
        'periods': periods,
        'genres': genres
    }

    return catalog

def main():
    print("Building comprehensive Church Fathers catalog...")

    catalog = build_complete_catalog()

    output_path = CONFIG_DIR / "authors_catalog_complete.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(catalog, f, indent=2, ensure_ascii=False)

    print(f"\nCatalog saved to: {output_path}")
    print(f"Total authors: {len(catalog['authors'])}")

    total_works = sum(len(a['works']) for a in catalog['authors'])
    print(f"Total works: {total_works}")

    total_files = sum(len(w['files']) for a in catalog['authors'] for w in a['works'])
    print(f"Total files referenced: {total_files}")

    print("\nAuthors by period:")
    for period in ['ante-nicene', 'nicene', 'post-nicene']:
        count = len([a for a in catalog['authors'] if a['period'] == period])
        print(f"  {period}: {count}")

    print("\nSample authors:")
    for author in catalog['authors'][:20]:
        print(f"  - {author['name']}: {len(author['works'])} works ({author['period']})")

if __name__ == "__main__":
    main()
