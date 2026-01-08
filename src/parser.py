from bs4 import BeautifulSoup
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def parse_html_file(filepath: str) -> Dict:
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            html_content = f.read()
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {filepath}")
    except Exception as e:
        raise Exception(f"Error reading file {filepath}: {str(e)}")

    soup = BeautifulSoup(html_content, 'html.parser')

    title = ""
    title_tag = soup.find('title')
    if title_tag:
        title_text = title_tag.get_text()
        title = title_text.replace('CHURCH FATHERS:', '').strip()

    author = ""
    if title:
        parts = title.split('(')
        if len(parts) > 1:
            author = parts[-1].replace(')', '').strip()

    main_content = soup.find('div', id='springfield2')

    if not main_content:
        raise ValueError(f"Main content div#springfield2 not found in {filepath}")

    h1_tag = main_content.find('h1')
    if h1_tag:
        title = h1_tag.get_text().strip()

    sections = extract_sections(main_content)

    text_content = clean_text(str(main_content))

    biblical_refs = extract_biblical_refs(main_content)

    return {
        'title': title,
        'author': author,
        'sections': sections,
        'text_content': text_content,
        'biblical_references': biblical_refs,
        'filepath': filepath
    }


def extract_sections(content) -> List[Dict]:
    sections = []

    if isinstance(content, str):
        soup = BeautifulSoup(content, 'html.parser')
    else:
        soup = content

    current_section = None
    section_number = 0

    for element in soup.find_all(['h1', 'h2', 'h3', 'p']):
        if element.name in ['h1', 'h2', 'h3']:
            if current_section:
                sections.append(current_section)

            section_number += 1
            heading_text = element.get_text().strip()

            current_section = {
                'number': section_number,
                'heading': heading_text,
                'level': element.name,
                'paragraphs': []
            }

        elif element.name == 'p' and current_section:
            para_text = clean_text(str(element))
            if para_text.strip():
                current_section['paragraphs'].append(para_text.strip())

    if current_section:
        sections.append(current_section)

    return sections


def extract_biblical_refs(content) -> List[Dict]:
    biblical_refs = []

    if isinstance(content, str):
        soup = BeautifulSoup(content, 'html.parser')
    else:
        soup = content

    bible_links = soup.find_all('a', href=re.compile(r'\.\./bible/'))

    for link in bible_links:
        href = link.get('href', '')
        text = link.get_text().strip()

        book_chapter_match = re.search(r'bible/([^/]+)\.htm', href)
        book_chapter = book_chapter_match.group(1) if book_chapter_match else ''

        verse_match = re.search(r'#verse(\d+)', href)
        verse = verse_match.group(1) if verse_match else ''

        parent_text = ''
        parent = link.parent
        if parent:
            parent_text = clean_text(str(parent))

        biblical_refs.append({
            'reference': text,
            'href': href,
            'book_chapter': book_chapter,
            'verse': verse,
            'context': parent_text[:200] if parent_text else ''
        })

    return biblical_refs


def clean_text(html_content: str) -> str:
    soup = BeautifulSoup(html_content, 'html.parser')

    for script in soup(['script', 'style', 'meta', 'link']):
        script.decompose()

    text = soup.get_text()

    lines = []
    for line in text.split('\n'):
        line = line.strip()
        if line:
            lines.append(line)

    text = '\n'.join(lines)

    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\n\s*\n+', '\n\n', text)

    text = text.strip()

    return text


def get_paragraph_context(element, num_paragraphs: int = 1) -> str:
    paragraphs = []
    current = element

    for _ in range(num_paragraphs):
        if current:
            current = current.find_next('p')
            if current:
                paragraphs.append(clean_text(str(current)))

    return '\n'.join(paragraphs)


def extract_metadata(soup) -> Dict:
    metadata = {}

    meta_desc = soup.find('meta', {'name': 'description'})
    if meta_desc:
        metadata['description'] = meta_desc.get('content', '')

    breadcrumbs = soup.find('span', class_='breadcrumbs')
    if breadcrumbs:
        metadata['breadcrumbs'] = clean_text(str(breadcrumbs))

    pub_div = soup.find('div', class_='pub')
    if pub_div:
        metadata['publication_info'] = clean_text(str(pub_div))

    return metadata


def parse_multiple_files(directory: str, pattern: str = '*.htm') -> List[Dict]:
    results = []
    dir_path = Path(directory)

    if not dir_path.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    files = sorted(dir_path.glob(pattern))

    for filepath in files:
        try:
            result = parse_html_file(str(filepath))
            results.append(result)
        except Exception as e:
            print(f"Error parsing {filepath}: {str(e)}")
            continue

    return results


def extract_cross_references(content) -> List[Dict]:
    cross_refs = []

    if isinstance(content, str):
        soup = BeautifulSoup(content, 'html.parser')
    else:
        soup = content

    cathen_links = soup.find_all('a', href=re.compile(r'\.\./cathen/'))

    for link in cathen_links:
        href = link.get('href', '')
        text = link.get_text().strip()

        cross_refs.append({
            'text': text,
            'href': href,
            'type': 'encyclopedia'
        })

    return cross_refs


def split_into_paragraphs(text: str) -> List[str]:
    paragraphs = []

    for para in text.split('\n\n'):
        para = para.strip()
        if para:
            paragraphs.append(para)

    return paragraphs


def get_document_stats(parsed_doc: Dict) -> Dict:
    stats = {
        'title': parsed_doc.get('title', ''),
        'author': parsed_doc.get('author', ''),
        'num_sections': len(parsed_doc.get('sections', [])),
        'num_biblical_refs': len(parsed_doc.get('biblical_references', [])),
        'total_paragraphs': sum(len(s.get('paragraphs', [])) for s in parsed_doc.get('sections', [])),
        'word_count': len(parsed_doc.get('text_content', '').split())
    }

    return stats
