#!/usr/bin/env python3
import sys
sys.path.insert(0, 'src')

import pytest
from pathlib import Path
from chapter_extractor import (
    ChapterExtractor, ChapterInfo, ExtractedDocument,
    extract_chapters, extract_chapters_from_file, create_chunks_with_chapters
)


SAMPLE_HTML_WITH_CHAPTERS = """
<!DOCTYPE html>
<html>
<head>
    <title>CHURCH FATHERS: Confessions (Augustine)</title>
</head>
<body>
<h1>The Confessions of St. Augustine</h1>

<h2>Book I</h2>
<p>Great art Thou, O Lord, and greatly to be praised.</p>
<p>Thou hast made us for Thyself, and our hearts are restless until they rest in Thee.</p>

<h2>Book II</h2>
<p>I will now call to mind my past foulness, and the carnal corruptions of my soul.</p>

<h2>Chapter 1. He proclaims the greatness of God</h2>
<p>I confess to Thy glory, O my God, the story of my past life.</p>
</body>
</html>
"""

SAMPLE_HTML_HOMILIES = """
<!DOCTYPE html>
<html>
<head>
    <title>CHURCH FATHERS: Homilies on Matthew (Chrysostom)</title>
</head>
<body>
<h1>Homilies on the Gospel of Matthew</h1>

<h2>Homily 1</h2>
<p>The Master will be gentle with us if we are attentive.</p>

<h2>Homily II. On the same subject</h2>
<p>Let us hear what Matthew teaches us concerning these things.</p>

<h2>Homily 3. The Genealogy</h2>
<p>Why then doth he begin with Abraham?</p>
</body>
</html>
"""

SAMPLE_HTML_NO_CHAPTERS = """
<!DOCTYPE html>
<html>
<head>
    <title>CHURCH FATHERS: Epistle to Diognetus (Mathetes)</title>
</head>
<body>
<h1>The Epistle of Mathetes to Diognetus</h1>
<p>Since I see that you are exceedingly eager to learn the religion of the Christians.</p>
<p>For Christians are not distinguished from the rest of mankind.</p>
</body>
</html>
"""


class TestChapterExtractor:
    def test_extractor_creation(self):
        extractor = ChapterExtractor()
        assert extractor is not None
        assert extractor.stats['files_processed'] == 0

    def test_extract_with_book_chapters(self):
        doc = extract_chapters(SAMPLE_HTML_WITH_CHAPTERS, "test.htm")
        assert doc.author == "Augustine"
        assert "Confessions" in doc.work_title
        assert len(doc.chapters) >= 2

    def test_extract_author_from_parentheses(self):
        doc = extract_chapters(SAMPLE_HTML_WITH_CHAPTERS, "test.htm")
        assert doc.author == "Augustine"

    def test_extract_work_title(self):
        doc = extract_chapters(SAMPLE_HTML_WITH_CHAPTERS, "test.htm")
        assert "Confessions" in doc.work_title

    def test_chapter_detection_books(self):
        doc = extract_chapters(SAMPLE_HTML_WITH_CHAPTERS, "test.htm")
        chapter_types = [ch['chapter_info'].chapter_type for ch in doc.chapters]
        assert 'book' in chapter_types or 'chapter' in chapter_types

    def test_homily_extraction(self):
        doc = extract_chapters(SAMPLE_HTML_HOMILIES, "test.htm")
        assert doc.author == "Chrysostom"
        assert len(doc.chapters) == 3
        chapter_types = [ch['chapter_info'].chapter_type for ch in doc.chapters]
        assert 'homily' in chapter_types

    def test_roman_numeral_parsing(self):
        extractor = ChapterExtractor()
        assert extractor._roman_to_int('I') == 1
        assert extractor._roman_to_int('V') == 5
        assert extractor._roman_to_int('X') == 10
        assert extractor._roman_to_int('IV') == 4
        assert extractor._roman_to_int('IX') == 9
        assert extractor._roman_to_int('XIV') == 14
        assert extractor._roman_to_int('XXIII') == 23

    def test_chapter_number_extraction(self):
        doc = extract_chapters(SAMPLE_HTML_HOMILIES, "test.htm")
        numbers = [ch['chapter_info'].chapter_number for ch in doc.chapters if ch['chapter_info'].chapter_number]
        assert 1 in numbers or 2 in numbers or 3 in numbers

    def test_fallback_for_no_chapters(self):
        doc = extract_chapters(SAMPLE_HTML_NO_CHAPTERS, "test.htm")
        assert len(doc.chapters) >= 1
        assert doc.full_text != ""

    def test_word_count_metadata(self):
        doc = extract_chapters(SAMPLE_HTML_WITH_CHAPTERS, "test.htm")
        for chapter in doc.chapters:
            assert 'word_count' in chapter
            assert chapter['word_count'] >= 0

    def test_metadata_has_structure_flag(self):
        doc = extract_chapters(SAMPLE_HTML_WITH_CHAPTERS, "test.htm")
        assert doc.metadata['has_structure'] == True

        doc_simple = extract_chapters(SAMPLE_HTML_NO_CHAPTERS, "test.htm")
        assert doc_simple.metadata['total_chapters'] >= 1


class TestChapterPatterns:
    def test_chapter_pattern(self):
        extractor = ChapterExtractor()
        result = extractor._parse_chapter_marker("Chapter 1. The Beginning")
        assert result is not None
        assert result.chapter_number == 1
        assert result.chapter_type == 'chapter'

    def test_book_pattern(self):
        extractor = ChapterExtractor()
        result = extractor._parse_chapter_marker("Book IV")
        assert result is not None
        assert result.chapter_number == 4
        assert result.chapter_type == 'book'

    def test_homily_pattern(self):
        extractor = ChapterExtractor()
        result = extractor._parse_chapter_marker("Homily 12. On Prayer")
        assert result is not None
        assert result.chapter_number == 12
        assert result.chapter_type == 'homily'

    def test_sermon_pattern(self):
        extractor = ChapterExtractor()
        result = extractor._parse_chapter_marker("Sermon 50")
        assert result is not None
        assert result.chapter_number == 50
        assert result.chapter_type == 'sermon'

    def test_letter_pattern(self):
        extractor = ChapterExtractor()
        result = extractor._parse_chapter_marker("Letter XXII")
        assert result is not None
        assert result.chapter_number == 22
        assert result.chapter_type == 'letter'


class TestChunkCreation:
    def test_chunks_have_chapter_metadata(self):
        doc = extract_chapters(SAMPLE_HTML_WITH_CHAPTERS, "test.htm")
        chunks = create_chunks_with_chapters(doc)
        assert len(chunks) >= 1
        for chunk in chunks:
            assert 'chapter_number' in chunk['metadata'] or 'chapter_type' in chunk['metadata']
            assert chunk['metadata'].get('chapter_type') != 'Unknown' or 'chapter_number' in chunk['metadata']

    def test_chunks_preserve_author(self):
        doc = extract_chapters(SAMPLE_HTML_WITH_CHAPTERS, "test.htm")
        chunks = create_chunks_with_chapters(doc)
        for chunk in chunks:
            assert chunk['metadata']['author'] == "Augustine"

    def test_chunks_have_text_for_embedding(self):
        doc = extract_chapters(SAMPLE_HTML_WITH_CHAPTERS, "test.htm")
        chunks = create_chunks_with_chapters(doc)
        for chunk in chunks:
            assert 'text_for_embedding' in chunk
            assert len(chunk['text_for_embedding']) > 0


class TestRealFileExtraction:
    @pytest.fixture
    def fathers_dir(self):
        path = Path("/home/darthvader/Documents/Church Fathers Collection/extracted/fathers")
        if not path.exists():
            pytest.skip("Fathers directory not found")
        return path

    def test_extract_sample_file(self, fathers_dir):
        sample_file = fathers_dir / "0101.htm"
        if not sample_file.exists():
            pytest.skip("Sample file not found")

        doc = extract_chapters_from_file(str(sample_file))
        assert doc.author != "Unknown" or doc.work_title != "Unknown"
        assert len(doc.chapters) >= 1

    def test_augustine_confessions_structure(self, fathers_dir):
        for filepath in fathers_dir.glob("*.htm"):
            doc = extract_chapters_from_file(str(filepath))
            if "Confessions" in doc.work_title and "Augustine" in doc.author:
                assert len(doc.chapters) > 1, "Confessions should have multiple chapters"
                return
        pytest.skip("Augustine's Confessions not found in directory")

    def test_major_works_have_chapters(self, fathers_dir):
        works_with_chapters = 0
        works_without_chapters = 0
        major_works_checked = []

        for filepath in list(fathers_dir.glob("*.htm"))[:100]:
            doc = extract_chapters_from_file(str(filepath))
            if doc.metadata.get('has_structure', False):
                works_with_chapters += 1
            else:
                works_without_chapters += 1

            if any(term in doc.work_title.lower() for term in ['confessions', 'city of god', 'homil', 'letter']):
                major_works_checked.append({
                    'title': doc.work_title,
                    'chapters': len(doc.chapters),
                    'has_structure': doc.metadata.get('has_structure', False)
                })

        total = works_with_chapters + works_without_chapters
        if total > 0:
            chapter_rate = works_with_chapters / total
            assert chapter_rate >= 0.25, f"Expected at least 25% of works to have multi-chapter structure, got {chapter_rate:.1%}"


class TestCoverageMetrics:
    def test_extraction_stats(self):
        extractor = ChapterExtractor()
        extractor.extract_from_html(SAMPLE_HTML_WITH_CHAPTERS, "test1.htm")
        extractor.extract_from_html(SAMPLE_HTML_HOMILIES, "test2.htm")

        stats = extractor.get_stats()
        assert stats['files_processed'] == 2
        assert stats['chapters_found'] >= 4
        assert stats['authors_identified'] >= 1


class TestChapterMetadataCoverage:
    @pytest.fixture
    def fathers_dir(self):
        path = Path("/home/darthvader/Documents/Church Fathers Collection/extracted/fathers")
        if not path.exists():
            pytest.skip("Fathers directory not found")
        return path

    def test_eighty_percent_chapter_coverage(self, fathers_dir):
        extractor = ChapterExtractor()
        files = list(fathers_dir.glob("*.htm"))

        if len(files) < 10:
            pytest.skip("Not enough files to test coverage")

        works_with_valid_chapters = 0
        total_works = 0

        for filepath in files[:500]:
            doc = extractor.extract_from_file(str(filepath))
            if not doc.full_text:
                continue

            total_works += 1

            has_valid_chapter = any(
                ch['chapter_info'].chapter_number is not None or
                ch['chapter_info'].chapter_title not in ['Full Text', 'Unknown', '']
                for ch in doc.chapters
            )

            if has_valid_chapter or len(doc.chapters) > 1:
                works_with_valid_chapters += 1

        if total_works == 0:
            pytest.skip("No valid works found")

        coverage = works_with_valid_chapters / total_works
        assert coverage >= 0.80, f"Chapter metadata coverage is {coverage:.1%}, need at least 80%"
