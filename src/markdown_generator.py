import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class MarkdownGenerator:
    def __init__(self, output_dir: str = "output/markdown"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.toc_entries = []

    def generate(self, data: Dict) -> List[str]:
        output_files = []
        self.toc_entries = []

        for period in data.get("periods", []):
            period_files = self._generate_period(period, data.get("metadata", {}))
            output_files.extend(period_files)

        master_toc = self._generate_master_toc(data)
        output_files.insert(0, master_toc)

        return output_files

    def _generate_period(self, period: Dict, metadata: Dict) -> List[str]:
        output_files = []

        period_dir = self.output_dir / self._sanitize_filename(period["id"])
        period_dir.mkdir(parents=True, exist_ok=True)

        period_readme = self._create_period_readme(period, period_dir)
        output_files.append(period_readme)

        for genre in period.get("genres", []):
            genre_files = self._generate_genre(period, genre, period_dir)
            output_files.extend(genre_files)

        return output_files

    def _generate_genre(self, period: Dict, genre: Dict, period_dir: Path) -> List[str]:
        output_files = []

        genre_dir = period_dir / self._sanitize_filename(genre["id"])
        genre_dir.mkdir(parents=True, exist_ok=True)

        genre_readme = self._create_genre_readme(period, genre, genre_dir)
        output_files.append(genre_readme)

        for author in genre.get("authors", []):
            author_files = self._generate_author(period, genre, author, genre_dir)
            output_files.extend(author_files)

        return output_files

    def _generate_author(self, period: Dict, genre: Dict, author: Dict, genre_dir: Path) -> List[str]:
        output_files = []

        author_dir = genre_dir / self._sanitize_filename(author["id"])
        author_dir.mkdir(parents=True, exist_ok=True)

        author_readme = self._create_author_readme(period, genre, author, author_dir)
        output_files.append(author_readme)

        for work in author.get("works", []):
            work_file = self._generate_work(period, genre, author, work, author_dir)
            output_files.append(work_file)

        return output_files

    def generate_single_work(self, period: Dict, genre: Dict, author: Dict, work: Dict) -> str:
        work_dir = self.output_dir / "single_works"
        work_dir.mkdir(parents=True, exist_ok=True)

        return self._generate_work(period, genre, author, work, work_dir)

    def _generate_work(self, period: Dict, genre: Dict, author: Dict, work: Dict, work_dir: Path) -> str:
        work_file = work_dir / f"{self._sanitize_filename(work['id'])}.md"

        with open(work_file, 'w', encoding='utf-8') as f:
            f.write(self._create_work_header(period, genre, author, work))
            f.write("\n\n")

            if work.get("description"):
                f.write(f"_{work['description']}_\n\n")

            f.write("---\n\n")

            if "books" in work and work["books"]:
                self._write_books(f, work["books"], author, work)
            elif "chapters" in work and work["chapters"]:
                self._write_chapters(f, work["chapters"], author, work, None)
            elif "sections" in work and work["sections"]:
                self._write_sections(f, work["sections"], author, work, None, None)

            f.write("\n---\n\n")
            f.write(self._create_work_footer(period, genre, author, work))

        self.toc_entries.append({
            "period": period["name"],
            "genre": genre["name"],
            "author": author["name"],
            "work": work["title"],
            "file": str(work_file.relative_to(self.output_dir))
        })

        return str(work_file)

    def _write_books(self, f, books: List[Dict], author: Dict, work: Dict):
        for book in books:
            f.write(f"## Book {book['number']}")
            if book.get("title"):
                f.write(f": {book['title']}")
            f.write("\n\n")

            self._write_chapters(f, book.get("chapters", []), author, work, book["number"])

    def _write_chapters(self, f, chapters: List[Dict], author: Dict, work: Dict, book_num: Optional[int]):
        for chapter in chapters:
            if book_num:
                f.write(f"### Chapter {chapter['number']}")
            else:
                f.write(f"## Chapter {chapter['number']}")

            if chapter.get("title"):
                f.write(f": {chapter['title']}")
            f.write("\n\n")

            self._write_sections(f, chapter.get("sections", []), author, work, book_num, chapter["number"])

    def _write_sections(self, f, sections: List[Dict], author: Dict, work: Dict, book_num: Optional[int], chapter_num: Optional[int]):
        for section in sections:
            f.write(f"**{section['number']}.** {section['text']}")

            if section.get("biblicalReferences"):
                refs = ", ".join([ref["reference"] for ref in section["biblicalReferences"]])
                f.write(f" _[{refs}]_")

            if section.get("notes"):
                f.write(f"\n\n> {section['notes']}")

            f.write("\n\n")

    def _create_work_header(self, period: Dict, genre: Dict, author: Dict, work: Dict) -> str:
        header = f"# {author['name']} - {work['title']}\n\n"

        header += f"**Period:** {period['name']}\n\n"
        header += f"**Genre:** {genre['name']}\n\n"

        if author.get("birthYear") or author.get("deathYear"):
            birth = author.get("birthYear", "?")
            death = author.get("deathYear", "?")
            header += f"**Author Dates:** {birth} - {death}\n\n"

        if work.get("dateWritten"):
            header += f"**Date Written:** {work['dateWritten']}\n\n"

        if work.get("originalLanguage"):
            header += f"**Original Language:** {work['originalLanguage']}\n\n"

        if work.get("audience"):
            header += f"**Audience:** {work['audience']}\n\n"

        if work.get("sourceReference"):
            header += f"**Source:** {work['sourceReference']}\n\n"

        return header

    def _create_work_footer(self, period: Dict, genre: Dict, author: Dict, work: Dict) -> str:
        footer = f"**Reference Format:** `{author.get('abbreviation', author['id'])}.{work.get('abbreviation', work['id'])}`\n\n"

        period_readme = f"../{self._sanitize_filename(period['id'])}/README.md"
        genre_readme = f"../{self._sanitize_filename(period['id'])}/{self._sanitize_filename(genre['id'])}/README.md"
        author_readme = f"README.md"

        footer += "**Navigation:**\n\n"
        footer += f"- [Back to {period['name']}]({period_readme})\n"
        footer += f"- [Back to {genre['name']}]({genre_readme})\n"
        footer += f"- [Back to {author['name']}'s Works]({author_readme})\n"
        footer += f"- [Master Table of Contents](../../README.md)\n"

        return footer

    def _create_period_readme(self, period: Dict, period_dir: Path) -> str:
        readme_file = period_dir / "README.md"

        with open(readme_file, 'w', encoding='utf-8') as f:
            f.write(f"# {period['name']}")
            if period.get("abbreviation"):
                f.write(f" ({period['abbreviation']})")
            f.write("\n\n")

            if period.get("timeRange"):
                f.write(f"**Time Period:** {period['timeRange']}\n\n")

            if period.get("description"):
                f.write(f"{period['description']}\n\n")

            f.write("## Genres\n\n")

            for genre in period.get("genres", []):
                genre_link = f"{self._sanitize_filename(genre['id'])}/README.md"
                f.write(f"- [{genre['name']}]({genre_link})")
                if genre.get("description"):
                    f.write(f": {genre['description']}")
                f.write("\n")

            f.write("\n---\n\n")
            f.write("[Back to Master Table of Contents](../README.md)\n")

        return str(readme_file)

    def _create_genre_readme(self, period: Dict, genre: Dict, genre_dir: Path) -> str:
        readme_file = genre_dir / "README.md"

        with open(readme_file, 'w', encoding='utf-8') as f:
            f.write(f"# {genre['name']}\n\n")

            f.write(f"**Period:** {period['name']}\n\n")

            if genre.get("description"):
                f.write(f"{genre['description']}\n\n")

            f.write("## Authors\n\n")

            for author in genre.get("authors", []):
                author_link = f"{self._sanitize_filename(author['id'])}/README.md"
                f.write(f"- [{author['name']}]({author_link})")

                if author.get("birthYear") or author.get("deathYear"):
                    birth = author.get("birthYear", "?")
                    death = author.get("deathYear", "?")
                    f.write(f" ({birth}-{death})")

                if author.get("titles"):
                    f.write(f" - {', '.join(author['titles'])}")

                f.write("\n")

            f.write("\n---\n\n")
            f.write(f"[Back to {period['name']}](../README.md) | [Master Table of Contents](../../README.md)\n")

        return str(readme_file)

    def _create_author_readme(self, period: Dict, genre: Dict, author: Dict, author_dir: Path) -> str:
        readme_file = author_dir / "README.md"

        with open(readme_file, 'w', encoding='utf-8') as f:
            f.write(f"# {author['name']}\n\n")

            if author.get("alternativeNames"):
                f.write(f"**Also Known As:** {', '.join(author['alternativeNames'])}\n\n")

            if author.get("birthYear") or author.get("deathYear"):
                birth = author.get("birthYear", "?")
                death = author.get("deathYear", "?")
                f.write(f"**Life:** {birth} - {death}\n\n")

            if author.get("era"):
                f.write(f"**Era:** {author['era']}\n\n")

            if author.get("location"):
                f.write(f"**Location:** {author['location']}\n\n")

            if author.get("titles"):
                f.write(f"**Titles:** {', '.join(author['titles'])}\n\n")

            if author.get("biography"):
                f.write(f"## Biography\n\n{author['biography']}\n\n")

            f.write("## Works\n\n")

            for work in author.get("works", []):
                work_link = f"{self._sanitize_filename(work['id'])}.md"
                f.write(f"- [{work['title']}]({work_link})")

                if work.get("dateWritten"):
                    f.write(f" ({work['dateWritten']})")

                if work.get("description"):
                    f.write(f"\n  - _{work['description']}_")

                f.write("\n")

            f.write("\n---\n\n")
            f.write(f"[Back to {genre['name']}](../README.md) | [Back to {period['name']}](../../README.md) | [Master Table of Contents](../../../README.md)\n")

        return str(readme_file)

    def _generate_master_toc(self, data: Dict) -> str:
        toc_file = self.output_dir / "README.md"

        with open(toc_file, 'w', encoding='utf-8') as f:
            metadata = data.get("metadata", {})

            f.write(f"# {metadata.get('title', 'Patrologia: The Church Fathers Bible')}\n\n")

            if metadata.get("version"):
                f.write(f"**Version:** {metadata['version']}\n\n")

            if metadata.get("generatedAt"):
                f.write(f"**Generated:** {metadata['generatedAt']}\n\n")

            if metadata.get("source"):
                f.write(f"**Source:** {metadata['source']}\n\n")

            if metadata.get("license"):
                f.write(f"**License:** {metadata['license']}\n\n")

            f.write("## Statistics\n\n")
            if metadata.get("totalAuthors"):
                f.write(f"- **Total Authors:** {metadata['totalAuthors']}\n")
            if metadata.get("totalWorks"):
                f.write(f"- **Total Works:** {metadata['totalWorks']}\n")
            if metadata.get("totalSections"):
                f.write(f"- **Total Sections:** {metadata['totalSections']}\n")

            f.write("\n## Periods\n\n")

            for period in data.get("periods", []):
                period_link = f"{self._sanitize_filename(period['id'])}/README.md"
                f.write(f"### {period['order']}. [{period['name']}]({period_link})")
                if period.get("abbreviation"):
                    f.write(f" ({period['abbreviation']})")
                f.write("\n\n")

                if period.get("timeRange"):
                    f.write(f"**Time Period:** {period['timeRange']}\n\n")

                for genre in period.get("genres", []):
                    genre_link = f"{self._sanitize_filename(period['id'])}/{self._sanitize_filename(genre['id'])}/README.md"
                    f.write(f"#### {genre['name']}\n\n")

                    for author in genre.get("authors", []):
                        author_link = f"{self._sanitize_filename(period['id'])}/{self._sanitize_filename(genre['id'])}/{self._sanitize_filename(author['id'])}/README.md"
                        f.write(f"- **[{author['name']}]({author_link})**")

                        if author.get("birthYear") or author.get("deathYear"):
                            birth = author.get("birthYear", "?")
                            death = author.get("deathYear", "?")
                            f.write(f" ({birth}-{death})")

                        f.write("\n")

                        for work in author.get("works", []):
                            work_link = f"{self._sanitize_filename(period['id'])}/{self._sanitize_filename(genre['id'])}/{self._sanitize_filename(author['id'])}/{self._sanitize_filename(work['id'])}.md"
                            f.write(f"  - [{work['title']}]({work_link})")
                            if work.get("dateWritten"):
                                f.write(f" ({work['dateWritten']})")
                            f.write("\n")

                    f.write("\n")

            f.write("\n## About This Collection\n\n")
            f.write("This collection presents the writings of the Church Fathers in a Bible-like format, ")
            f.write("organized by historical periods (like Testaments), genres (like biblical categories), ")
            f.write("authors (like biblical books), and individual works.\n\n")

            f.write("Each work is structured with numbered sections (similar to verses) for easy reference ")
            f.write("and cross-referencing. Biblical references are noted where applicable.\n\n")

            f.write("## Navigation\n\n")
            f.write("- Browse by period to explore writings chronologically\n")
            f.write("- Browse by genre to find similar types of writings\n")
            f.write("- Browse by author to read a Father's complete works\n")
            f.write("- Each work includes navigation links to related content\n\n")

            f.write("## Reference Format\n\n")
            f.write("References follow the pattern: `Author.Work.Book.Chapter.Section`\n\n")
            f.write("Examples:\n")
            f.write("- `Augustine.Confessions.1.1.1` - Augustine's Confessions, Book 1, Chapter 1, Section 1\n")
            f.write("- `Chrysostom.Homilies_Matthew.5.2` - Chrysostom's Homilies on Matthew, Homily 5, Section 2\n")

        return str(toc_file)

    def _sanitize_filename(self, name: str) -> str:
        sanitized = name.replace(" ", "_").replace("/", "_").replace("\\", "_")
        sanitized = "".join(c for c in sanitized if c.isalnum() or c in ("_", "-", "."))
        return sanitized.lower()


def main():
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage: python markdown_generator.py <input_json>")
        sys.exit(1)

    input_file = sys.argv[1]

    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    generator = MarkdownGenerator()
    output_files = generator.generate(data)

    print(f"Generated {len(output_files)} file(s):")
    for file in output_files[:10]:
        print(f"  - {file}")

    if len(output_files) > 10:
        print(f"  ... and {len(output_files) - 10} more files")


if __name__ == "__main__":
    main()
