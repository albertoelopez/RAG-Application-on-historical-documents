import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union


class JSONGenerator:
    def __init__(self, output_dir: str = "output/json"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(self, data: Dict, output_mode: str = "monolithic") -> List[str]:
        if output_mode == "monolithic":
            return [self._generate_monolithic(data)]
        elif output_mode == "by_period":
            return self._generate_by_period(data)
        elif output_mode == "by_author":
            return self._generate_by_author(data)
        elif output_mode == "by_work":
            return self._generate_by_work(data)
        else:
            raise ValueError(f"Unknown output mode: {output_mode}")

    def _generate_monolithic(self, data: Dict) -> str:
        output_file = self.output_dir / "patrologia_complete.json"

        enhanced_data = self._add_statistics(data)

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(enhanced_data, f, indent=2, ensure_ascii=False)

        return str(output_file)

    def _generate_by_period(self, data: Dict) -> List[str]:
        output_files = []

        index_data = {
            "metadata": data.get("metadata", {}),
            "periods": []
        }

        for period in data.get("periods", []):
            period_dir = self.output_dir / self._sanitize_filename(period["id"])
            period_dir.mkdir(parents=True, exist_ok=True)

            period_file = period_dir / f"{self._sanitize_filename(period['id'])}.json"

            period_stats = self._calculate_period_statistics(period)
            period_with_stats = {**period, "statistics": period_stats}

            with open(period_file, 'w', encoding='utf-8') as f:
                json.dump(period_with_stats, f, indent=2, ensure_ascii=False)

            output_files.append(str(period_file))

            index_data["periods"].append({
                "id": period["id"],
                "name": period["name"],
                "abbreviation": period.get("abbreviation"),
                "order": period["order"],
                "file": f"{self._sanitize_filename(period['id'])}/{self._sanitize_filename(period['id'])}.json",
                "statistics": period_stats
            })

        index_file = self.output_dir / "index.json"
        with open(index_file, 'w', encoding='utf-8') as f:
            json.dump(index_data, f, indent=2, ensure_ascii=False)

        output_files.insert(0, str(index_file))
        return output_files

    def _generate_by_author(self, data: Dict) -> List[str]:
        output_files = []

        index_data = {
            "metadata": data.get("metadata", {}),
            "authors": []
        }

        for period in data.get("periods", []):
            for genre in period.get("genres", []):
                for author in genre.get("authors", []):
                    author_dir = self.output_dir / self._sanitize_filename(period["id"]) / self._sanitize_filename(author["id"])
                    author_dir.mkdir(parents=True, exist_ok=True)

                    author_file = author_dir / f"{self._sanitize_filename(author['id'])}.json"

                    author_stats = self._calculate_author_statistics(author)
                    author_with_context = {
                        "period": {
                            "id": period["id"],
                            "name": period["name"]
                        },
                        "genre": {
                            "id": genre["id"],
                            "name": genre["name"]
                        },
                        "author": {**author, "statistics": author_stats}
                    }

                    with open(author_file, 'w', encoding='utf-8') as f:
                        json.dump(author_with_context, f, indent=2, ensure_ascii=False)

                    output_files.append(str(author_file))

                    index_data["authors"].append({
                        "id": author["id"],
                        "name": author["name"],
                        "abbreviation": author.get("abbreviation"),
                        "period": period["name"],
                        "genre": genre["name"],
                        "file": f"{self._sanitize_filename(period['id'])}/{self._sanitize_filename(author['id'])}/{self._sanitize_filename(author['id'])}.json",
                        "statistics": author_stats
                    })

        index_file = self.output_dir / "authors_index.json"
        with open(index_file, 'w', encoding='utf-8') as f:
            json.dump(index_data, f, indent=2, ensure_ascii=False)

        output_files.insert(0, str(index_file))
        return output_files

    def _generate_by_work(self, data: Dict) -> List[str]:
        output_files = []

        index_data = {
            "metadata": data.get("metadata", {}),
            "works": []
        }

        for period in data.get("periods", []):
            for genre in period.get("genres", []):
                for author in genre.get("authors", []):
                    for work in author.get("works", []):
                        work_dir = self.output_dir / self._sanitize_filename(period["id"]) / self._sanitize_filename(author["id"])
                        work_dir.mkdir(parents=True, exist_ok=True)

                        work_file = work_dir / f"{self._sanitize_filename(work['id'])}.json"

                        work_stats = self._calculate_work_statistics(work)
                        work_with_context = {
                            "period": {
                                "id": period["id"],
                                "name": period["name"]
                            },
                            "genre": {
                                "id": genre["id"],
                                "name": genre["name"]
                            },
                            "author": {
                                "id": author["id"],
                                "name": author["name"],
                                "abbreviation": author.get("abbreviation")
                            },
                            "work": {**work, "statistics": work_stats}
                        }

                        with open(work_file, 'w', encoding='utf-8') as f:
                            json.dump(work_with_context, f, indent=2, ensure_ascii=False)

                        output_files.append(str(work_file))

                        index_data["works"].append({
                            "id": work["id"],
                            "title": work["title"],
                            "abbreviation": work.get("abbreviation"),
                            "author": author["name"],
                            "period": period["name"],
                            "genre": genre["name"],
                            "file": f"{self._sanitize_filename(period['id'])}/{self._sanitize_filename(author['id'])}/{self._sanitize_filename(work['id'])}.json",
                            "statistics": work_stats
                        })

        index_file = self.output_dir / "works_index.json"
        with open(index_file, 'w', encoding='utf-8') as f:
            json.dump(index_data, f, indent=2, ensure_ascii=False)

        output_files.insert(0, str(index_file))
        return output_files

    def generate_single_work(self, period: Dict, genre: Dict, author: Dict, work: Dict) -> str:
        work_dir = self.output_dir / "single_works"
        work_dir.mkdir(parents=True, exist_ok=True)

        work_file = work_dir / f"{self._sanitize_filename(author['id'])}_{self._sanitize_filename(work['id'])}.json"

        work_stats = self._calculate_work_statistics(work)
        work_with_context = {
            "period": {
                "id": period["id"],
                "name": period["name"]
            },
            "genre": {
                "id": genre["id"],
                "name": genre["name"]
            },
            "author": {
                "id": author["id"],
                "name": author["name"],
                "abbreviation": author.get("abbreviation"),
                "birthYear": author.get("birthYear"),
                "deathYear": author.get("deathYear")
            },
            "work": {**work, "statistics": work_stats}
        }

        with open(work_file, 'w', encoding='utf-8') as f:
            json.dump(work_with_context, f, indent=2, ensure_ascii=False)

        return str(work_file)

    def _add_statistics(self, data: Dict) -> Dict:
        enhanced = data.copy()

        total_authors = 0
        total_works = 0
        total_sections = 0

        for period in enhanced.get("periods", []):
            for genre in period.get("genres", []):
                for author in genre.get("authors", []):
                    total_authors += 1
                    for work in author.get("works", []):
                        total_works += 1
                        total_sections += self._count_sections_in_work(work)

        if "metadata" not in enhanced:
            enhanced["metadata"] = {}

        enhanced["metadata"]["totalAuthors"] = total_authors
        enhanced["metadata"]["totalWorks"] = total_works
        enhanced["metadata"]["totalSections"] = total_sections
        enhanced["metadata"]["generatedAt"] = datetime.utcnow().isoformat() + "Z"

        return enhanced

    def _calculate_period_statistics(self, period: Dict) -> Dict:
        stats = {
            "totalGenres": len(period.get("genres", [])),
            "totalAuthors": 0,
            "totalWorks": 0,
            "totalSections": 0
        }

        for genre in period.get("genres", []):
            for author in genre.get("authors", []):
                stats["totalAuthors"] += 1
                for work in author.get("works", []):
                    stats["totalWorks"] += 1
                    stats["totalSections"] += self._count_sections_in_work(work)

        return stats

    def _calculate_author_statistics(self, author: Dict) -> Dict:
        stats = {
            "totalWorks": len(author.get("works", [])),
            "totalSections": 0,
            "worksByStructure": {}
        }

        for work in author.get("works", []):
            stats["totalSections"] += self._count_sections_in_work(work)
            structure = work.get("structure", "unknown")
            stats["worksByStructure"][structure] = stats["worksByStructure"].get(structure, 0) + 1

        return stats

    def _calculate_work_statistics(self, work: Dict) -> Dict:
        stats = {
            "structure": work.get("structure"),
            "totalSections": self._count_sections_in_work(work)
        }

        if "books" in work and work["books"]:
            stats["totalBooks"] = len(work["books"])
            stats["totalChapters"] = sum(len(book.get("chapters", [])) for book in work["books"])
        elif "chapters" in work and work["chapters"]:
            stats["totalChapters"] = len(work["chapters"])

        return stats

    def _count_sections_in_work(self, work: Dict) -> int:
        count = 0

        if "books" in work:
            for book in work.get("books", []):
                for chapter in book.get("chapters", []):
                    count += len(chapter.get("sections", []))
        elif "chapters" in work:
            for chapter in work.get("chapters", []):
                count += len(chapter.get("sections", []))
        elif "sections" in work:
            count += len(work.get("sections", []))

        return count

    def _sanitize_filename(self, name: str) -> str:
        sanitized = name.replace(" ", "_").replace("/", "_").replace("\\", "_")
        sanitized = "".join(c for c in sanitized if c.isalnum() or c in ("_", "-", "."))
        return sanitized.lower()


def main():
    import sys

    if len(sys.argv) < 2:
        print("Usage: python json_generator.py <input_json> [output_mode]")
        print("Output modes: monolithic, by_period, by_author, by_work")
        sys.exit(1)

    input_file = sys.argv[1]
    output_mode = sys.argv[2] if len(sys.argv) > 2 else "monolithic"

    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    generator = JSONGenerator()
    output_files = generator.generate(data, output_mode)

    print(f"Generated {len(output_files)} file(s):")
    for file in output_files:
        print(f"  - {file}")


if __name__ == "__main__":
    main()
