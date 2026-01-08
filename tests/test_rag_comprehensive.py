#!/usr/bin/env python3
"""
Comprehensive RAG Test Suite for Patrologia
Tests all major Church Fathers are properly indexed and searchable
"""

import sys
import json
from pathlib import Path
from typing import List, Dict, Tuple
from dataclasses import dataclass

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    import chromadb
    from sentence_transformers import SentenceTransformer
    DEPS_AVAILABLE = True
except ImportError:
    DEPS_AVAILABLE = False

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma_db"


@dataclass
class AuthorTest:
    name: str
    min_docs: int
    expected_works: List[str]
    test_queries: List[Tuple[str, List[str]]]


CHURCH_FATHERS_TESTS = [
    AuthorTest(
        name="Ignatius of Antioch",
        min_docs=50,
        expected_works=["Smyrnaeans", "Ephesians", "Romans", "Philadelphians", "Magnesians", "Trallians", "Polycarp"],
        test_queries=[
            ("eucharist flesh body christ", ["eucharist", "flesh"]),
            ("bishop church catholic", ["bishop", "church"]),
        ]
    ),
    AuthorTest(
        name="Justin Martyr",
        min_docs=100,
        expected_works=["Apology", "Dialogue"],
        test_queries=[
            ("logos reason philosophy", ["logos", "reason"]),
            ("baptism water spirit", ["baptism", "water"]),
        ]
    ),
    AuthorTest(
        name="Irenaeus of Lyons",
        min_docs=500,
        expected_works=["Adversus haereses", "Against Heresies"],
        test_queries=[
            ("gnostic heresy refutation", ["heresy", "gnostic"]),
            ("apostolic tradition succession", ["tradition", "apostolic"]),
        ]
    ),
    AuthorTest(
        name="Tertullian",
        min_docs=200,
        expected_works=[],
        test_queries=[
            ("apologetics defense faith", ["faith", "defense"]),
            ("trinity persons substance", ["trinity", "persons"]),
        ]
    ),
    AuthorTest(
        name="Clement of Alexandria",
        min_docs=1000,
        expected_works=["Stromata", "Instructor", "Exhortation"],
        test_queries=[
            ("philosophy faith harmony", ["philosophy", "faith"]),
            ("gnosis true knowledge", ["knowledge", "gnosis"]),
        ]
    ),
    AuthorTest(
        name="Origen",
        min_docs=500,
        expected_works=["Against Celsus"],
        test_queries=[
            ("allegorical interpretation scripture", ["allegorical", "scripture"]),
            ("logos christ preexistence", ["logos", "christ"]),
        ]
    ),
    AuthorTest(
        name="Cyprian of Carthage",
        min_docs=500,
        expected_works=["Unity", "Lapsed"],
        test_queries=[
            ("church unity bishop", ["unity", "bishop"]),
            ("lapsed persecution reconciliation", ["lapsed", "persecution"]),
        ]
    ),
    AuthorTest(
        name="Athanasius",
        min_docs=500,
        expected_works=["Arians", "Incarnation"],
        test_queries=[
            ("arian heresy homoousios", ["arian", "homoousios"]),
            ("incarnation word flesh", ["incarnation", "word"]),
        ]
    ),
    AuthorTest(
        name="Basil the Great",
        min_docs=1000,
        expected_works=["Holy Spirit", "Hexaemeron", "Letters"],
        test_queries=[
            ("holy spirit divinity", ["spirit", "holy"]),
            ("creation days genesis", ["creation", "genesis"]),
        ]
    ),
    AuthorTest(
        name="Gregory Nazianzen",
        min_docs=500,
        expected_works=["Theological Orations", "Orations"],
        test_queries=[
            ("trinity theological orations", ["trinity", "orations"]),
            ("incarnation assumed healed", ["assumed", "healed"]),
        ]
    ),
    AuthorTest(
        name="Gregory of Nyssa",
        min_docs=300,
        expected_works=["Catechism", "Life of Moses"],
        test_queries=[
            ("soul resurrection body", ["soul", "resurrection"]),
            ("apocatastasis restoration", ["restoration"]),
        ]
    ),
    AuthorTest(
        name="John Chrysostom",
        min_docs=10000,
        expected_works=["Matthew", "John", "Romans", "Corinthians", "Hebrews"],
        test_queries=[
            ("homily preaching gospel", ["homily", "gospel"]),
            ("almsgiving poor charity", ["almsgiving", "poor"]),
        ]
    ),
    AuthorTest(
        name="Ambrose",
        min_docs=2000,
        expected_works=["Mysteries", "Sacraments", "Faith"],
        test_queries=[
            ("sacraments mysteries initiation", ["sacraments", "mysteries"]),
            ("virgin mary perpetual", ["virgin", "mary"]),
        ]
    ),
    AuthorTest(
        name="Jerome",
        min_docs=1000,
        expected_works=["Letters", "Commentary"],
        test_queries=[
            ("scripture translation vulgate", ["scripture", "translation"]),
            ("virginity asceticism monasticism", ["virginity", "monasticism"]),
        ]
    ),
    AuthorTest(
        name="Augustine of Hippo",
        min_docs=10000,
        expected_works=["Confessions", "City of God", "Trinity", "John"],
        test_queries=[
            ("grace predestination election", ["grace", "predestination"]),
            ("original sin fall adam", ["sin", "original"]),
            ("two cities earthly heavenly", ["city", "earthly"]),
        ]
    ),
    AuthorTest(
        name="Cyril of Jerusalem",
        min_docs=500,
        expected_works=["Catechetical", "Lectures"],
        test_queries=[
            ("catechetical baptism instruction", ["catechetical", "baptism"]),
            ("creed explanation articles", ["creed", "articles"]),
        ]
    ),
    AuthorTest(
        name="Leo the Great, Pope",
        min_docs=500,
        expected_works=["Letters", "Sermons", "Tome"],
        test_queries=[
            ("two natures christ hypostatic", ["natures", "christ"]),
            ("petrine primacy rome", ["peter", "rome"]),
        ]
    ),
    AuthorTest(
        name="John of Damascus",
        min_docs=300,
        expected_works=["Orthodox Faith", "Exposition"],
        test_queries=[
            ("iconoclasm images veneration", ["icons", "images"]),
            ("orthodox faith exposition", ["faith", "orthodox"]),
        ]
    ),
    AuthorTest(
        name="John Cassian",
        min_docs=1000,
        expected_works=["Conferences", "Institutes"],
        test_queries=[
            ("monasticism desert fathers", ["monasticism", "desert"]),
            ("prayer contemplation", ["prayer", "contemplation"]),
        ]
    ),
    AuthorTest(
        name="Eusebius of Caesarea",
        min_docs=1500,
        expected_works=["Ecclesiastical History", "Church History"],
        test_queries=[
            ("church history persecution", ["history", "church"]),
            ("martyrs constantine", ["martyrs", "constantine"]),
        ]
    ),
]


class ComprehensiveRAGTester:
    def __init__(self):
        if not DEPS_AVAILABLE:
            raise ImportError("Required dependencies not available")

        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = self.client.get_collection("patrologia")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.results = {
            "passed": [],
            "failed": [],
            "warnings": []
        }

    def test_author_indexed(self, test: AuthorTest) -> Dict:
        result = {
            "author": test.name,
            "tests": [],
            "passed": True
        }

        docs = self.collection.get(
            where={"author": test.name},
            include=["metadatas"],
            limit=20000
        )

        doc_count = len(docs['ids'])
        if doc_count >= test.min_docs:
            result["tests"].append({
                "name": "document_count",
                "passed": True,
                "message": f"Found {doc_count} documents (min: {test.min_docs})"
            })
        else:
            result["tests"].append({
                "name": "document_count",
                "passed": False,
                "message": f"Only {doc_count} documents (min: {test.min_docs})"
            })
            result["passed"] = False

        if test.expected_works:
            works = set()
            for meta in docs['metadatas']:
                works.add(meta.get('work', ''))

            for expected_work in test.expected_works:
                found = any(
                    expected_work.lower() in w.lower() or w.lower() in expected_work.lower()
                    for w in works
                )
                if found:
                    result["tests"].append({
                        "name": f"work_{expected_work}",
                        "passed": True,
                        "message": f"Work '{expected_work}' found"
                    })
                else:
                    result["tests"].append({
                        "name": f"work_{expected_work}",
                        "passed": False,
                        "message": f"Work '{expected_work}' NOT found. Available: {list(works)[:3]}"
                    })

        return result

    def test_author_searchable(self, test: AuthorTest) -> Dict:
        result = {
            "author": test.name,
            "tests": [],
            "passed": True
        }

        for query, expected_keywords in test.test_queries:
            query_embedding = self.model.encode([query])[0].tolist()

            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=10,
                include=["documents", "metadatas"]
            )

            found_author = False
            found_keywords = False

            if results['ids'] and results['ids'][0]:
                for i, doc_id in enumerate(results['ids'][0]):
                    meta = results['metadatas'][0][i]
                    doc = results['documents'][0][i].lower()

                    if test.name.lower() in meta.get('author', '').lower():
                        found_author = True

                    keyword_matches = sum(1 for kw in expected_keywords if kw.lower() in doc)
                    if keyword_matches >= len(expected_keywords) // 2:
                        found_keywords = True

            if found_author:
                result["tests"].append({
                    "name": f"search_{query[:30]}",
                    "passed": True,
                    "message": f"Author found in top 10 for '{query[:40]}'"
                })
            else:
                result["tests"].append({
                    "name": f"search_{query[:30]}",
                    "passed": False,
                    "message": f"Author NOT found in top 10 for '{query[:40]}'"
                })
                result["passed"] = False

        return result

    def run_all_tests(self) -> Dict:
        print("=" * 60)
        print("COMPREHENSIVE RAG TEST SUITE")
        print("=" * 60)
        print(f"\nTotal authors to test: {len(CHURCH_FATHERS_TESTS)}")
        print(f"Collection size: {self.collection.count()} documents\n")

        all_results = {
            "summary": {
                "total_authors": len(CHURCH_FATHERS_TESTS),
                "passed": 0,
                "failed": 0,
                "total_tests": 0,
                "tests_passed": 0,
                "tests_failed": 0
            },
            "authors": []
        }

        for test in CHURCH_FATHERS_TESTS:
            print(f"Testing: {test.name}...")

            index_result = self.test_author_indexed(test)
            search_result = self.test_author_searchable(test)

            combined = {
                "author": test.name,
                "index_tests": index_result["tests"],
                "search_tests": search_result["tests"],
                "passed": index_result["passed"] and search_result["passed"]
            }

            all_results["authors"].append(combined)

            test_count = len(index_result["tests"]) + len(search_result["tests"])
            passed_count = sum(1 for t in index_result["tests"] if t["passed"])
            passed_count += sum(1 for t in search_result["tests"] if t["passed"])

            all_results["summary"]["total_tests"] += test_count
            all_results["summary"]["tests_passed"] += passed_count
            all_results["summary"]["tests_failed"] += (test_count - passed_count)

            if combined["passed"]:
                all_results["summary"]["passed"] += 1
                print(f"  PASSED ({passed_count}/{test_count} tests)")
            else:
                all_results["summary"]["failed"] += 1
                print(f"  FAILED ({passed_count}/{test_count} tests)")
                for t in index_result["tests"] + search_result["tests"]:
                    if not t["passed"]:
                        print(f"    - {t['name']}: {t['message']}")

        return all_results

    def print_summary(self, results: Dict):
        print("\n" + "=" * 60)
        print("TEST SUMMARY")
        print("=" * 60)

        s = results["summary"]
        print(f"\nAuthors: {s['passed']}/{s['total_authors']} passed")
        print(f"Tests: {s['tests_passed']}/{s['total_tests']} passed")
        print(f"Pass Rate: {s['passed']/s['total_authors']*100:.1f}%")

        print("\n--- FAILED AUTHORS ---")
        for author in results["authors"]:
            if not author["passed"]:
                print(f"\n{author['author']}:")
                for t in author["index_tests"] + author["search_tests"]:
                    if not t["passed"]:
                        print(f"  - {t['message']}")


def run_tests():
    tester = ComprehensiveRAGTester()
    results = tester.run_all_tests()
    tester.print_summary(results)

    report_path = DATA_DIR / "evaluations" / "comprehensive_test_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nReport saved to: {report_path}")

    return results["summary"]["passed"] == results["summary"]["total_authors"]


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
