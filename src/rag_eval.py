#!/usr/bin/env python3
"""
RAG Evaluation Framework for Patrologia
Implements industry-standard metrics: Precision@K, Recall@K, MRR, NDCG
"""

import json
import math
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime
import re

try:
    import chromadb
    from sentence_transformers import SentenceTransformer, CrossEncoder
    import numpy as np
    DEPS_AVAILABLE = True
except ImportError:
    DEPS_AVAILABLE = False

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma_db"
EVAL_DIR = DATA_DIR / "evaluations"


@dataclass
class EvalTestCase:
    query: str
    expected_authors: List[str]
    expected_works: List[str] = field(default_factory=list)
    expected_keywords: List[str] = field(default_factory=list)
    category: str = "general"
    difficulty: str = "medium"
    notes: str = ""


@dataclass
class EvalResult:
    test_case: EvalTestCase
    retrieved_docs: List[Dict]
    precision_at_k: Dict[int, float]
    recall_at_k: Dict[int, float]
    mrr: float
    ndcg_at_k: Dict[int, float]
    first_relevant_rank: Optional[int]
    passed: bool
    errors: List[str] = field(default_factory=list)


GROUND_TRUTH_TEST_CASES = [
    EvalTestCase(
        query="confess not the eucharist to be the flesh of our Saviour Jesus Christ",
        expected_authors=["Ignatius of Antioch"],
        expected_works=["Epistle to the Smyrnaeans", "Smyrnaeans"],
        expected_keywords=["eucharist", "flesh", "christ"],
        category="eucharist",
        difficulty="easy",
        notes="Famous Ignatius quote on Real Presence"
    ),
    EvalTestCase(
        query="In the beginning was the Word, and the Word was with God",
        expected_authors=["John Chrysostom", "Augustine of Hippo", "Origen"],
        expected_keywords=["word", "logos", "beginning"],
        category="christology",
        difficulty="easy",
        notes="John 1:1 commentary"
    ),
    EvalTestCase(
        query="the blood of Christians is seed",
        expected_authors=["Tertullian"],
        expected_works=["Apologeticum", "Apology"],
        expected_keywords=["blood", "seed", "martyrs"],
        category="martyrdom",
        difficulty="easy",
        notes="Famous Tertullian quote on martyrdom"
    ),
    EvalTestCase(
        query="our hearts are restless until they rest in you",
        expected_authors=["Augustine of Hippo"],
        expected_works=["Confessions"],
        expected_keywords=["restless", "rest", "heart"],
        category="spirituality",
        difficulty="easy",
        notes="Augustine's famous opening of Confessions"
    ),
    EvalTestCase(
        query="wherever the bishop appears, there let the people be",
        expected_authors=["Ignatius of Antioch"],
        expected_works=["Smyrnaeans", "Epistle to the Smyrnaeans"],
        expected_keywords=["bishop", "church", "catholic"],
        category="ecclesiology",
        difficulty="medium",
        notes="First use of 'Catholic Church'"
    ),
    EvalTestCase(
        query="trinity three persons one substance",
        expected_authors=["Augustine of Hippo", "Athanasius", "Basil the Great", "Gregory Nazianzen"],
        expected_keywords=["trinity", "persons", "substance", "homoousios"],
        category="trinity",
        difficulty="medium",
        notes="Trinitarian doctrine"
    ),
    EvalTestCase(
        query="baptism regeneration water spirit",
        expected_authors=["Cyril of Jerusalem", "John Chrysostom", "Ambrose", "Augustine of Hippo"],
        expected_keywords=["baptism", "water", "spirit", "regeneration"],
        category="sacraments",
        difficulty="medium",
        notes="Baptismal theology"
    ),
    EvalTestCase(
        query="against the heresy of Arius",
        expected_authors=["Athanasius"],
        expected_works=["Against the Arians", "Orations Against the Arians"],
        expected_keywords=["arius", "arian", "heresy", "homoousios"],
        category="apologetics",
        difficulty="easy",
        notes="Athanasius anti-Arian writings"
    ),
    EvalTestCase(
        query="the glory of God is man fully alive",
        expected_authors=["Irenaeus of Lyons"],
        expected_works=["Against Heresies"],
        expected_keywords=["glory", "god", "man", "alive"],
        category="anthropology",
        difficulty="medium",
        notes="Famous Irenaeus quote"
    ),
    EvalTestCase(
        query="what has not been assumed has not been healed",
        expected_authors=["Gregory Nazianzen"],
        expected_keywords=["assumed", "healed", "nature"],
        category="christology",
        difficulty="hard",
        notes="Gregory's soteriological principle"
    ),
    EvalTestCase(
        query="perpetual virginity of Mary",
        expected_authors=["Jerome", "Augustine of Hippo", "Ambrose"],
        expected_keywords=["virgin", "mary", "perpetual"],
        category="mariology",
        difficulty="medium",
        notes="Marian doctrine"
    ),
    EvalTestCase(
        query="interpretation of Genesis creation",
        expected_authors=["Augustine of Hippo", "Basil the Great", "Ambrose", "Origen"],
        expected_keywords=["genesis", "creation", "days"],
        category="exegesis",
        difficulty="medium",
        notes="Hexaemeron commentaries"
    ),
    EvalTestCase(
        query="predestination grace free will",
        expected_authors=["Augustine of Hippo"],
        expected_keywords=["predestination", "grace", "will", "election"],
        category="soteriology",
        difficulty="medium",
        notes="Augustinian grace theology"
    ),
    EvalTestCase(
        query="apostolic succession bishops",
        expected_authors=["Irenaeus of Lyons", "Clement of Rome", "Cyprian of Carthage"],
        expected_keywords=["apostolic", "succession", "bishop"],
        category="ecclesiology",
        difficulty="medium",
        notes="Church authority"
    ),
    EvalTestCase(
        query="allegorical interpretation of Scripture",
        expected_authors=["Origen", "Clement of Alexandria"],
        expected_keywords=["allegorical", "spiritual", "interpretation"],
        category="hermeneutics",
        difficulty="medium",
        notes="Alexandrian exegesis"
    ),
    EvalTestCase(
        query="Nicene Creed homoousios consubstantial",
        expected_authors=["Athanasius", "Councils"],
        expected_keywords=["nicene", "homoousios", "creed", "consubstantial"],
        category="creeds",
        difficulty="easy",
        notes="Council of Nicaea"
    ),
    EvalTestCase(
        query="the rule of faith",
        expected_authors=["Irenaeus of Lyons", "Tertullian"],
        expected_keywords=["rule", "faith", "tradition"],
        category="tradition",
        difficulty="medium",
        notes="Regula fidei"
    ),
    EvalTestCase(
        query="two natures of Christ divine and human",
        expected_authors=["Leo the Great, Pope", "Councils", "John of Damascus"],
        expected_keywords=["natures", "divine", "human", "christ"],
        category="christology",
        difficulty="medium",
        notes="Chalcedonian Christology"
    ),
    EvalTestCase(
        query="desert fathers monasticism",
        expected_authors=["John Cassian", "Athanasius"],
        expected_keywords=["desert", "monk", "monastery", "ascetic"],
        category="monasticism",
        difficulty="medium",
        notes="Early monasticism"
    ),
    EvalTestCase(
        query="city of God versus earthly city",
        expected_authors=["Augustine of Hippo"],
        expected_works=["City of God"],
        expected_keywords=["city", "god", "earthly"],
        category="eschatology",
        difficulty="easy",
        notes="De Civitate Dei"
    ),
]


class RAGEvaluator:
    def __init__(self, use_reranker: bool = True):
        if not DEPS_AVAILABLE:
            raise ImportError("Required dependencies not available")

        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = self.client.get_collection("patrologia")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        self.reranker = None
        if use_reranker:
            try:
                self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            except Exception as e:
                print(f"Warning: Could not load reranker: {e}")

        EVAL_DIR.mkdir(parents=True, exist_ok=True)

    def is_relevant(self, doc: Dict, test_case: EvalTestCase) -> bool:
        meta = doc.get('metadata', {})
        text = doc.get('text', '').lower()
        author = meta.get('author', '').lower()
        work = meta.get('work', '').lower()

        author_match = any(
            exp.lower() in author or author in exp.lower()
            for exp in test_case.expected_authors
        )

        work_match = False
        if test_case.expected_works:
            work_match = any(
                exp.lower() in work or work in exp.lower()
                for exp in test_case.expected_works
            )

        keyword_match = False
        if test_case.expected_keywords:
            keyword_match = sum(
                1 for kw in test_case.expected_keywords
                if kw.lower() in text
            ) >= len(test_case.expected_keywords) // 2 + 1

        if test_case.expected_works:
            return author_match and (work_match or keyword_match)
        else:
            return author_match and keyword_match

    def precision_at_k(self, retrieved: List[Dict], test_case: EvalTestCase, k: int) -> float:
        if k <= 0 or not retrieved:
            return 0.0

        top_k = retrieved[:k]
        relevant_count = sum(1 for doc in top_k if self.is_relevant(doc, test_case))
        return relevant_count / k

    def recall_at_k(self, retrieved: List[Dict], test_case: EvalTestCase, k: int, total_relevant: int = None) -> float:
        if k <= 0 or not retrieved:
            return 0.0

        if total_relevant is None:
            total_relevant = len(test_case.expected_authors)

        if total_relevant == 0:
            return 0.0

        top_k = retrieved[:k]
        relevant_count = sum(1 for doc in top_k if self.is_relevant(doc, test_case))
        return relevant_count / total_relevant

    def mrr(self, retrieved: List[Dict], test_case: EvalTestCase) -> float:
        for i, doc in enumerate(retrieved, 1):
            if self.is_relevant(doc, test_case):
                return 1.0 / i
        return 0.0

    def dcg_at_k(self, retrieved: List[Dict], test_case: EvalTestCase, k: int) -> float:
        dcg = 0.0
        for i, doc in enumerate(retrieved[:k], 1):
            rel = 1 if self.is_relevant(doc, test_case) else 0
            dcg += rel / math.log2(i + 1)
        return dcg

    def ndcg_at_k(self, retrieved: List[Dict], test_case: EvalTestCase, k: int) -> float:
        dcg = self.dcg_at_k(retrieved, test_case, k)

        ideal_rels = [1] * min(k, len(test_case.expected_authors))
        ideal_rels.extend([0] * (k - len(ideal_rels)))

        idcg = 0.0
        for i, rel in enumerate(ideal_rels, 1):
            idcg += rel / math.log2(i + 1)

        if idcg == 0:
            return 0.0
        return dcg / idcg

    def search(self, query: str, n_results: int = 20, use_reranking: bool = True) -> List[Dict]:
        query_embedding = self.model.encode([query])[0].tolist()

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results * 2 if use_reranking and self.reranker else n_results,
            include=["documents", "metadatas", "distances"]
        )

        formatted = []
        if results['ids'] and results['ids'][0]:
            for i, doc_id in enumerate(results['ids'][0]):
                formatted.append({
                    'id': doc_id,
                    'text': results['documents'][0][i] if results['documents'] else '',
                    'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                    'score': 1 - results['distances'][0][i] if results['distances'] else 0
                })

        if use_reranking and self.reranker and formatted:
            pairs = [(query, doc['text'][:512]) for doc in formatted]
            rerank_scores = self.reranker.predict(pairs)

            for i, doc in enumerate(formatted):
                doc['rerank_score'] = float(rerank_scores[i])

            formatted.sort(key=lambda x: x['rerank_score'], reverse=True)

        return formatted[:n_results]

    def evaluate_test_case(self, test_case: EvalTestCase, n_results: int = 10, use_reranking: bool = True) -> EvalResult:
        errors = []

        try:
            retrieved = self.search(test_case.query, n_results=n_results, use_reranking=use_reranking)
        except Exception as e:
            errors.append(f"Search error: {str(e)}")
            retrieved = []

        k_values = [1, 3, 5, 10]

        precision = {k: self.precision_at_k(retrieved, test_case, k) for k in k_values}
        recall = {k: self.recall_at_k(retrieved, test_case, k) for k in k_values}
        mrr_score = self.mrr(retrieved, test_case)
        ndcg = {k: self.ndcg_at_k(retrieved, test_case, k) for k in k_values}

        first_relevant = None
        for i, doc in enumerate(retrieved, 1):
            if self.is_relevant(doc, test_case):
                first_relevant = i
                break

        passed = precision[5] > 0 or mrr_score > 0

        return EvalResult(
            test_case=test_case,
            retrieved_docs=retrieved,
            precision_at_k=precision,
            recall_at_k=recall,
            mrr=mrr_score,
            ndcg_at_k=ndcg,
            first_relevant_rank=first_relevant,
            passed=passed,
            errors=errors
        )

    def run_full_evaluation(self, test_cases: List[EvalTestCase] = None, use_reranking: bool = True) -> Dict:
        if test_cases is None:
            test_cases = GROUND_TRUTH_TEST_CASES

        results = []
        for tc in test_cases:
            print(f"Evaluating: {tc.query[:50]}...")
            result = self.evaluate_test_case(tc, use_reranking=use_reranking)
            results.append(result)

        passed = sum(1 for r in results if r.passed)
        failed = len(results) - passed

        avg_precision = {k: sum(r.precision_at_k[k] for r in results) / len(results) for k in [1, 3, 5, 10]}
        avg_recall = {k: sum(r.recall_at_k[k] for r in results) / len(results) for k in [1, 3, 5, 10]}
        avg_mrr = sum(r.mrr for r in results) / len(results)
        avg_ndcg = {k: sum(r.ndcg_at_k[k] for r in results) / len(results) for k in [1, 3, 5, 10]}

        by_category = {}
        for r in results:
            cat = r.test_case.category
            if cat not in by_category:
                by_category[cat] = {'passed': 0, 'failed': 0, 'mrr_sum': 0, 'count': 0}
            by_category[cat]['count'] += 1
            by_category[cat]['mrr_sum'] += r.mrr
            if r.passed:
                by_category[cat]['passed'] += 1
            else:
                by_category[cat]['failed'] += 1

        for cat in by_category:
            by_category[cat]['avg_mrr'] = by_category[cat]['mrr_sum'] / by_category[cat]['count']

        failed_cases = [
            {
                'query': r.test_case.query,
                'expected_authors': r.test_case.expected_authors,
                'category': r.test_case.category,
                'mrr': r.mrr,
                'top_results': [
                    {'author': d['metadata'].get('author'), 'work': d['metadata'].get('work'), 'score': d.get('score', 0)}
                    for d in r.retrieved_docs[:3]
                ]
            }
            for r in results if not r.passed
        ]

        report = {
            'timestamp': datetime.now().isoformat(),
            'config': {
                'use_reranking': use_reranking,
                'total_tests': len(test_cases),
                'collection_size': self.collection.count()
            },
            'summary': {
                'passed': passed,
                'failed': failed,
                'pass_rate': passed / len(results) if results else 0
            },
            'metrics': {
                'avg_precision_at_k': avg_precision,
                'avg_recall_at_k': avg_recall,
                'avg_mrr': avg_mrr,
                'avg_ndcg_at_k': avg_ndcg
            },
            'by_category': by_category,
            'failed_cases': failed_cases
        }

        report_path = EVAL_DIR / f"eval_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)

        return report

    def print_report(self, report: Dict):
        print("\n" + "=" * 60)
        print("RAG EVALUATION REPORT")
        print("=" * 60)

        print(f"\nCollection Size: {report['config']['collection_size']} documents")
        print(f"Reranking: {'Enabled' if report['config']['use_reranking'] else 'Disabled'}")

        print(f"\n--- SUMMARY ---")
        print(f"Total Tests: {report['config']['total_tests']}")
        print(f"Passed: {report['summary']['passed']}")
        print(f"Failed: {report['summary']['failed']}")
        print(f"Pass Rate: {report['summary']['pass_rate']:.1%}")

        print(f"\n--- METRICS ---")
        print(f"Mean Reciprocal Rank (MRR): {report['metrics']['avg_mrr']:.3f}")

        print("\nPrecision@K:")
        for k, v in report['metrics']['avg_precision_at_k'].items():
            print(f"  P@{k}: {v:.3f}")

        print("\nRecall@K:")
        for k, v in report['metrics']['avg_recall_at_k'].items():
            print(f"  R@{k}: {v:.3f}")

        print("\nNDCG@K:")
        for k, v in report['metrics']['avg_ndcg_at_k'].items():
            print(f"  NDCG@{k}: {v:.3f}")

        print(f"\n--- BY CATEGORY ---")
        for cat, stats in sorted(report['by_category'].items()):
            print(f"  {cat}: {stats['passed']}/{stats['count']} passed, MRR={stats['avg_mrr']:.3f}")

        if report['failed_cases']:
            print(f"\n--- FAILED CASES ---")
            for fc in report['failed_cases']:
                print(f"\n  Query: {fc['query'][:60]}...")
                print(f"  Expected: {', '.join(fc['expected_authors'])}")
                print(f"  Category: {fc['category']}")
                print(f"  Got:")
                for tr in fc['top_results']:
                    print(f"    - {tr['author']}: {tr['work']} (score: {tr['score']:.3f})")


class DataQualityAuditor:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = self.client.get_collection("patrologia")

    def audit_author_coverage(self) -> Dict:
        expected_authors = {
            "Ignatius of Antioch": [
                "Epistle to the Ephesians",
                "Epistle to the Magnesians",
                "Epistle to the Trallians",
                "Epistle to the Romans",
                "Epistle to the Philadelphians",
                "Epistle to the Smyrnaeans",
                "Epistle to Polycarp",
            ],
            "Justin Martyr": ["First Apology", "Second Apology", "Dialogue with Trypho"],
            "Irenaeus of Lyons": ["Against Heresies"],
            "Tertullian": ["Apology", "Against Marcion", "On Baptism"],
            "Origen": ["On First Principles", "Against Celsus", "Commentary on John"],
            "Athanasius": ["On the Incarnation", "Against the Arians"],
            "Augustine of Hippo": ["Confessions", "City of God", "On the Trinity"],
            "John Chrysostom": ["Homilies on Matthew", "Homilies on John"],
            "Jerome": ["Letters", "Against Jovinianus"],
            "Basil the Great": ["On the Holy Spirit", "Hexaemeron"],
            "Gregory Nazianzen": ["Theological Orations"],
            "Gregory of Nyssa": ["Life of Moses", "On the Soul and the Resurrection"],
            "Cyril of Jerusalem": ["Catechetical Lectures"],
            "Ambrose": ["On the Mysteries", "On the Sacraments"],
            "Leo the Great, Pope": ["Tome of Leo"],
        }

        results = self.collection.get(
            limit=self.collection.count(),
            include=['metadatas']
        )

        indexed = {}
        for meta in results['metadatas']:
            author = meta.get('author', 'Unknown')
            work = meta.get('work', 'Unknown')
            if author not in indexed:
                indexed[author] = set()
            indexed[author].add(work)

        audit_results = {
            'total_documents': self.collection.count(),
            'total_authors': len(indexed),
            'coverage': {},
            'missing': {},
            'indexed_works': {}
        }

        for author, expected_works in expected_authors.items():
            author_indexed = indexed.get(author, set())
            audit_results['indexed_works'][author] = list(author_indexed)

            missing = []
            for work in expected_works:
                found = any(
                    work.lower() in w.lower() or w.lower() in work.lower()
                    for w in author_indexed
                )
                if not found:
                    missing.append(work)

            if missing:
                audit_results['missing'][author] = missing

            audit_results['coverage'][author] = {
                'expected': len(expected_works),
                'found': len(expected_works) - len(missing),
                'missing_count': len(missing)
            }

        return audit_results

    def print_audit(self, audit: Dict):
        print("\n" + "=" * 60)
        print("DATA QUALITY AUDIT")
        print("=" * 60)

        print(f"\nTotal Documents: {audit['total_documents']}")
        print(f"Total Authors: {audit['total_authors']}")

        print("\n--- COVERAGE BY AUTHOR ---")
        for author, cov in sorted(audit['coverage'].items()):
            status = "OK" if cov['missing_count'] == 0 else "MISSING"
            print(f"  {author}: {cov['found']}/{cov['expected']} works [{status}]")

        if audit['missing']:
            print("\n--- MISSING WORKS ---")
            for author, works in audit['missing'].items():
                print(f"\n  {author}:")
                for w in works:
                    print(f"    - {w}")


def main():
    import sys

    if len(sys.argv) > 1:
        command = sys.argv[1].lower()

        if command == 'eval':
            use_rerank = '--no-rerank' not in sys.argv
            evaluator = RAGEvaluator(use_reranker=use_rerank)
            report = evaluator.run_full_evaluation(use_reranking=use_rerank)
            evaluator.print_report(report)

        elif command == 'audit':
            auditor = DataQualityAuditor()
            audit = auditor.audit_author_coverage()
            auditor.print_audit(audit)

        elif command == 'compare':
            print("Running comparison: With vs Without Reranking")
            evaluator = RAGEvaluator(use_reranker=True)

            print("\n--- WITHOUT RERANKING ---")
            report_no_rerank = evaluator.run_full_evaluation(use_reranking=False)

            print("\n--- WITH RERANKING ---")
            report_rerank = evaluator.run_full_evaluation(use_reranking=True)

            print("\n" + "=" * 60)
            print("COMPARISON RESULTS")
            print("=" * 60)
            print(f"\nWithout Reranking:")
            print(f"  MRR: {report_no_rerank['metrics']['avg_mrr']:.3f}")
            print(f"  P@5: {report_no_rerank['metrics']['avg_precision_at_k'][5]:.3f}")
            print(f"  Pass Rate: {report_no_rerank['summary']['pass_rate']:.1%}")

            print(f"\nWith Reranking:")
            print(f"  MRR: {report_rerank['metrics']['avg_mrr']:.3f}")
            print(f"  P@5: {report_rerank['metrics']['avg_precision_at_k'][5]:.3f}")
            print(f"  Pass Rate: {report_rerank['summary']['pass_rate']:.1%}")

            mrr_delta = report_rerank['metrics']['avg_mrr'] - report_no_rerank['metrics']['avg_mrr']
            print(f"\nImprovement:")
            print(f"  MRR: {mrr_delta:+.3f}")

        else:
            print("Usage: rag_eval.py [eval|audit|compare] [--no-rerank]")

    else:
        evaluator = RAGEvaluator()
        report = evaluator.run_full_evaluation()
        evaluator.print_report(report)


if __name__ == "__main__":
    main()
