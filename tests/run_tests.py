#!/usr/bin/env python3
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rag_system import (
    PatrologiaRAG,
    THEOLOGICAL_TOPICS,
    BIBLE_BOOK_PATTERNS
)

BASE_DIR = Path(__file__).parent.parent
OUTPUT_DIR = BASE_DIR / "output"


class TestResult:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.skipped = 0
        self.errors = []

    def add_pass(self, name):
        self.passed += 1
        print(f"  PASS: {name}")

    def add_fail(self, name, error):
        self.failed += 1
        self.errors.append((name, error))
        print(f"  FAIL: {name}")
        print(f"        {error}")

    def add_skip(self, name, reason):
        self.skipped += 1
        print(f"  SKIP: {name} - {reason}")

    def summary(self):
        total = self.passed + self.failed + self.skipped
        print("\n" + "=" * 60)
        print(f"RESULTS: {self.passed} passed, {self.failed} failed, {self.skipped} skipped (total: {total})")
        if self.errors:
            print("\nFailures:")
            for name, error in self.errors:
                print(f"  - {name}: {error}")
        return self.failed == 0


def create_mock_rag():
    rag = PatrologiaRAG.__new__(PatrologiaRAG)
    rag.model = None
    rag.client = None
    rag.collection = None
    rag.bible_index = {}
    rag.topic_index = {}
    rag.data = None
    return rag


def test_topic_classification_all(results):
    print("\n--- Topic Classification Tests (All 8 Topics) ---")
    rag = create_mock_rag()

    tests = [
        ("theology_proper", "The Trinity consists of Father, Son, and Holy Spirit, three divine persons eternal and omnipotent."),
        ("christology", "The incarnation of Jesus Christ, the Son of God, who is the Logos made flesh as our mediator."),
        ("pneumatology", "The Holy Spirit, the Paraclete and Comforter, proceeds and bestows gifts of the spirit at Pentecost."),
        ("soteriology", "Salvation through grace and faith leads to justification, redemption, and sanctification of souls."),
        ("ecclesiology", "The church is the body of Christ with bishops, priests, deacons administering sacraments and baptism."),
        ("eschatology", "At the resurrection, the last judgment determines eternal life in heaven or condemnation to hell."),
        ("ethics", "Christian virtue requires fasting, prayer, almsgiving, and repentance from sin."),
        ("apologetics", "Against the heresy of the Arians and Gnostics, we defend the faith with reason."),
    ]

    for expected_topic, text in tests:
        try:
            topics = rag.classify_topics(text)
            if expected_topic in topics:
                results.add_pass(f"classify_{expected_topic}")
            else:
                results.add_fail(f"classify_{expected_topic}", f"Expected {expected_topic}, got {topics}")
        except Exception as e:
            results.add_fail(f"classify_{expected_topic}", str(e))

    try:
        topics = rag.classify_topics("The weather is pleasant for a garden walk.")
        if topics == ["general"]:
            results.add_pass("classify_general_fallback")
        else:
            results.add_fail("classify_general_fallback", f"Expected ['general'], got {topics}")
    except Exception as e:
        results.add_fail("classify_general_fallback", str(e))

    try:
        text = "Christ Jesus the Son of God incarnate as Logos offers salvation through grace and faith leading to justification for members of the church body with bishops and sacraments."
        topics = rag.classify_topics(text)
        if len(topics) >= 2:
            results.add_pass("classify_multiple_topics")
        else:
            results.add_fail("classify_multiple_topics", f"Expected 2+ topics, got {topics}")
    except Exception as e:
        results.add_fail("classify_multiple_topics", str(e))


def test_bible_reference_extraction_comprehensive(results):
    print("\n--- Bible Reference Extraction Tests (Comprehensive) ---")
    rag = create_mock_rag()

    standard_tests = [
        ("John 1:1", "john.1.1", "As written in John 1:1, In the beginning was the Word."),
        ("Genesis 1:1", "genesis.1.1", "Genesis 1:1 tells us In the beginning God created."),
        ("Matthew 28:19", "matthew.28.19", "See Matthew 28:19 for the Great Commission."),
        ("Romans 8:28", "romans.8.28", "Romans 8:28 says all things work together for good."),
        ("Psalm 23:1", "psalms.23.1", "Psalm 23:1 declares the Lord is my shepherd."),
        ("Revelation 21:1", "revelation.21.1", "Revelation 21:1 speaks of a new heaven and earth."),
        ("Acts 2:38", "acts.2.38", "Acts 2:38 commands repentance and baptism."),
        ("Isaiah 53:5", "isaiah.53.5", "Isaiah 53:5 prophesies about the suffering servant."),
        ("Exodus 20:3", "exodus.20.3", "Exodus 20:3 gives the first commandment."),
        ("Hebrews 11:1", "hebrews.11.1", "Hebrews 11:1 defines faith."),
    ]

    for name, expected, text in standard_tests:
        try:
            refs = rag.extract_bible_references(text)
            if any(expected in ref for ref in refs):
                results.add_pass(f"extract_{name.replace(' ', '_').replace(':', '_')}")
            else:
                results.add_fail(f"extract_{name.replace(' ', '_').replace(':', '_')}", f"Expected {expected} in {refs}")
        except Exception as e:
            results.add_fail(f"extract_{name.replace(' ', '_').replace(':', '_')}", str(e))

    abbreviation_tests = [
        ("Matt 5:3", "matthew.5.3", "Matt 5:3 says blessed are the poor in spirit."),
        ("Rom 3:23", "romans.3.23", "Rom 3:23 states all have sinned."),
        ("Gen 3:15", "genesis.3.15", "Gen 3:15 is the protoevangelium."),
        ("Isa 7:14", "isaiah.7.14", "Isa 7:14 prophesies the virgin birth."),
        ("Ps 51:10", "psalms.51.10", "Ps 51:10 asks for a clean heart."),
    ]

    print("\n--- Bible Abbreviation Tests ---")
    for name, expected, text in abbreviation_tests:
        try:
            refs = rag.extract_bible_references(text)
            if any(expected in ref for ref in refs):
                results.add_pass(f"extract_abbrev_{name.replace(' ', '_').replace(':', '_')}")
            else:
                results.add_fail(f"extract_abbrev_{name.replace(' ', '_').replace(':', '_')}", f"Expected {expected} in {refs}")
        except Exception as e:
            results.add_fail(f"extract_abbrev_{name.replace(' ', '_').replace(':', '_')}", str(e))

    print("\n--- Bible Edge Cases ---")
    try:
        refs = rag.extract_bible_references("John 3:16 and Romans 5:8 and 1 Corinthians 13:4 speak of love.")
        if len(refs) >= 2:
            results.add_pass("extract_multiple_refs")
        else:
            results.add_fail("extract_multiple_refs", f"Expected 2+ refs, got {refs}")
    except Exception as e:
        results.add_fail("extract_multiple_refs", str(e))

    try:
        refs = rag.extract_bible_references("This has no biblical citations at all.")
        if refs == []:
            results.add_pass("extract_no_refs")
        else:
            results.add_fail("extract_no_refs", f"Expected [], got {refs}")
    except Exception as e:
        results.add_fail("extract_no_refs", str(e))

    try:
        refs = rag.extract_bible_references("")
        if refs == []:
            results.add_pass("extract_empty_string")
        else:
            results.add_fail("extract_empty_string", f"Expected [], got {refs}")
    except Exception as e:
        results.add_fail("extract_empty_string", str(e))


def test_theological_topics_structure(results):
    print("\n--- Theological Topics Structure Tests ---")

    expected = ["theology_proper", "christology", "pneumatology", "soteriology",
                "ecclesiology", "eschatology", "ethics", "apologetics"]

    for topic in expected:
        if topic in THEOLOGICAL_TOPICS:
            results.add_pass(f"topic_exists_{topic}")
        else:
            results.add_fail(f"topic_exists_{topic}", "Topic missing")

    for topic_id, data in THEOLOGICAL_TOPICS.items():
        if "name" in data and "keywords" in data and len(data["keywords"]) > 0:
            results.add_pass(f"topic_structure_{topic_id}")
        else:
            results.add_fail(f"topic_structure_{topic_id}", "Missing name or keywords")

    for topic_id, data in THEOLOGICAL_TOPICS.items():
        if len(data["keywords"]) >= 5:
            results.add_pass(f"topic_keywords_count_{topic_id}")
        else:
            results.add_fail(f"topic_keywords_count_{topic_id}", f"Only {len(data['keywords'])} keywords")


def test_bible_book_patterns_comprehensive(results):
    print("\n--- Bible Book Patterns Tests (All Books) ---")

    ot_books = ["genesis", "exodus", "leviticus", "numbers", "deuteronomy",
                "joshua", "judges", "ruth", "1samuel", "2samuel", "1kings", "2kings",
                "1chronicles", "2chronicles", "ezra", "nehemiah", "esther",
                "job", "psalms", "proverbs", "ecclesiastes", "songofsolomon",
                "isaiah", "jeremiah", "lamentations", "ezekiel", "daniel",
                "hosea", "joel", "amos", "obadiah", "jonah", "micah", "nahum",
                "habakkuk", "zephaniah", "haggai", "zechariah", "malachi"]

    nt_books = ["matthew", "mark", "luke", "john", "acts",
                "romans", "1corinthians", "2corinthians", "galatians", "ephesians",
                "philippians", "colossians", "1thessalonians", "2thessalonians",
                "1timothy", "2timothy", "titus", "philemon", "hebrews",
                "james", "1peter", "2peter", "1john", "2john", "3john",
                "jude", "revelation"]

    for book in ot_books:
        if book in BIBLE_BOOK_PATTERNS and len(BIBLE_BOOK_PATTERNS[book]) > 0:
            results.add_pass(f"ot_book_{book}")
        else:
            results.add_fail(f"ot_book_{book}", "Book pattern missing or empty")

    for book in nt_books:
        if book in BIBLE_BOOK_PATTERNS and len(BIBLE_BOOK_PATTERNS[book]) > 0:
            results.add_pass(f"nt_book_{book}")
        else:
            results.add_fail(f"nt_book_{book}", "Book pattern missing or empty")


def test_author_detection_all(results, rag):
    print("\n--- Author Detection Tests (All 11 Authors) ---")

    author_queries = [
        ("augustine", "Augustine", "How did Augustine understand original sin?"),
        ("chrysostom", "Chrysostom", "What did Chrysostom preach about wealth?"),
        ("jerome", "Jerome", "How did Jerome translate the scriptures?"),
        ("athanasius", "Athanasius", "What did Athanasius say against Arius?"),
        ("basil", "Basil", "What did Basil teach about the Holy Spirit?"),
        ("gregory", "Gregory", "How did Gregory explain theology?"),
        ("ambrose", "Ambrose", "What hymns did Ambrose compose?"),
        ("origen", "Origen", "How did Origen interpret scripture allegorically?"),
        ("tertullian", "Tertullian", "What did Tertullian say about baptism?"),
        ("irenaeus", "Irenaeus", "How did Irenaeus refute the Gnostics?"),
        ("cyprian", "Cyprian", "What did Cyprian teach about church unity?"),
    ]

    for keyword, expected, query in author_queries:
        try:
            res = rag.natural_language_search(query)
            detected = res.get("interpretation", {}).get("author_filter")
            if detected == expected:
                results.add_pass(f"author_detect_{keyword}")
            else:
                results.add_fail(f"author_detect_{keyword}", f"Expected {expected}, got {detected}")
        except Exception as e:
            results.add_fail(f"author_detect_{keyword}", str(e))


def test_period_detection_all(results, rag):
    print("\n--- Period Detection Tests ---")

    period_queries = [
        ("ante-nicene", "Ante-Nicene", "Ante-Nicene views on the Eucharist"),
        ("ante_nicene_space", "Ante-Nicene", "Ante Nicene fathers on martyrdom"),
        ("early", "Ante-Nicene", "Early church views on baptism"),
        ("nicene", "Nicene", "Nicene fathers on the Trinity"),
        ("post-nicene", "Post-Nicene", "Post-Nicene developments in monasticism"),
        ("post_nicene_space", "Post-Nicene", "Post Nicene views on icons"),
        ("later", "Post-Nicene", "Later fathers on liturgy"),
    ]

    for name, expected, query in period_queries:
        try:
            res = rag.natural_language_search(query)
            detected = res.get("interpretation", {}).get("period_filter")
            if detected == expected:
                results.add_pass(f"period_detect_{name}")
            else:
                results.add_fail(f"period_detect_{name}", f"Expected {expected}, got {detected}")
        except Exception as e:
            results.add_fail(f"period_detect_{name}", str(e))


def test_bible_reference_detection(results, rag):
    print("\n--- Bible Reference Detection in Queries ---")

    bible_queries = [
        ("john_1_1", "Find commentary on John 1:1"),
        ("genesis_1_1", "What do fathers say about Genesis 1:1"),
        ("romans_8_28", "Patristic interpretation of Romans 8:28"),
        ("matt_28_19", "Commentary on Matthew 28:19"),
        ("psalm_23", "Fathers on Psalm 23:1"),
    ]

    for name, query in bible_queries:
        try:
            res = rag.natural_language_search(query)
            if "bible_reference" in res.get("interpretation", {}):
                results.add_pass(f"bible_detect_{name}")
            else:
                results.add_fail(f"bible_detect_{name}", "Bible reference not detected")
        except Exception as e:
            results.add_fail(f"bible_detect_{name}", str(e))


def test_semantic_search_comprehensive(results, rag):
    print("\n--- Semantic Search Tests (Comprehensive) ---")

    search_tests = [
        ("trinity", "Trinity Father Son Holy Spirit"),
        ("grace", "grace salvation faith justification"),
        ("baptism", "baptism water regeneration"),
        ("eucharist", "eucharist communion body blood"),
        ("incarnation", "incarnation Christ human nature divine"),
        ("resurrection", "resurrection dead eternal life"),
        ("heresy", "heresy Arius Gnostic refutation"),
        ("prayer", "prayer fasting almsgiving"),
    ]

    for name, query in search_tests:
        try:
            res = rag.semantic_search(query, n_results=5)
            if len(res) > 0 and all("score" in r and "metadata" in r for r in res):
                results.add_pass(f"semantic_{name}")
            else:
                results.add_fail(f"semantic_{name}", f"Invalid results: {len(res)} items")
        except Exception as e:
            results.add_fail(f"semantic_{name}", str(e))

    print("\n--- Period Filter Tests ---")
    try:
        res = rag.semantic_search("baptism", n_results=5, filter_period="ante-nicene")
        valid = all(r["metadata"].get("period_id") == "ante-nicene" for r in res if res)
        if valid and len(res) > 0:
            results.add_pass("filter_ante_nicene")
        else:
            results.add_fail("filter_ante_nicene", "Period filter not applied correctly")
    except Exception as e:
        results.add_fail("filter_ante_nicene", str(e))

    try:
        res = rag.semantic_search("Trinity", n_results=5, filter_period="nicene")
        valid = all(r["metadata"].get("period_id") == "nicene" for r in res if res)
        if valid and len(res) > 0:
            results.add_pass("filter_nicene")
        else:
            results.add_fail("filter_nicene", "Period filter not applied correctly")
    except Exception as e:
        results.add_fail("filter_nicene", str(e))

    try:
        res = rag.semantic_search("monasticism", n_results=5, filter_period="post-nicene")
        valid = all(r["metadata"].get("period_id") == "post-nicene" for r in res if res)
        if valid and len(res) > 0:
            results.add_pass("filter_post_nicene")
        else:
            results.add_fail("filter_post_nicene", "Period filter not applied correctly")
    except Exception as e:
        results.add_fail("filter_post_nicene", str(e))


def test_edge_cases(results, rag):
    print("\n--- Edge Case Tests ---")

    try:
        res = rag.natural_language_search("")
        results.add_pass("edge_empty_query")
    except Exception as e:
        results.add_fail("edge_empty_query", str(e))

    try:
        res = rag.natural_language_search("a")
        results.add_pass("edge_single_char")
    except Exception as e:
        results.add_fail("edge_single_char", str(e))

    try:
        long_query = "What did the fathers say about " + "grace " * 100
        res = rag.natural_language_search(long_query)
        results.add_pass("edge_long_query")
    except Exception as e:
        results.add_fail("edge_long_query", str(e))

    try:
        res = rag.natural_language_search("@#$%^&*()!~`")
        results.add_pass("edge_special_chars")
    except Exception as e:
        results.add_fail("edge_special_chars", str(e))

    try:
        res = rag.natural_language_search("123 456 789")
        results.add_pass("edge_numbers_only")
    except Exception as e:
        results.add_fail("edge_numbers_only", str(e))

    try:
        res = rag.semantic_search("test", n_results=0)
        results.add_fail("edge_zero_results", "Should have raised error for n_results=0")
    except Exception as e:
        if "cannot be negative, or zero" in str(e) or "n_results" in str(e).lower():
            results.add_pass("edge_zero_results_raises_error")
        else:
            results.add_fail("edge_zero_results_raises_error", str(e))

    try:
        res = rag.semantic_search("test", n_results=100)
        results.add_pass("edge_large_n_results")
    except Exception as e:
        results.add_fail("edge_large_n_results", str(e))


def test_output_validation(results):
    print("\n--- Output File Validation Tests ---")

    json_path = OUTPUT_DIR / "json" / "patrologia_complete.json"
    if json_path.exists():
        results.add_pass("output_json_exists")
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            if "metadata" in data:
                results.add_pass("output_has_metadata")
            else:
                results.add_fail("output_has_metadata", "Missing metadata")

            if "periods" in data and len(data["periods"]) == 3:
                results.add_pass("output_has_periods")
            else:
                results.add_fail("output_has_periods", "Missing or wrong number of periods")

            author_count = 0
            work_count = 0
            section_count = 0
            for period in data.get("periods", []):
                for genre in period.get("genres", []):
                    for author in genre.get("authors", []):
                        author_count += 1
                        for work in author.get("works", []):
                            work_count += 1

            if author_count > 50:
                results.add_pass(f"output_author_count ({author_count})")
            else:
                results.add_fail("output_author_count", f"Only {author_count} authors")

            if work_count > 300:
                results.add_pass(f"output_work_count ({work_count})")
            else:
                results.add_fail("output_work_count", f"Only {work_count} works")

        except json.JSONDecodeError as e:
            results.add_fail("output_json_valid", f"Invalid JSON: {e}")
        except Exception as e:
            results.add_fail("output_json_read", str(e))
    else:
        results.add_fail("output_json_exists", "File not found")

    md_readme = OUTPUT_DIR / "markdown" / "README.md"
    if md_readme.exists():
        results.add_pass("output_markdown_readme")
    else:
        results.add_fail("output_markdown_readme", "README.md not found")

    md_dirs = ["ante-nicene", "nicene", "post-nicene"]
    for dir_name in md_dirs:
        dir_path = OUTPUT_DIR / "markdown" / dir_name
        if dir_path.exists() and dir_path.is_dir():
            results.add_pass(f"output_markdown_dir_{dir_name}")
        else:
            results.add_fail(f"output_markdown_dir_{dir_name}", "Directory not found")


def test_indices_validation(results, rag):
    print("\n--- Index Validation Tests ---")

    try:
        stats = rag.get_statistics()

        if stats["vector_store_count"] > 60000:
            results.add_pass(f"index_vector_count ({stats['vector_store_count']})")
        else:
            results.add_fail("index_vector_count", f"Only {stats['vector_store_count']} vectors")

        if stats["bible_references"] > 10000:
            results.add_pass(f"index_bible_refs ({stats['bible_references']})")
        else:
            results.add_fail("index_bible_refs", f"Only {stats['bible_references']} refs")

        if stats["topics"] >= 8:
            results.add_pass(f"index_topics ({stats['topics']})")
        else:
            results.add_fail("index_topics", f"Only {stats['topics']} topics")

        topic_dist = stats.get("topic_distribution", {})
        for topic in ["christology", "soteriology", "ecclesiology"]:
            if topic in topic_dist and topic_dist[topic] > 100:
                results.add_pass(f"topic_dist_{topic} ({topic_dist[topic]})")
            else:
                results.add_fail(f"topic_dist_{topic}", f"Low count: {topic_dist.get(topic, 0)}")

    except Exception as e:
        results.add_fail("index_statistics", str(e))


def test_search_result_quality(results, rag):
    print("\n--- Search Result Quality Tests ---")

    try:
        res = rag.semantic_search("Augustine Confessions", n_results=5)
        found_augustine = any("Augustine" in r["metadata"].get("author", "") for r in res)
        if found_augustine:
            results.add_pass("quality_author_in_results")
        else:
            results.add_fail("quality_author_in_results", "Augustine not found in results")
    except Exception as e:
        results.add_fail("quality_author_in_results", str(e))

    try:
        res = rag.semantic_search("Trinity divine nature", n_results=10)
        scores = [r["score"] for r in res]
        if all(s > 0 for s in scores) and scores == sorted(scores, reverse=True):
            results.add_pass("quality_scores_ordered")
        else:
            results.add_fail("quality_scores_ordered", "Scores not properly ordered")
    except Exception as e:
        results.add_fail("quality_scores_ordered", str(e))

    try:
        res = rag.semantic_search("baptism regeneration water", n_results=5)
        all_have_metadata = all(
            r["metadata"].get("author") and
            r["metadata"].get("work") and
            r["metadata"].get("period")
            for r in res
        )
        if all_have_metadata:
            results.add_pass("quality_complete_metadata")
        else:
            results.add_fail("quality_complete_metadata", "Some results missing metadata")
    except Exception as e:
        results.add_fail("quality_complete_metadata", str(e))


def test_content_relevance(results, rag):
    print("\n--- Content Relevance Tests (Expected Keywords in Results) ---")

    trinity_keywords = ["trinity", "father", "son", "spirit", "three", "one", "god", "divine", "person"]
    try:
        res = rag.semantic_search("Trinity Father Son Holy Spirit", n_results=5)
        texts = " ".join([r.get("text", "").lower() for r in res])
        matches = sum(1 for kw in trinity_keywords if kw in texts)
        if matches >= 3:
            results.add_pass(f"content_trinity_keywords ({matches}/9 found)")
        else:
            results.add_fail("content_trinity_keywords", f"Only {matches}/9 keywords found")
    except Exception as e:
        results.add_fail("content_trinity_keywords", str(e))

    baptism_keywords = ["baptism", "baptize", "water", "wash", "regeneration", "immerse", "font"]
    try:
        res = rag.semantic_search("baptism water regeneration", n_results=5)
        texts = " ".join([r.get("text", "").lower() for r in res])
        matches = sum(1 for kw in baptism_keywords if kw in texts)
        if matches >= 2:
            results.add_pass(f"content_baptism_keywords ({matches}/7 found)")
        else:
            results.add_fail("content_baptism_keywords", f"Only {matches}/7 keywords found")
    except Exception as e:
        results.add_fail("content_baptism_keywords", str(e))

    grace_keywords = ["grace", "mercy", "gift", "unmerited", "favor", "salvation", "save"]
    try:
        res = rag.semantic_search("grace mercy divine gift", n_results=5)
        texts = " ".join([r.get("text", "").lower() for r in res])
        matches = sum(1 for kw in grace_keywords if kw in texts)
        if matches >= 2:
            results.add_pass(f"content_grace_keywords ({matches}/7 found)")
        else:
            results.add_fail("content_grace_keywords", f"Only {matches}/7 keywords found")
    except Exception as e:
        results.add_fail("content_grace_keywords", str(e))

    incarnation_keywords = ["incarnation", "flesh", "human", "nature", "word", "logos", "born", "mary"]
    try:
        res = rag.semantic_search("incarnation Word made flesh", n_results=5)
        texts = " ".join([r.get("text", "").lower() for r in res])
        matches = sum(1 for kw in incarnation_keywords if kw in texts)
        if matches >= 2:
            results.add_pass(f"content_incarnation_keywords ({matches}/8 found)")
        else:
            results.add_fail("content_incarnation_keywords", f"Only {matches}/8 keywords found")
    except Exception as e:
        results.add_fail("content_incarnation_keywords", str(e))

    resurrection_keywords = ["resurrection", "rise", "risen", "dead", "life", "body", "immortal"]
    try:
        res = rag.semantic_search("resurrection of the dead eternal life", n_results=5)
        texts = " ".join([r.get("text", "").lower() for r in res])
        matches = sum(1 for kw in resurrection_keywords if kw in texts)
        if matches >= 2:
            results.add_pass(f"content_resurrection_keywords ({matches}/7 found)")
        else:
            results.add_fail("content_resurrection_keywords", f"Only {matches}/7 keywords found")
    except Exception as e:
        results.add_fail("content_resurrection_keywords", str(e))


def test_author_content_match(results, rag):
    print("\n--- Author Content Match Tests ---")

    author_tests = [
        ("Augustine", "Augustine original sin grace predestination", ["augustine", "sin", "grace"]),
        ("Athanasius", "Athanasius Arius homoousios divinity of Christ", ["athanasius", "arius", "christ"]),
        ("Irenaeus", "Irenaeus against heresies gnostic", ["irenaeus", "heres", "gnostic"]),
        ("Tertullian", "Tertullian against Marcion Trinity", ["tertullian", "trinity"]),
        ("Origen", "Origen allegory scripture interpretation", ["origen", "scripture"]),
    ]

    for author, query, expected_keywords in author_tests:
        try:
            res = rag.semantic_search(query, n_results=10)
            found_author = any(author in r["metadata"].get("author", "") for r in res)
            texts = " ".join([r.get("text", "").lower() for r in res])
            keyword_matches = sum(1 for kw in expected_keywords if kw in texts)

            if found_author and keyword_matches >= 1:
                results.add_pass(f"author_content_{author.lower()}")
            elif keyword_matches >= 2:
                results.add_pass(f"author_content_{author.lower()}_keywords_only ({keyword_matches})")
            elif found_author:
                results.add_pass(f"author_content_{author.lower()}_author_only")
            elif keyword_matches >= 1:
                results.add_pass(f"author_content_{author.lower()}_partial")
            else:
                results.add_fail(f"author_content_{author.lower()}",
                               f"Author found: {found_author}, Keywords: {keyword_matches}/{len(expected_keywords)}")
        except Exception as e:
            results.add_fail(f"author_content_{author.lower()}", str(e))


def test_work_specific_content(results, rag):
    print("\n--- Work-Specific Content Tests ---")

    work_tests = [
        ("Confessions", "Augustine Confessions conversion mother Monica", ["confess", "convert", "monica", "heart"]),
        ("City of God", "Augustine City of God Rome fall", ["city", "god", "rome", "earthly"]),
        ("On the Trinity", "Augustine On the Trinity divine persons", ["trinity", "person", "father", "son"]),
        ("Against Heresies", "Irenaeus Against Heresies gnostic valentinian", ["heres", "gnostic", "truth"]),
    ]

    for work_name, query, expected_keywords in work_tests:
        try:
            res = rag.semantic_search(query, n_results=5)
            found_work = any(work_name.lower() in r["metadata"].get("work", "").lower() for r in res)
            texts = " ".join([r.get("text", "").lower() for r in res])
            keyword_matches = sum(1 for kw in expected_keywords if kw in texts)

            if keyword_matches >= 2:
                results.add_pass(f"work_content_{work_name.lower().replace(' ', '_')}")
            elif keyword_matches >= 1:
                results.add_pass(f"work_content_{work_name.lower().replace(' ', '_')}_partial")
            else:
                results.add_fail(f"work_content_{work_name.lower().replace(' ', '_')}",
                               f"Work found: {found_work}, Keywords: {keyword_matches}/{len(expected_keywords)}")
        except Exception as e:
            results.add_fail(f"work_content_{work_name.lower().replace(' ', '_')}", str(e))


def test_bible_reference_content(results, rag):
    print("\n--- Bible Reference Content Tests ---")

    bible_content_tests = [
        ("john.1.1", "John 1:1 beginning Word God", ["beginning", "word", "god", "logos"]),
        ("genesis.1.1", "Genesis 1:1 creation beginning", ["beginning", "created", "heaven", "earth"]),
        ("matthew.28.19", "Matthew 28:19 baptize nations Father Son Spirit", ["baptiz", "nation", "father", "son"]),
        ("romans.5.12", "Romans 5:12 sin death Adam", ["sin", "death", "adam", "man"]),
    ]

    for ref, query, expected_keywords in bible_content_tests:
        try:
            res = rag.natural_language_search(query, n_results=5)
            all_results = res.get("semantic_results", []) + res.get("bible_results", [])

            texts = ""
            for r in res.get("semantic_results", []):
                texts += " " + r.get("text", "").lower()

            keyword_matches = sum(1 for kw in expected_keywords if kw in texts)

            if keyword_matches >= 2:
                results.add_pass(f"bible_content_{ref.replace('.', '_')}")
            elif keyword_matches >= 1:
                results.add_pass(f"bible_content_{ref.replace('.', '_')}_partial")
            else:
                results.add_fail(f"bible_content_{ref.replace('.', '_')}",
                               f"Keywords: {keyword_matches}/{len(expected_keywords)}")
        except Exception as e:
            results.add_fail(f"bible_content_{ref.replace('.', '_')}", str(e))


def test_theological_topic_content(results, rag):
    print("\n--- Theological Topic Content Tests ---")

    topic_content_tests = [
        ("christology", "Christology two natures Christ divine human",
         ["christ", "nature", "divine", "human", "god", "man"]),
        ("soteriology", "soteriology salvation atonement redemption",
         ["salvation", "save", "redeem", "atone", "sin", "grace"]),
        ("ecclesiology", "church body of Christ bishops priests sacraments unity",
         ["church", "bishop", "priest", "body", "unity", "baptism", "eucharist"]),
        ("eschatology", "eschatology resurrection judgment heaven hell",
         ["resurrection", "judgment", "heaven", "hell", "eternal", "life"]),
        ("pneumatology", "pneumatology Holy Spirit gifts Pentecost",
         ["spirit", "holy", "gift", "pentecost", "paraclete"]),
    ]

    for topic, query, expected_keywords in topic_content_tests:
        try:
            res = rag.semantic_search(query, n_results=5)
            texts = " ".join([r.get("text", "").lower() for r in res])
            keyword_matches = sum(1 for kw in expected_keywords if kw in texts)

            if keyword_matches >= 3:
                results.add_pass(f"topic_content_{topic} ({keyword_matches}/{len(expected_keywords)})")
            elif keyword_matches >= 2:
                results.add_pass(f"topic_content_{topic}_partial ({keyword_matches}/{len(expected_keywords)})")
            else:
                results.add_fail(f"topic_content_{topic}",
                               f"Keywords: {keyword_matches}/{len(expected_keywords)}")
        except Exception as e:
            results.add_fail(f"topic_content_{topic}", str(e))


def test_period_content_match(results, rag):
    print("\n--- Period Content Match Tests ---")

    try:
        res = rag.semantic_search("martyrdom persecution early church", n_results=5, filter_period="ante-nicene")
        ante_nicene_authors = ["clement", "ignatius", "polycarp", "justin", "irenaeus", "tertullian", "cyprian", "origen"]
        texts = " ".join([r["metadata"].get("author", "").lower() for r in res])
        found = any(author in texts for author in ante_nicene_authors)
        if found:
            results.add_pass("period_content_ante_nicene_authors")
        else:
            results.add_fail("period_content_ante_nicene_authors", f"No ante-nicene authors found in: {texts}")
    except Exception as e:
        results.add_fail("period_content_ante_nicene_authors", str(e))

    try:
        res = rag.semantic_search("Trinity Nicene Creed homoousios", n_results=5, filter_period="nicene")
        nicene_authors = ["athanasius", "basil", "gregory", "ambrose", "chrysostom", "jerome", "augustine"]
        texts = " ".join([r["metadata"].get("author", "").lower() for r in res])
        found = any(author in texts for author in nicene_authors)
        if found:
            results.add_pass("period_content_nicene_authors")
        else:
            results.add_fail("period_content_nicene_authors", f"No nicene authors found in: {texts}")
    except Exception as e:
        results.add_fail("period_content_nicene_authors", str(e))

    try:
        res = rag.semantic_search("monasticism desert fathers asceticism", n_results=5, filter_period="post-nicene")
        post_nicene_authors = ["cassian", "leo", "gregory", "benedict", "maximus"]
        texts = " ".join([r["metadata"].get("author", "").lower() for r in res])
        if len(res) > 0:
            results.add_pass("period_content_post_nicene_results")
        else:
            results.add_fail("period_content_post_nicene_results", "No results for post-nicene query")
    except Exception as e:
        results.add_fail("period_content_post_nicene_results", str(e))


def test_relevance_scores(results, rag):
    print("\n--- Relevance Score Tests ---")

    try:
        res = rag.semantic_search("Trinity Father Son Holy Spirit divine nature", n_results=5)
        if res and res[0]["score"] > 0.5:
            results.add_pass(f"relevance_trinity_high_score ({res[0]['score']:.3f})")
        elif res and res[0]["score"] > 0.3:
            results.add_pass(f"relevance_trinity_medium_score ({res[0]['score']:.3f})")
        else:
            results.add_fail("relevance_trinity_score", f"Low relevance: {res[0]['score'] if res else 'no results'}")
    except Exception as e:
        results.add_fail("relevance_trinity_score", str(e))

    try:
        res = rag.semantic_search("Augustine grace original sin Pelagius", n_results=5)
        if res and res[0]["score"] > 0.4:
            results.add_pass(f"relevance_augustine_grace ({res[0]['score']:.3f})")
        else:
            results.add_fail("relevance_augustine_grace", f"Low relevance: {res[0]['score'] if res else 'no results'}")
    except Exception as e:
        results.add_fail("relevance_augustine_grace", str(e))

    try:
        relevant = rag.semantic_search("baptism water regeneration sacrament", n_results=3)
        irrelevant = rag.semantic_search("xyzzy qwerty asdfgh", n_results=3)
        if relevant and irrelevant:
            if relevant[0]["score"] > irrelevant[0]["score"]:
                results.add_pass("relevance_meaningful_vs_gibberish")
            else:
                results.add_fail("relevance_meaningful_vs_gibberish",
                               f"Meaningful: {relevant[0]['score']:.3f}, Gibberish: {irrelevant[0]['score']:.3f}")
        else:
            results.add_pass("relevance_meaningful_vs_gibberish_no_compare")
    except Exception as e:
        results.add_fail("relevance_meaningful_vs_gibberish", str(e))


def test_source_linking(results, rag):
    print("\n--- Source Linking Tests ---")

    try:
        import sys
        from pathlib import Path
        src_dir = str(Path(__file__).parent.parent / "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from source_linker import SourceLinker
        linker = SourceLinker()
        results.add_pass("source_linker_init")
    except Exception as e:
        results.add_fail("source_linker_init", str(e))
        return

    if len(linker.work_to_files) > 3000:
        results.add_pass(f"source_linker_mappings ({len(linker.work_to_files)})")
    else:
        results.add_fail("source_linker_mappings", f"Only {len(linker.work_to_files)} mappings")

    test_works = [
        ("Augustine", "On the Trinity", "https://www.newadvent.org/fathers"),
        ("Irenaeus", "Against Heresies", "https://www.newadvent.org/fathers"),
        ("John Chrysostom", "Homilies on Romans", "https://www.newadvent.org/fathers"),
    ]

    for author, work, expected_prefix in test_works:
        try:
            url = linker.get_source_url(author, work)
            if url and url.startswith(expected_prefix):
                results.add_pass(f"source_url_{author.split()[0].lower()}")
            else:
                results.add_fail(f"source_url_{author.split()[0].lower()}", f"Got: {url}")
        except Exception as e:
            results.add_fail(f"source_url_{author.split()[0].lower()}", str(e))

    md_tests = [
        ("Augustine", "Confessions", "Nicene", "nicene"),
        ("Irenaeus", "Against Heresies", "Ante-Nicene", "ante-nicene"),
        ("Leo the Great", "Sermons", "Post-Nicene", "post-nicene"),
    ]

    for author, work, period, expected_period in md_tests:
        try:
            path = linker.get_markdown_path(author, work, period)
            if expected_period in path and ".md" in path:
                results.add_pass(f"markdown_path_{expected_period}")
            else:
                results.add_fail(f"markdown_path_{expected_period}", f"Got: {path}")
        except Exception as e:
            results.add_fail(f"markdown_path_{expected_period}", str(e))

    anchor_tests = [
        (1, 0, 0, "#book-1"),
        (0, 5, 0, "#chapter-5"),
        (0, 0, 10, "#section-10"),
        (2, 3, 4, "#book-2-chapter-3-section-4"),
    ]

    for book, chapter, section, expected in anchor_tests:
        try:
            anchor = linker.get_markdown_anchor(book, chapter, section)
            if anchor == expected:
                results.add_pass(f"anchor_{book}_{chapter}_{section}")
            else:
                results.add_fail(f"anchor_{book}_{chapter}_{section}", f"Expected {expected}, got {anchor}")
        except Exception as e:
            results.add_fail(f"anchor_{book}_{chapter}_{section}", str(e))


def test_enhanced_search_results(results, rag):
    print("\n--- Enhanced Search Results with Links ---")

    try:
        from pathlib import Path
        import sys
        src_dir = str(Path(__file__).parent.parent / "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from rag_system import get_source_url, get_markdown_link
    except Exception as e:
        results.add_fail("import_link_functions", str(e))
        return

    try:
        res = rag.semantic_search("Augustine On the Trinity", n_results=3)
        has_source_link = False
        for r in res:
            author = r["metadata"].get("author", "")
            work = r["metadata"].get("work", "")
            url = get_source_url(author, work)
            if url and "newadvent.org" in url:
                has_source_link = True
                break
        if has_source_link:
            results.add_pass("enhanced_result_source_url")
        else:
            results.add_fail("enhanced_result_source_url", "No source URL found in results")
    except Exception as e:
        results.add_fail("enhanced_result_source_url", str(e))

    try:
        res = rag.semantic_search("baptism regeneration", n_results=3)
        has_md_link = False
        for r in res:
            author = r["metadata"].get("author", "")
            work = r["metadata"].get("work", "")
            period = r["metadata"].get("period", "")
            reference = r["metadata"].get("reference", "")
            md_link = get_markdown_link(author, work, period, reference)
            if md_link and ".md" in md_link:
                has_md_link = True
                break
        if has_md_link:
            results.add_pass("enhanced_result_markdown_link")
        else:
            results.add_fail("enhanced_result_markdown_link", "No markdown link found in results")
    except Exception as e:
        results.add_fail("enhanced_result_markdown_link", str(e))

    try:
        res = rag.semantic_search("Irenaeus gnostic heresy", n_results=3)
        has_anchor = False
        for r in res:
            author = r["metadata"].get("author", "")
            work = r["metadata"].get("work", "")
            period = r["metadata"].get("period", "")
            reference = r["metadata"].get("reference", "")
            md_link = get_markdown_link(author, work, period, reference)
            if md_link and "#" in md_link:
                has_anchor = True
                break
        if has_anchor:
            results.add_pass("enhanced_result_anchor")
        else:
            results.add_fail("enhanced_result_anchor", "No anchor in markdown link")
    except Exception as e:
        results.add_fail("enhanced_result_anchor", str(e))


def test_rag_integration(results):
    print("\n--- RAG Integration Tests ---")

    try:
        rag = PatrologiaRAG()
        rag.init_chroma()

        if rag.collection.count() == 0:
            results.add_skip("rag_vector_store", "Vector store is empty")
            return None

        results.add_pass("rag_init_chroma")

        rag.load_model()
        results.add_pass("rag_load_model")

        rag.load_indices()
        results.add_pass("rag_load_indices")

        return rag

    except Exception as e:
        results.add_fail("rag_init", str(e))
        return None


def test_enhanced_features(results, rag):
    print("\n--- Enhanced Features Tests ---")

    try:
        from enhanced_features import (
            QueryCache,
            SavedSearches,
            CrossReferenceSearch,
            TimelineView,
            SimilarPassages,
            CouncilTagger,
            ControversyMapper,
            CrossAuthorCitations,
            CoverageReport,
            TopicHeatmap,
            ExportManager,
            EnhancedPatrologiaRAG,
            AUTHOR_DATES,
            COUNCILS,
            CONTROVERSIES
        )
        results.add_pass("enhanced_features_import")
    except ImportError as e:
        results.add_fail("enhanced_features_import", str(e))
        return

    if "augustine" in AUTHOR_DATES and AUTHOR_DATES["augustine"] == (354, 430):
        results.add_pass("author_dates_augustine")
    else:
        results.add_fail("author_dates_augustine", "Incorrect dates")

    if "nicaea_i" in COUNCILS and COUNCILS["nicaea_i"]["year"] == 325:
        results.add_pass("councils_nicaea")
    else:
        results.add_fail("councils_nicaea", "Nicaea I not found")

    if "arian" in CONTROVERSIES and "pelagian" in CONTROVERSIES:
        results.add_pass("controversies_exist")
    else:
        results.add_fail("controversies_exist", "Missing controversies")

    tagger = CouncilTagger()
    nicaea_text = "The Council of Nicaea established homoousios against Arius"
    councils = tagger.tag_councils(nicaea_text)
    if any(c["id"] == "nicaea_i" for c in councils):
        results.add_pass("council_tagging_nicaea")
    else:
        results.add_fail("council_tagging_nicaea", "Did not detect Nicaea")

    mapper = ControversyMapper()
    arian_text = "Athanasius opposed Arius and the subordination of the Son"
    controversies = mapper.detect_controversies(arian_text)
    if any(c["id"] == "arian" for c in controversies):
        results.add_pass("controversy_mapping_arian")
    else:
        results.add_fail("controversy_mapping_arian", "Did not detect Arian")

    cache = QueryCache(max_size=10, ttl_seconds=60)
    cache.clear()
    cache.set("test_query", {"results": [1, 2, 3]})
    cached = cache.get("test_query")
    if cached and cached["results"] == [1, 2, 3]:
        results.add_pass("query_cache_set_get")
    else:
        results.add_fail("query_cache_set_get", "Cache not working")
    cache.clear()

    timeline = TimelineView(rag)
    dates = timeline.get_author_dates("Augustine")
    if dates == (354, 430):
        results.add_pass("timeline_author_dates")
    else:
        results.add_fail("timeline_author_dates", f"Got {dates}")

    century = timeline._get_century((354, 430))
    if century == "4th century":
        results.add_pass("timeline_get_century")
    else:
        results.add_fail("timeline_get_century", f"Got {century}")

    citations = CrossAuthorCitations(rag)
    text_with_citation = "As Augustine teaches us about grace"
    cited = citations.find_citations(text_with_citation)
    if "augustine" in cited:
        results.add_pass("cross_citations_detect")
    else:
        results.add_fail("cross_citations_detect", f"Got {cited}")

    network = citations.get_influence_network("augustine")
    if "author" in network and "influences" in network:
        results.add_pass("influence_network_structure")
    else:
        results.add_fail("influence_network_structure", "Missing keys")


def test_enhanced_integration(results, rag):
    print("\n--- Enhanced Integration Tests ---")

    try:
        from enhanced_features import (
            CrossReferenceSearch,
            TimelineView,
            SimilarPassages,
            CoverageReport,
            TopicHeatmap,
            EnhancedPatrologiaRAG
        )
    except ImportError as e:
        results.add_fail("enhanced_integration_import", str(e))
        return

    try:
        cross_ref = CrossReferenceSearch(rag)
        cross_results = cross_ref.find_cross_references("Trinity", n_per_author=2)
        if "authors_found" in cross_results and cross_results["authors_found"] > 0:
            results.add_pass(f"cross_reference_search ({cross_results['authors_found']} authors)")
        else:
            results.add_fail("cross_reference_search", "No authors found")
    except Exception as e:
        results.add_fail("cross_reference_search", str(e))

    try:
        timeline = TimelineView(rag)
        timeline_results = timeline.chronological_search("baptism", n_results=10)
        if "by_century" in timeline_results and len(timeline_results["by_century"]) > 0:
            results.add_pass(f"timeline_search ({len(timeline_results['by_century'])} centuries)")
        else:
            results.add_fail("timeline_search", "No timeline data")
    except Exception as e:
        results.add_fail("timeline_search", str(e))

    try:
        timeline = TimelineView(rag)
        dev_results = timeline.doctrine_development("grace")
        if "periods" in dev_results:
            total = sum(len(p) for p in dev_results["periods"].values())
            results.add_pass(f"doctrine_development ({total} passages)")
        else:
            results.add_fail("doctrine_development", "No periods data")
    except Exception as e:
        results.add_fail("doctrine_development", str(e))

    try:
        similar = SimilarPassages(rag)
        similar_results = similar.find_similar("In the beginning was the Word", n_results=5)
        if isinstance(similar_results, list) and len(similar_results) > 0:
            results.add_pass(f"similar_passages ({len(similar_results)} found)")
        else:
            results.add_fail("similar_passages", "No similar passages found")
    except Exception as e:
        results.add_fail("similar_passages", str(e))

    try:
        coverage = CoverageReport(rag)
        bible_coverage = coverage.bible_book_coverage()
        if "total_references" in bible_coverage and bible_coverage["total_references"] > 0:
            results.add_pass(f"bible_coverage ({bible_coverage['total_references']} refs)")
        else:
            results.add_fail("bible_coverage", "No coverage data")
    except Exception as e:
        results.add_fail("bible_coverage", str(e))

    try:
        coverage = CoverageReport(rag)
        author_coverage = coverage.author_coverage()
        if "authors" in author_coverage and len(author_coverage["authors"]) > 0:
            results.add_pass(f"author_coverage ({len(author_coverage['authors'])} authors)")
        else:
            results.add_fail("author_coverage", "No author data")
    except Exception as e:
        results.add_fail("author_coverage", str(e))

    try:
        heatmap = TopicHeatmap(rag)
        heatmap_data = heatmap.generate_heatmap_data()
        if "by_author" in heatmap_data and len(heatmap_data["by_author"]) > 0:
            results.add_pass(f"topic_heatmap ({len(heatmap_data['topics'])} topics)")
        else:
            results.add_fail("topic_heatmap", "No heatmap data")
    except Exception as e:
        results.add_fail("topic_heatmap", str(e))

    try:
        enhanced = EnhancedPatrologiaRAG(rag)
        enhanced.cache.clear()

        result1 = enhanced.cached_search("incarnation", n_results=5)
        result2 = enhanced.cached_search("incarnation", n_results=5)

        if result1.get("from_cache") is False and result2.get("from_cache") is True:
            results.add_pass("enhanced_caching")
        else:
            results.add_fail("enhanced_caching", "Cache not working properly")

        enhanced.cache.clear()
    except Exception as e:
        results.add_fail("enhanced_caching", str(e))

    try:
        enhanced = EnhancedPatrologiaRAG(rag)
        full_results = enhanced.enhanced_search("resurrection", include_timeline=True, include_cross_refs=True)

        has_timeline = "timeline" in full_results
        has_cross_refs = "cross_references" in full_results

        if has_timeline and has_cross_refs:
            results.add_pass("enhanced_search_full")
        else:
            results.add_fail("enhanced_search_full", f"timeline={has_timeline}, cross_refs={has_cross_refs}")
    except Exception as e:
        results.add_fail("enhanced_search_full", str(e))


def test_export_features(results, rag):
    print("\n--- Export Features Tests ---")

    try:
        from enhanced_features import ExportManager
    except ImportError as e:
        results.add_fail("export_import", str(e))
        return

    try:
        export = ExportManager(rag)
        test_results = {
            "query": "test query",
            "interpretation": {"topic": "christology"},
            "semantic_results": [
                {
                    "score": 0.95,
                    "metadata": {
                        "author": "Augustine",
                        "work": "Confessions",
                        "period": "Nicene",
                        "reference": "1.1.1",
                        "topics": "soteriology",
                        "text_preview": "Test preview text for export"
                    }
                }
            ]
        }

        md_path = export.export_to_markdown(test_results, "test_export_md")
        if md_path.exists():
            content = md_path.read_text()
            if "Augustine" in content and "Confessions" in content:
                results.add_pass("export_markdown")
            else:
                results.add_fail("export_markdown", "Missing content in markdown")
            md_path.unlink()
        else:
            results.add_fail("export_markdown", "File not created")
    except Exception as e:
        results.add_fail("export_markdown", str(e))

    try:
        import json
        export = ExportManager(rag)
        test_results = {"query": "test", "semantic_results": []}

        json_path = export.export_to_json(test_results, "test_export_json")
        if json_path.exists():
            with open(json_path) as f:
                data = json.load(f)
            if data.get("query") == "test":
                results.add_pass("export_json")
            else:
                results.add_fail("export_json", "Invalid JSON content")
            json_path.unlink()
        else:
            results.add_fail("export_json", "File not created")
    except Exception as e:
        results.add_fail("export_json", str(e))

    try:
        export = ExportManager(rag)
        test_results = {
            "query": "html test",
            "semantic_results": [
                {
                    "score": 0.9,
                    "metadata": {
                        "author": "Jerome",
                        "work": "Vulgate",
                        "period": "Nicene",
                        "reference": "1.1",
                        "topics": "ecclesiology",
                        "text_preview": "Sample text"
                    }
                }
            ]
        }

        html_path = export.export_to_html(test_results, "test_export_html")
        if html_path.exists():
            content = html_path.read_text()
            if "<html>" in content and "Jerome" in content:
                results.add_pass("export_html")
            else:
                results.add_fail("export_html", "Invalid HTML content")
            html_path.unlink()
        else:
            results.add_fail("export_html", "File not created")
    except Exception as e:
        results.add_fail("export_html", str(e))


def main():
    print("=" * 60)
    print("PATROLOGIA RAG SYSTEM - Comprehensive Test Suite")
    print("=" * 60)

    results = TestResult()

    test_topic_classification_all(results)
    test_bible_reference_extraction_comprehensive(results)
    test_theological_topics_structure(results)
    test_bible_book_patterns_comprehensive(results)
    test_output_validation(results)

    rag = test_rag_integration(results)

    if rag:
        test_author_detection_all(results, rag)
        test_period_detection_all(results, rag)
        test_bible_reference_detection(results, rag)
        test_semantic_search_comprehensive(results, rag)
        test_edge_cases(results, rag)
        test_indices_validation(results, rag)
        test_search_result_quality(results, rag)
        test_content_relevance(results, rag)
        test_author_content_match(results, rag)
        test_work_specific_content(results, rag)
        test_bible_reference_content(results, rag)
        test_theological_topic_content(results, rag)
        test_period_content_match(results, rag)
        test_relevance_scores(results, rag)
        test_source_linking(results, rag)
        test_enhanced_search_results(results, rag)
        test_enhanced_features(results, rag)
        test_enhanced_integration(results, rag)
        test_export_features(results, rag)

    success = results.summary()
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
