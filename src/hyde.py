#!/usr/bin/env python3
import os
from typing import List, Optional, Dict, Any, Callable
from dataclasses import dataclass
import re

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


@dataclass
class HyDEResult:
    original_query: str
    hypothetical_document: str
    method: str
    concepts_detected: List[str]


THEOLOGICAL_TEMPLATES: Dict[str, str] = {
    "christology": """The Church Father writes about the nature of Christ: "{query}"
In this passage, the author discusses the divine and human natures of our Lord Jesus Christ,
explaining how the Word became flesh and dwelt among us. The mystery of the Incarnation
reveals that Christ is truly God and truly man, united in one person.""",

    "soteriology": """Concerning salvation, the Father teaches: "{query}"
This text explains how mankind is saved through the grace of God. Through faith in Christ
and the working of divine grace, the believer is justified and sanctified. The author
emphasizes that salvation comes not from human works but from God's merciful gift.""",

    "trinity": """On the doctrine of the Trinity, the Father writes: "{query}"
The teaching here concerns the one God who exists eternally as three persons: Father,
Son, and Holy Spirit. Though distinct in their relations, they share one divine essence
and are coequal in glory and majesty.""",

    "ecclesiology": """Regarding the Church, the author states: "{query}"
This passage discusses the nature and structure of the holy Church, the Body of Christ.
The Father explains the role of bishops, priests, and deacons, and the importance of
unity in faith and communion with the apostolic tradition.""",

    "eschatology": """Concerning the last things, the Father teaches: "{query}"
Here the author writes about the resurrection of the dead, the final judgment, and
eternal life. The faithful are encouraged to prepare for the coming of the Lord and
to live in hope of the life of the world to come.""",

    "pneumatology": """On the Holy Spirit, the Father explains: "{query}"
This teaching concerns the third person of the Trinity, the Holy Spirit, who proceeds
from the Father. The Spirit sanctifies believers, distributes gifts to the Church,
and guides the faithful into all truth.""",

    "anthropology": """Concerning human nature, the author writes: "{query}"
The Father here discusses the creation of mankind in the image and likeness of God,
the fall through sin, and the need for divine redemption. The soul's journey toward
God and the restoration of the divine image are central themes.""",

    "general": """The Church Father writes: "{query}"
In this theological text, the author addresses important matters of Christian doctrine
and practice. Drawing from Scripture and apostolic tradition, the Father provides
guidance for the faithful and defends the orthodox teaching of the Church.""",
}


class HyDEGenerator:
    def __init__(
        self,
        use_llm: bool = False,
        llm_model: str = "gpt-3.5-turbo",
        custom_generator: Optional[Callable[[str], str]] = None
    ):
        self.use_llm = use_llm and OPENAI_AVAILABLE and os.getenv("OPENAI_API_KEY")
        self.llm_model = llm_model
        self.custom_generator = custom_generator

        self.concept_patterns = {
            "christology": re.compile(r"\b(christ|jesus|incarnation|nature|divine|human|logos|son of god)\b", re.I),
            "soteriology": re.compile(r"\b(salvation|saved|redeem|grace|faith|justify|sanctif|atonement)\b", re.I),
            "trinity": re.compile(r"\b(trinity|triune|three persons|father son|godhead)\b", re.I),
            "ecclesiology": re.compile(r"\b(church|bishop|priest|sacrament|baptism|eucharist|ecclesia)\b", re.I),
            "eschatology": re.compile(r"\b(resurrection|judgment|heaven|hell|end times|return|eternal)\b", re.I),
            "pneumatology": re.compile(r"\b(holy spirit|spirit|paraclete|gifts|charism|pneuma)\b", re.I),
            "anthropology": re.compile(r"\b(soul|body|image of god|fall|sin|human nature|free will)\b", re.I),
        }

    def _detect_concepts(self, query: str) -> List[str]:
        detected = []
        for concept, pattern in self.concept_patterns.items():
            if pattern.search(query):
                detected.append(concept)
        return detected if detected else ["general"]

    def _generate_with_template(self, query: str, concepts: List[str]) -> str:
        primary_concept = concepts[0]
        template = THEOLOGICAL_TEMPLATES.get(primary_concept, THEOLOGICAL_TEMPLATES["general"])
        return template.format(query=query)

    def _generate_with_llm(self, query: str) -> str:
        if not self.use_llm:
            return ""

        try:
            client = openai.OpenAI()
            response = client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": """You are an expert in patristic theology. Given a question about
the Church Fathers, generate a hypothetical passage that a Church Father might have written
that would answer this question. Write in the style of early Christian theological writing,
referencing Scripture and tradition. Keep it to 2-3 sentences."""
                    },
                    {
                        "role": "user",
                        "content": query
                    }
                ],
                max_tokens=200,
                temperature=0.7
            )
            return response.choices[0].message.content
        except Exception:
            return ""

    def generate(self, query: str) -> HyDEResult:
        concepts = self._detect_concepts(query)

        if self.custom_generator:
            hypothetical = self.custom_generator(query)
            method = "custom"
        elif self.use_llm:
            hypothetical = self._generate_with_llm(query)
            if hypothetical:
                method = "llm"
            else:
                hypothetical = self._generate_with_template(query, concepts)
                method = "template_fallback"
        else:
            hypothetical = self._generate_with_template(query, concepts)
            method = "template"

        return HyDEResult(
            original_query=query,
            hypothetical_document=hypothetical,
            method=method,
            concepts_detected=concepts
        )

    def generate_multiple(self, query: str, num_documents: int = 3) -> List[HyDEResult]:
        results = []
        concepts = self._detect_concepts(query)

        for i, concept in enumerate(concepts[:num_documents]):
            template = THEOLOGICAL_TEMPLATES.get(concept, THEOLOGICAL_TEMPLATES["general"])
            hypothetical = template.format(query=query)
            results.append(HyDEResult(
                original_query=query,
                hypothetical_document=hypothetical,
                method=f"template_{concept}",
                concepts_detected=[concept]
            ))

        while len(results) < num_documents:
            results.append(results[0] if results else self.generate(query))

        return results[:num_documents]


class HyDESearcher:
    def __init__(
        self,
        embedding_fn: Callable[[str], List[float]],
        search_fn: Callable[[List[float], int], List[Dict]],
        generator: Optional[HyDEGenerator] = None
    ):
        self.embedding_fn = embedding_fn
        self.search_fn = search_fn
        self.generator = generator or HyDEGenerator()

    def search(
        self,
        query: str,
        n_results: int = 10,
        use_hyde: bool = True,
        combine_with_original: bool = True
    ) -> Dict[str, Any]:
        results = {
            "query": query,
            "hyde_used": use_hyde,
            "documents": [],
            "hyde_info": None
        }

        if use_hyde:
            hyde_result = self.generator.generate(query)
            results["hyde_info"] = {
                "hypothetical_document": hyde_result.hypothetical_document,
                "method": hyde_result.method,
                "concepts": hyde_result.concepts_detected
            }

            hyde_embedding = self.embedding_fn(hyde_result.hypothetical_document)
            hyde_docs = self.search_fn(hyde_embedding, n_results)

            if combine_with_original:
                original_embedding = self.embedding_fn(query)
                original_docs = self.search_fn(original_embedding, n_results)

                seen_ids = set()
                combined = []
                for doc in hyde_docs + original_docs:
                    doc_id = doc.get("id", str(doc))
                    if doc_id not in seen_ids:
                        seen_ids.add(doc_id)
                        combined.append(doc)

                results["documents"] = combined[:n_results]
            else:
                results["documents"] = hyde_docs
        else:
            original_embedding = self.embedding_fn(query)
            results["documents"] = self.search_fn(original_embedding, n_results)

        return results


hyde_generator = HyDEGenerator()


def generate_hypothetical_document(query: str) -> HyDEResult:
    return hyde_generator.generate(query)


def generate_multiple_hypotheticals(query: str, count: int = 3) -> List[HyDEResult]:
    return hyde_generator.generate_multiple(query, count)
