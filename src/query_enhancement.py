#!/usr/bin/env python3
import re
from typing import List, Dict, Set, Optional
from dataclasses import dataclass


@dataclass
class EnhancedQuery:
    original: str
    expanded: str
    terms_added: List[str]
    detected_concepts: List[str]


THEOLOGICAL_SYNONYMS: Dict[str, List[str]] = {
    "trinity": ["triune god", "godhead", "three persons", "father son spirit"],
    "salvation": ["soteriology", "redemption", "justification", "sanctification", "atonement"],
    "sin": ["original sin", "transgression", "iniquity", "fall of man", "concupiscence"],
    "grace": ["divine grace", "gratia", "unmerited favor", "prevenient grace"],
    "faith": ["belief", "fides", "trust in god", "pistis"],
    "baptism": ["christening", "sacrament of initiation", "regeneration"],
    "eucharist": ["communion", "lord's supper", "body and blood", "sacrament"],
    "christ": ["jesus", "messiah", "son of god", "logos", "word made flesh", "savior"],
    "holy spirit": ["paraclete", "holy ghost", "spirit of god", "pneuma"],
    "incarnation": ["word made flesh", "god becoming man", "hypostatic union"],
    "resurrection": ["rising from dead", "anastasis", "bodily resurrection"],
    "heaven": ["paradise", "kingdom of god", "eternal life", "beatific vision"],
    "hell": ["gehenna", "eternal punishment", "damnation", "hades"],
    "church": ["ecclesia", "body of christ", "bride of christ", "congregation"],
    "scripture": ["bible", "holy writ", "sacred text", "word of god"],
    "prayer": ["supplication", "intercession", "oratio", "petition"],
    "virtue": ["moral excellence", "righteousness", "holiness"],
    "heresy": ["heterodoxy", "false teaching", "apostasy"],
    "orthodox": ["right belief", "true doctrine", "catholic faith"],
    "creation": ["genesis", "cosmogony", "ex nihilo", "divine creation"],
    "providence": ["divine providence", "god's plan", "divine governance"],
    "predestination": ["election", "foreordination", "divine decree"],
    "free will": ["liberum arbitrium", "human freedom", "moral agency"],
    "angel": ["heavenly being", "messenger", "celestial spirit"],
    "demon": ["evil spirit", "fallen angel", "devil"],
    "mary": ["theotokos", "mother of god", "virgin mary", "blessed virgin"],
    "apostle": ["disciple", "messenger", "sent one"],
    "martyr": ["witness", "confessor", "blood witness"],
    "monk": ["monastic", "ascetic", "religious"],
    "bishop": ["episcopos", "overseer", "shepherd"],
    "priest": ["presbyter", "elder", "sacerdos"],
    "deacon": ["diakonos", "servant", "minister"],
}

CHURCH_FATHER_ALIASES: Dict[str, List[str]] = {
    "augustine": ["augustine of hippo", "st augustine", "saint augustine", "aurelius augustinus"],
    "origen": ["origen of alexandria", "origenes"],
    "chrysostom": ["john chrysostom", "golden mouth"],
    "athanasius": ["athanasius of alexandria", "st athanasius"],
    "basil": ["basil the great", "basil of caesarea", "st basil"],
    "gregory": ["gregory of nazianzus", "gregory nazianzen", "gregory of nyssa"],
    "jerome": ["st jerome", "hieronymus", "eusebius hieronymus"],
    "ambrose": ["ambrose of milan", "st ambrose"],
    "tertullian": ["quintus tertullianus"],
    "cyprian": ["cyprian of carthage", "st cyprian"],
    "irenaeus": ["irenaeus of lyon", "st irenaeus"],
    "clement": ["clement of alexandria", "clement of rome"],
    "justin": ["justin martyr", "st justin"],
    "ignatius": ["ignatius of antioch", "st ignatius"],
    "polycarp": ["polycarp of smyrna", "st polycarp"],
    "cyril": ["cyril of alexandria", "cyril of jerusalem"],
    "leo": ["leo the great", "pope leo"],
    "maximus": ["maximus the confessor", "maximus confessor"],
    "john damascene": ["john of damascus", "damascene"],
}

CONCEPT_PATTERNS: Dict[str, re.Pattern] = {
    "christology": re.compile(r"\b(christ|jesus|incarnation|nature|divine|human|two natures)\b", re.I),
    "soteriology": re.compile(r"\b(salvation|saved|redeem|justify|grace|faith|works)\b", re.I),
    "pneumatology": re.compile(r"\b(holy spirit|spirit|paraclete|gifts|charism)\b", re.I),
    "ecclesiology": re.compile(r"\b(church|bishop|priest|sacrament|authority|unity)\b", re.I),
    "eschatology": re.compile(r"\b(end times|resurrection|judgment|heaven|hell|return)\b", re.I),
    "anthropology": re.compile(r"\b(soul|body|image of god|fall|sin|human nature)\b", re.I),
    "trinity": re.compile(r"\b(trinity|father|son|spirit|three|one god|persons)\b", re.I),
}


class QueryExpander:
    def __init__(
        self,
        max_expansion_terms: int = 5,
        include_father_aliases: bool = True,
        include_theological_synonyms: bool = True
    ):
        self.max_expansion_terms = max_expansion_terms
        self.include_father_aliases = include_father_aliases
        self.include_theological_synonyms = include_theological_synonyms

        self._build_reverse_index()

    def _build_reverse_index(self):
        self.term_to_concept: Dict[str, str] = {}

        if self.include_theological_synonyms:
            for concept, synonyms in THEOLOGICAL_SYNONYMS.items():
                self.term_to_concept[concept.lower()] = concept
                for syn in synonyms:
                    self.term_to_concept[syn.lower()] = concept

        if self.include_father_aliases:
            for father, aliases in CHURCH_FATHER_ALIASES.items():
                self.term_to_concept[father.lower()] = father
                for alias in aliases:
                    self.term_to_concept[alias.lower()] = father

    def detect_concepts(self, query: str) -> List[str]:
        detected = []
        query_lower = query.lower()

        for concept, pattern in CONCEPT_PATTERNS.items():
            if pattern.search(query_lower):
                detected.append(concept)

        return detected

    def expand_query(self, query: str) -> EnhancedQuery:
        query_lower = query.lower()
        words = set(re.findall(r'\b\w+\b', query_lower))

        terms_to_add: Set[str] = set()

        if self.include_theological_synonyms:
            for term, synonyms in THEOLOGICAL_SYNONYMS.items():
                if term in query_lower:
                    for syn in synonyms[:2]:
                        if syn.lower() not in query_lower:
                            terms_to_add.add(syn)

        if self.include_father_aliases:
            for father, aliases in CHURCH_FATHER_ALIASES.items():
                if father in query_lower or any(alias in query_lower for alias in aliases):
                    for alias in aliases[:1]:
                        if alias.lower() not in query_lower:
                            terms_to_add.add(alias)

        terms_list = list(terms_to_add)[:self.max_expansion_terms]
        detected = self.detect_concepts(query)

        if terms_list:
            expanded = f"{query} ({' '.join(terms_list)})"
        else:
            expanded = query

        return EnhancedQuery(
            original=query,
            expanded=expanded,
            terms_added=terms_list,
            detected_concepts=detected
        )

    def get_multi_queries(self, query: str, num_variants: int = 3) -> List[str]:
        enhanced = self.expand_query(query)
        queries = [query]

        if enhanced.terms_added:
            queries.append(enhanced.expanded)

        if enhanced.detected_concepts:
            for concept in enhanced.detected_concepts[:num_variants - len(queries)]:
                concept_query = f"{query} {concept}"
                if concept_query not in queries:
                    queries.append(concept_query)

        return queries[:num_variants]


class ContextualQueryBuilder:
    def __init__(self):
        self.expander = QueryExpander()

    def build_search_queries(
        self,
        query: str,
        author_filter: Optional[str] = None,
        work_filter: Optional[str] = None
    ) -> Dict[str, any]:
        enhanced = self.expander.expand_query(query)

        context_parts = []
        if author_filter:
            context_parts.append(f"Author: {author_filter}")
        if work_filter:
            context_parts.append(f"Work: {work_filter}")

        if context_parts:
            contextualized = f"[{' | '.join(context_parts)}] {enhanced.expanded}"
        else:
            contextualized = enhanced.expanded

        return {
            "original_query": query,
            "enhanced_query": enhanced.expanded,
            "contextualized_query": contextualized,
            "multi_queries": self.expander.get_multi_queries(query),
            "detected_concepts": enhanced.detected_concepts,
            "expansion_terms": enhanced.terms_added
        }


query_expander = QueryExpander()
query_builder = ContextualQueryBuilder()


def expand_query(query: str) -> EnhancedQuery:
    return query_expander.expand_query(query)


def get_search_queries(
    query: str,
    author: Optional[str] = None,
    work: Optional[str] = None
) -> Dict[str, any]:
    return query_builder.build_search_queries(query, author, work)
