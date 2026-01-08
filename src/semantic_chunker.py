#!/usr/bin/env python3
import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    start_idx: int
    end_idx: int
    metadata: Dict[str, Any]


class SemanticChunker:
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        min_chunk_size: int = 100,
        respect_sentences: bool = True,
        respect_paragraphs: bool = True,
        add_context_prefix: bool = True
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.respect_sentences = respect_sentences
        self.respect_paragraphs = respect_paragraphs
        self.add_context_prefix = add_context_prefix

        self.sentence_endings = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
        self.paragraph_break = re.compile(r'\n\s*\n')

    def _find_sentence_boundary(self, text: str, target_pos: int, search_range: int = 100) -> int:
        start = max(0, target_pos - search_range)
        end = min(len(text), target_pos + search_range)
        search_text = text[start:end]

        best_pos = target_pos
        min_distance = float('inf')

        for match in self.sentence_endings.finditer(search_text):
            abs_pos = start + match.end()
            distance = abs(abs_pos - target_pos)
            if distance < min_distance:
                min_distance = distance
                best_pos = abs_pos

        return best_pos

    def _find_paragraph_boundary(self, text: str, target_pos: int, search_range: int = 200) -> Optional[int]:
        start = max(0, target_pos - search_range)
        end = min(len(text), target_pos + search_range)
        search_text = text[start:end]

        best_pos = None
        min_distance = float('inf')

        for match in self.paragraph_break.finditer(search_text):
            abs_pos = start + match.end()
            distance = abs(abs_pos - target_pos)
            if distance < min_distance:
                min_distance = distance
                best_pos = abs_pos

        return best_pos

    def _find_best_boundary(self, text: str, target_pos: int) -> int:
        if self.respect_paragraphs:
            para_pos = self._find_paragraph_boundary(text, target_pos, search_range=100)
            if para_pos and abs(para_pos - target_pos) < 100:
                return para_pos

        if self.respect_sentences:
            return self._find_sentence_boundary(text, target_pos)

        return target_pos

    def _build_context_prefix(self, metadata: Dict[str, Any]) -> str:
        parts = []
        if metadata.get("author"):
            parts.append(f"Author: {metadata['author']}")
        if metadata.get("work"):
            parts.append(f"Work: {metadata['work']}")
        if metadata.get("chapter") and metadata.get("chapter") != "Unknown":
            parts.append(f"Chapter: {metadata['chapter']}")
        if metadata.get("period"):
            parts.append(f"Period: {metadata['period']}")
        if metadata.get("topic"):
            parts.append(f"Topic: {metadata['topic']}")

        if parts:
            return f"[{' | '.join(parts)}] "
        return ""

    def chunk_text(self, text: str, base_metadata: Optional[Dict] = None) -> List[Chunk]:
        if not text or len(text) < self.min_chunk_size:
            if text.strip():
                return [Chunk(
                    text=text.strip(),
                    start_idx=0,
                    end_idx=len(text),
                    metadata={**(base_metadata or {}), "chunk_index": 0, "total_chunks": 1}
                )]
            return []

        chunks = []
        current_pos = 0
        chunk_index = 0

        while current_pos < len(text):
            end_pos = current_pos + self.chunk_size

            if end_pos >= len(text):
                chunk_text = text[current_pos:].strip()
                if len(chunk_text) >= self.min_chunk_size or not chunks:
                    chunks.append(Chunk(
                        text=chunk_text,
                        start_idx=current_pos,
                        end_idx=len(text),
                        metadata={**(base_metadata or {}), "chunk_index": chunk_index}
                    ))
                elif chunks:
                    last_chunk = chunks[-1]
                    combined = last_chunk.text + " " + chunk_text
                    chunks[-1] = Chunk(
                        text=combined.strip(),
                        start_idx=last_chunk.start_idx,
                        end_idx=len(text),
                        metadata=last_chunk.metadata
                    )
                break

            boundary_pos = self._find_best_boundary(text, end_pos)
            chunk_text = text[current_pos:boundary_pos].strip()

            if len(chunk_text) >= self.min_chunk_size:
                chunks.append(Chunk(
                    text=chunk_text,
                    start_idx=current_pos,
                    end_idx=boundary_pos,
                    metadata={**(base_metadata or {}), "chunk_index": chunk_index}
                ))
                chunk_index += 1

            current_pos = boundary_pos - self.chunk_overlap
            if current_pos <= chunks[-1].start_idx if chunks else 0:
                current_pos = boundary_pos

        for i, chunk in enumerate(chunks):
            chunk.metadata["total_chunks"] = len(chunks)
            if i > 0:
                chunk.metadata["has_overlap_before"] = True
            if i < len(chunks) - 1:
                chunk.metadata["has_overlap_after"] = True

        return chunks

    def chunk_document(
        self,
        text: str,
        author: str,
        work: str,
        chapter: Optional[str] = None,
        additional_metadata: Optional[Dict] = None
    ) -> List[Dict[str, Any]]:
        base_metadata = {
            "author": author,
            "work": work,
            "chapter": chapter or "Unknown",
            **(additional_metadata or {})
        }

        chunks = self.chunk_text(text, base_metadata)

        results = []
        for chunk in chunks:
            context_prefix = self._build_context_prefix(chunk.metadata) if self.add_context_prefix else ""
            text_for_embedding = f"{context_prefix}{chunk.text}"

            results.append({
                "id": f"{author}_{work}_{chapter or 'unk'}_{chunk.metadata['chunk_index']}",
                "text": chunk.text,
                "text_for_embedding": text_for_embedding,
                "metadata": chunk.metadata
            })

        return results


class HierarchicalChunker(SemanticChunker):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.section_pattern = re.compile(r'^(?:Chapter|Section|Part)\s+\d+', re.MULTILINE | re.IGNORECASE)

    def chunk_with_hierarchy(
        self,
        text: str,
        author: str,
        work: str
    ) -> Tuple[List[Dict], Dict[str, List[str]]]:
        sections = self._split_into_sections(text)

        all_chunks = []
        hierarchy = {"sections": [], "section_chunks": {}}

        for section_idx, (section_title, section_text) in enumerate(sections):
            section_id = f"{author}_{work}_s{section_idx}"
            hierarchy["sections"].append(section_id)

            chunks = self.chunk_document(
                section_text,
                author=author,
                work=work,
                chapter=section_title,
                additional_metadata={
                    "section_id": section_id,
                    "section_index": section_idx
                }
            )

            hierarchy["section_chunks"][section_id] = [c["id"] for c in chunks]
            all_chunks.extend(chunks)

        return all_chunks, hierarchy

    def _split_into_sections(self, text: str) -> List[Tuple[str, str]]:
        matches = list(self.section_pattern.finditer(text))

        if not matches:
            return [("Full Text", text)]

        sections = []
        for i, match in enumerate(matches):
            start = match.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)

            title = match.group().strip()
            content = text[match.end():end].strip()

            if content:
                sections.append((title, content))

        return sections if sections else [("Full Text", text)]


def create_chunker(
    strategy: str = "semantic",
    chunk_size: int = 512,
    overlap: int = 64
) -> SemanticChunker:
    if strategy == "hierarchical":
        return HierarchicalChunker(
            chunk_size=chunk_size,
            chunk_overlap=overlap
        )

    return SemanticChunker(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        respect_sentences=True,
        respect_paragraphs=True
    )
