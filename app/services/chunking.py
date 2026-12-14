import asyncio
from dataclasses import dataclass
import re
from typing import Any
from uuid import UUID

from langchain_core.embeddings import Embeddings
from langchain_experimental.text_splitter import SemanticChunker

from app.services.parsing import ParsedSegment

_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.?!])\s+")


@dataclass(frozen=True, slots=True)
class ChunkPayload:
    """Chunk output prepared for PostgreSQL ChunkStore and Qdrant upsert."""

    chunk_index: int
    chunk_uid: str
    raw_text: str
    page_number: int | None
    section_title: str | None
    metadata_json: dict[str, Any]


class SemanticChunkingService:
    """Wrapper around LangChain SemanticChunker preserving page and section metadata."""

    def __init__(
        self,
        embeddings: Embeddings,
        *,
        breakpoint_threshold_type: str = "percentile",
    ) -> None:
        self._chunker = SemanticChunker(
            embeddings=embeddings,
            breakpoint_threshold_type=breakpoint_threshold_type,
        )

    def split_segments(
        self,
        *,
        document_id: UUID,
        segments: list[ParsedSegment],
        filename: str,
        department: str,
    ) -> list[ChunkPayload]:
        """Split parsed document segments semantically while retaining metadata."""
        chunks: list[ChunkPayload] = []
        chunk_index = 0

        for segment in segments:
            text = segment.text.strip()
            if not text:
                continue

            sentence_count = len(_SENTENCE_BOUNDARY_RE.split(text))
            if sentence_count < 2:
                split_texts = [text]
            else:
                split_texts = self._chunker.split_text(text) or [text]

            for piece in split_texts:
                cleaned = piece.strip()
                if not cleaned:
                    continue
                chunk_uid = f"{document_id}:{chunk_index}"
                metadata: dict[str, Any] = {
                    "document_id": str(document_id),
                    "filename": filename,
                    "department": department,
                    "chunk_index": chunk_index,
                }
                if segment.page_number is not None:
                    metadata["page_number"] = segment.page_number
                if segment.section_title is not None:
                    metadata["section_title"] = segment.section_title

                chunks.append(
                    ChunkPayload(
                        chunk_index=chunk_index,
                        chunk_uid=chunk_uid,
                        raw_text=cleaned,
                        page_number=segment.page_number,
                        section_title=segment.section_title,
                        metadata_json=metadata,
                    )
                )
                chunk_index += 1

        return chunks

    async def achunk_segments(
        self,
        *,
        document_id: UUID,
        segments: list[ParsedSegment],
        filename: str,
        department: str,
    ) -> list[ChunkPayload]:
        """Run semantic chunking in a worker thread to keep the async loop responsive."""
        return await asyncio.to_thread(
            self.split_segments,
            document_id=document_id,
            segments=segments,
            filename=filename,
            department=department,
        )
