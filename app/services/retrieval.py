import asyncio
from dataclasses import dataclass
import logging
import re
from uuid import UUID

from rank_bm25 import BM25Okapi
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import ChunkStore, Document, IngestionStatus
from app.services.embeddings import EmbeddingAndVectorStore

logger = logging.getLogger("nexora.retrieval")

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer shared by BM25 indexing and querying."""
    return _TOKEN_RE.findall(text.lower())


@dataclass(slots=True)
class CandidateChunk:
    """Normalized retrieval candidate produced by dense, BM25, or RRF stages."""

    chunk_uid: str
    document_id: UUID
    filename: str
    department: str
    raw_text: str
    page_number: int | None = None
    section_title: str | None = None
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rrf_score: float = 0.0


def reciprocal_rank_fusion(
    dense_results: list[CandidateChunk],
    bm25_results: list[CandidateChunk],
    *,
    k: int = 60,
    top_n: int = 8,
) -> list[CandidateChunk]:
    """
    Merge dense and lexical rankings using Reciprocal Rank Fusion (RRF).

    Formula: RRF_score(d) = sum(1 / (k + rank_i(d))), deduplicated by chunk_uid.
    """
    if k <= 0:
        raise ValueError("RRF constant 'k' must be positive.")
    if top_n <= 0:
        return []

    fused: dict[str, CandidateChunk] = {}

    seen_dense: set[str] = set()
    dense_rank = 0
    for item in dense_results:
        if item.chunk_uid in seen_dense:
            continue
        seen_dense.add(item.chunk_uid)
        dense_rank += 1
        contribution = 1.0 / (k + dense_rank)

        fused[item.chunk_uid] = CandidateChunk(
            chunk_uid=item.chunk_uid,
            document_id=item.document_id,
            filename=item.filename,
            department=item.department,
            raw_text=item.raw_text,
            page_number=item.page_number,
            section_title=item.section_title,
            dense_rank=dense_rank,
            bm25_rank=None,
            rrf_score=contribution,
        )

    seen_bm25: set[str] = set()
    bm25_rank = 0
    for item in bm25_results:
        if item.chunk_uid in seen_bm25:
            continue
        seen_bm25.add(item.chunk_uid)
        bm25_rank += 1
        contribution = 1.0 / (k + bm25_rank)

        existing = fused.get(item.chunk_uid)
        if existing is not None:
            existing.bm25_rank = bm25_rank
            existing.rrf_score += contribution
            if existing.page_number is None and item.page_number is not None:
                existing.page_number = item.page_number
            if existing.section_title is None and item.section_title is not None:
                existing.section_title = item.section_title
        else:
            fused[item.chunk_uid] = CandidateChunk(
                chunk_uid=item.chunk_uid,
                document_id=item.document_id,
                filename=item.filename,
                department=item.department,
                raw_text=item.raw_text,
                page_number=item.page_number,
                section_title=item.section_title,
                dense_rank=None,
                bm25_rank=bm25_rank,
                rrf_score=contribution,
            )

    def _sort_key(candidate: CandidateChunk) -> tuple[float, int, str]:
        ranks = [r for r in (candidate.dense_rank, candidate.bm25_rank) if r is not None]
        best_rank = min(ranks) if ranks else 10**9
        return (-candidate.rrf_score, best_rank, candidate.chunk_uid)

    ranked = sorted(fused.values(), key=_sort_key)
    return ranked[:top_n]


class HybridRetrievalService:
    """Department-scoped hybrid retrieval combining Qdrant dense search and PostgreSQL BM25."""

    def __init__(self, *, vector_service: EmbeddingAndVectorStore) -> None:
        self._vector_service = vector_service

    async def dense_search(
        self,
        *,
        question: str,
        department: str,
        limit: int = 10,
    ) -> list[CandidateChunk]:
        """Run dense vector search in Qdrant with mandatory department payload filtering."""
        query_vector = await self._vector_service.embed_query(question)
        raw_hits = await self._vector_service.search_dense(
            query_vector=query_vector,
            department=department,
            limit=limit,
        )

        candidates: list[CandidateChunk] = []
        for payload in raw_hits:
            payload_dept = str(payload.get("department", "")).strip().lower()
            if payload_dept != department:
                # Defense-in-depth guard against unexpected cross-department payloads.
                continue

            chunk_uid = str(payload.get("chunk_uid", "")).strip()
            raw_text = str(payload.get("raw_text", "")).strip()
            doc_id_raw = payload.get("document_id")
            if not chunk_uid or not raw_text or not doc_id_raw:
                continue

            try:
                doc_id = doc_id_raw if isinstance(doc_id_raw, UUID) else UUID(str(doc_id_raw))
            except ValueError:
                continue

            candidates.append(
                CandidateChunk(
                    chunk_uid=chunk_uid,
                    document_id=doc_id,
                    filename=str(payload.get("filename", "unknown")),
                    department=payload_dept,
                    raw_text=raw_text,
                    page_number=payload.get("page_number"),
                    section_title=payload.get("section_title"),
                )
            )
        return candidates

    async def bm25_search(
        self,
        *,
        question: str,
        department: str,
        db: AsyncSession,
        limit: int = 10,
    ) -> list[CandidateChunk]:
        """Run BM25 lexical search over authorized, indexed PostgreSQL chunks."""
        query_tokens = tokenize(question)
        if not query_tokens:
            return []

        stmt = (
            select(
                ChunkStore.chunk_uid,
                ChunkStore.document_id,
                ChunkStore.chunk_index,
                ChunkStore.raw_text,
                ChunkStore.page_number,
                ChunkStore.section_title,
                ChunkStore.department,
                Document.filename,
            )
            .join(Document, ChunkStore.document_id == Document.id)
            .where(
                ChunkStore.department == department,
                Document.department == department,
                Document.status == IngestionStatus.INDEXED,
            )
        )
        rows = (await db.execute(stmt)).all()
        if not rows:
            return []

        def _score_corpus() -> list[CandidateChunk]:
            tokenized_docs = [tokenize(row.raw_text) for row in rows]
            if not any(tokenized_docs):
                return []

            bm25 = BM25Okapi(tokenized_docs)
            scores = bm25.get_scores(query_tokens)

            scored_indices = [
                (idx, float(scores[idx]))
                for idx in range(len(rows))
                if float(scores[idx]) > 0.0
            ]
            if not scored_indices:
                return []

            scored_indices.sort(
                key=lambda pair: (-pair[1], rows[pair[0]].chunk_index, rows[pair[0]].chunk_uid)
            )

            results: list[CandidateChunk] = []
            for idx, _score in scored_indices[:limit]:
                row = rows[idx]
                results.append(
                    CandidateChunk(
                        chunk_uid=row.chunk_uid,
                        document_id=row.document_id,
                        filename=row.filename,
                        department=row.department,
                        raw_text=row.raw_text,
                        page_number=row.page_number,
                        section_title=row.section_title,
                    )
                )
            return results

        return await asyncio.to_thread(_score_corpus)

    async def retrieve(
        self,
        *,
        question: str,
        department: str,
        db: AsyncSession,
        dense_top_k: int = 10,
        bm25_top_k: int = 10,
        fused_top_k: int = 8,
        rrf_k: int = 60,
    ) -> list[CandidateChunk]:
        """Execute dense + BM25 retrieval and fuse rankings via RRF."""
        dense_results, bm25_results = await asyncio.gather(
            self.dense_search(question=question, department=department, limit=dense_top_k),
            self.bm25_search(question=question, department=department, db=db, limit=bm25_top_k),
        )
        fused = reciprocal_rank_fusion(
            dense_results,
            bm25_results,
            k=rrf_k,
            top_n=fused_top_k,
        )
        logger.info(
            "Hybrid retrieval completed",
            extra={
                "department": department,
                "dense_count": len(dense_results),
                "bm25_count": len(bm25_results),
                "fused_count": len(fused),
            },
        )
        return fused
