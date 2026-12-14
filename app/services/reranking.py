import asyncio
from dataclasses import dataclass
import logging
import os
import tempfile
import threading
from uuid import UUID

from fastapi import Request
from flashrank import Ranker, RerankRequest

from app.core.config import Settings, get_settings
from app.services.retrieval import CandidateChunk

logger = logging.getLogger("nexora.reranking")


@dataclass(frozen=True, slots=True)
class RerankedChunk:
    """Candidate chunk scored by the FlashRank cross-encoder."""

    chunk_uid: str
    document_id: UUID
    filename: str
    department: str
    raw_text: str
    page_number: int | None
    section_title: str | None
    score: float
    rrf_score: float


@dataclass(frozen=True, slots=True)
class RerankResult:
    """Output of reranking and the configurable relevance threshold refusal gate."""

    chunks: list[RerankedChunk]
    hallucination_guard_triggered: bool
    top_score: float | None = None


class FlashRankRerankerService:
    """Lifespan-managed singleton FlashRank reranker with configurable refusal gate."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._ranker: Ranker | None = None
        self._lock = threading.Lock()
        self._cache_dir = os.path.join(tempfile.gettempdir(), "nexora_flashrank_cache")

    @property
    def ranker(self) -> Ranker:
        """Return the loaded FlashRank Ranker instance (thread-safe lazy fallback)."""
        if self._ranker is None:
            with self._lock:
                if self._ranker is None:
                    os.makedirs(self._cache_dir, exist_ok=True)
                    logger.info(
                        "Loading FlashRank reranker",
                        extra={"model": self._settings.reranker_model},
                    )
                    self._ranker = Ranker(
                        model_name=self._settings.reranker_model,
                        cache_dir=self._cache_dir,
                    )
        return self._ranker

    async def startup(self) -> None:
        """Warm up the FlashRank cross-encoder model during application startup."""
        await asyncio.to_thread(lambda: self.ranker)

    async def shutdown(self) -> None:
        """Release the FlashRank model reference on shutdown."""
        self._ranker = None

    def _rerank_sync(
        self,
        *,
        question: str,
        candidates: list[CandidateChunk],
        top_n: int,
    ) -> list[RerankedChunk]:
        passages = [
            {
                "id": idx,
                "text": candidate.raw_text,
                "meta": {"chunk_uid": candidate.chunk_uid},
            }
            for idx, candidate in enumerate(candidates)
        ]
        rerank_req = RerankRequest(query=question, passages=passages)
        raw_results = self.ranker.rerank(rerank_req)

        scored: list[RerankedChunk] = []
        for entry in raw_results:
            idx = entry.get("id")
            if not isinstance(idx, int) or idx < 0 or idx >= len(candidates):
                continue
            candidate = candidates[idx]
            scored.append(
                RerankedChunk(
                    chunk_uid=candidate.chunk_uid,
                    document_id=candidate.document_id,
                    filename=candidate.filename,
                    department=candidate.department,
                    raw_text=candidate.raw_text,
                    page_number=candidate.page_number,
                    section_title=candidate.section_title,
                    score=float(entry.get("score", 0.0)),
                    rrf_score=candidate.rrf_score,
                )
            )

        scored.sort(key=lambda item: (-item.score, -item.rrf_score, item.chunk_uid))
        return scored[:top_n]

    async def rerank(
        self,
        *,
        question: str,
        candidates: list[CandidateChunk],
        top_n: int = 4,
    ) -> RerankResult:
        """
        Rerank retrieved candidates and enforce the experimental refusal gate.

        Returns hallucination_guard_triggered=True if no candidates exist or the top
        reranker score falls below settings.reranker_score_threshold.
        """
        if not candidates or top_n <= 0:
            return RerankResult(
                chunks=[],
                hallucination_guard_triggered=True,
                top_score=None,
            )

        reranked = await asyncio.to_thread(
            self._rerank_sync,
            question=question,
            candidates=candidates,
            top_n=min(top_n, len(candidates)),
        )

        if not reranked:
            return RerankResult(
                chunks=[],
                hallucination_guard_triggered=True,
                top_score=None,
            )

        top_score = reranked[0].score
        threshold = self._settings.reranker_score_threshold
        if top_score < threshold:
            logger.info(
                "Refusal gate triggered by reranker threshold",
                extra={"top_score": round(top_score, 4), "threshold": threshold},
            )
            return RerankResult(
                chunks=[],
                hallucination_guard_triggered=True,
                top_score=top_score,
            )

        return RerankResult(
            chunks=reranked,
            hallucination_guard_triggered=False,
            top_score=top_score,
        )


_singleton_lock = threading.Lock()
_reranker_service: FlashRankRerankerService | None = None


def init_reranker_service(settings: Settings | None = None) -> FlashRankRerankerService:
    """Create or return the singleton FlashRankRerankerService instance."""
    global _reranker_service
    if _reranker_service is None:
        with _singleton_lock:
            if _reranker_service is None:
                _reranker_service = FlashRankRerankerService(settings or get_settings())
    return _reranker_service


def get_reranker_service(request: Request) -> FlashRankRerankerService:
    """FastAPI dependency returning the lifespan-managed FlashRankRerankerService."""
    state_service = getattr(request.app.state, "reranker_service", None)
    if state_service is not None:
        return state_service
    return init_reranker_service()
