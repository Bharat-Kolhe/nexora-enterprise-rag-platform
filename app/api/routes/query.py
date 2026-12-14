from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.exceptions import AuthorizationError
from app.core.security import AuthContext, get_department_scope, limiter
from app.db.session import get_db
from app.schemas.api import QueryRequest, QueryResponse, RetrievedChunk
from app.services.embeddings import EmbeddingAndVectorStore, get_vector_service
from app.services.generation import (
    REFUSAL_MESSAGE,
    OpenRouterGenerationService,
    get_generation_service,
)
from app.services.reranking import FlashRankRerankerService, get_reranker_service
from app.services.retrieval import HybridRetrievalService

router = APIRouter(tags=["Query"])

_settings = get_settings()


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Ask a question grounded in authorized knowledge documents",
)
@limiter.limit(_settings.rate_limit_query)
async def query_knowledge_base(
    request: Request,
    payload: QueryRequest,
    auth: AuthContext = Depends(get_department_scope),
    db: AsyncSession = Depends(get_db),
    vector_service: EmbeddingAndVectorStore = Depends(get_vector_service),
    reranker_service: FlashRankRerankerService = Depends(get_reranker_service),
    generation_service: OpenRouterGenerationService = Depends(get_generation_service),
    settings: Settings = Depends(get_settings),
) -> QueryResponse:
    """
    Execute department-scoped hybrid retrieval, RRF, FlashRank reranking, refusal gating,
    and OpenRouter grounded answer generation.
    """
    if payload.department is not None:
        requested_dept = payload.department.strip().lower()
        if requested_dept and requested_dept != auth.department:
            raise AuthorizationError(
                f"Requested department '{requested_dept}' does not match authorized scope "
                f"'{auth.department}'."
            )

    request_id = getattr(request.state, "request_id", None)

    retrieval_service = HybridRetrievalService(vector_service=vector_service)
    candidates = await retrieval_service.retrieve(
        question=payload.question,
        department=auth.department,
        db=db,
        dense_top_k=10,
        bm25_top_k=10,
        fused_top_k=8,
        rrf_k=60,
    )

    rerank_result = await reranker_service.rerank(
        question=payload.question,
        candidates=candidates,
        top_n=min(payload.top_k, 4),
    )

    # Short-circuit BEFORE calling OpenRouter whenever evidence is insufficient.
    if rerank_result.hallucination_guard_triggered:
        return QueryResponse(
            answer=REFUSAL_MESSAGE,
            citations=[],
            retrieved_chunks=[],
            hallucination_guard_triggered=True,
            model=None,
            request_id=request_id,
        )

    generation_result = await generation_service.generate_grounded_answer(
        question=payload.question,
        chunks=rerank_result.chunks,
    )

    if generation_result.hallucination_guard_triggered:
        return QueryResponse(
            answer=REFUSAL_MESSAGE,
            citations=[],
            retrieved_chunks=[],
            hallucination_guard_triggered=True,
            model=generation_result.model,
            request_id=request_id,
        )

    retrieved_chunks = [
        RetrievedChunk(
            chunk_uid=chunk.chunk_uid,
            document_id=chunk.document_id,
            filename=chunk.filename,
            department=chunk.department,
            page_number=chunk.page_number,
            section_title=chunk.section_title,
            content=chunk.raw_text,
            score=chunk.score,
        )
        for chunk in rerank_result.chunks
    ]

    return QueryResponse(
        answer=generation_result.answer,
        citations=generation_result.citations,
        retrieved_chunks=retrieved_chunks,
        hallucination_guard_triggered=False,
        model=generation_result.model,
        request_id=request_id,
    )
