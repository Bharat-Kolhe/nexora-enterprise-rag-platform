import hashlib
import math
import uuid

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.api.routes import query
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.middleware import RequestContextAndTimingMiddleware
from app.core.security import limiter
from app.db.models import Base, ChunkStore, Document, IngestionStatus
from app.db.session import get_db
from app.services.embeddings import get_vector_service
from app.services.generation import (
    REFUSAL_MESSAGE,
    GenerationResult,
    get_generation_service,
    parse_and_validate_generation,
)
from app.services.reranking import RerankedChunk, RerankResult, get_reranker_service
from app.services.retrieval import (
    CandidateChunk,
    HybridRetrievalService,
    reciprocal_rank_fusion,
)


class _FakeVectorService:
    def __init__(self, hits_by_dept: dict[str, list[dict[str, object]]] | None = None) -> None:
        self.hits_by_dept = hits_by_dept or {}

    async def embed_query(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        raw = [((digest[i % len(digest)] / 255.0) * 2.0 - 1.0) for i in range(384)]
        norm = math.sqrt(sum(v * v for v in raw)) or 1.0
        return [v / norm for v in raw]

    async def search_dense(
        self,
        *,
        query_vector: list[float],
        department: str,
        limit: int = 10,
    ) -> list[dict[str, object]]:
        return list(self.hits_by_dept.get(department, []))[:limit]


class _FakeRerankerService:
    def __init__(self, *, score_override: float) -> None:
        self.score_override = score_override

    async def rerank(
        self,
        *,
        question: str,
        candidates: list[CandidateChunk],
        top_n: int = 4,
    ) -> RerankResult:
        if not candidates or self.score_override < 0.35:
            return RerankResult(
                chunks=[],
                hallucination_guard_triggered=True,
                top_score=self.score_override if candidates else None,
            )

        reranked = [
            RerankedChunk(
                chunk_uid=c.chunk_uid,
                document_id=c.document_id,
                filename=c.filename,
                department=c.department,
                raw_text=c.raw_text,
                page_number=c.page_number,
                section_title=c.section_title,
                score=self.score_override,
                rrf_score=c.rrf_score,
            )
            for c in candidates[:top_n]
        ]
        return RerankResult(
            chunks=reranked,
            hallucination_guard_triggered=False,
            top_score=self.score_override,
        )


class _SpyGenerationService:
    def __init__(self, raw_llm_json: str) -> None:
        self.call_count = 0
        self.raw_llm_json = raw_llm_json

    async def generate_grounded_answer(
        self,
        *,
        question: str,
        chunks: list[RerankedChunk],
    ) -> GenerationResult:
        self.call_count += 1
        return parse_and_validate_generation(
            self.raw_llm_json,
            chunks,
            model_name="meta-llama/llama-3.3-70b-instruct:free",
        )


@pytest.fixture(autouse=True)
def reset_rate_limiter() -> None:
    if hasattr(limiter, "_storage") and hasattr(limiter._storage, "reset"):
        limiter._storage.reset()


@pytest_asyncio.fixture
async def db_session_factory() -> async_sessionmaker[AsyncSession]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", future=True)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
    try:
        yield factory
    finally:
        await engine.dispose()


def _make_candidate(uid: str, *, dept: str = "engineering", text: str = "sample") -> CandidateChunk:
    return CandidateChunk(
        chunk_uid=uid,
        document_id=uuid.uuid5(uuid.NAMESPACE_DNS, uid),
        filename=f"{uid}.txt",
        department=dept,
        raw_text=text,
        page_number=1,
    )


def test_rrf_math_and_ordering() -> None:
    c1 = _make_candidate("chunk-1")
    c2 = _make_candidate("chunk-2")
    c3 = _make_candidate("chunk-3")

    # c1 is rank 1 in dense and rank 2 in BM25 -> 1/61 + 1/62
    # c2 is rank 2 in dense only -> 1/62
    # c3 is rank 1 in BM25 only -> 1/61
    fused = reciprocal_rank_fusion([c1, c2], [c3, c1], k=60, top_n=8)

    assert [item.chunk_uid for item in fused] == ["chunk-1", "chunk-3", "chunk-2"]
    assert fused[0].rrf_score == pytest.approx((1.0 / 61.0) + (1.0 / 62.0))
    assert fused[0].dense_rank == 1
    assert fused[0].bm25_rank == 2
    assert fused[1].rrf_score == pytest.approx(1.0 / 61.0)
    assert fused[2].rrf_score == pytest.approx(1.0 / 62.0)


def test_rrf_deduplicates_duplicate_chunk_uids() -> None:
    doc_id = uuid.uuid4()
    dense_first = CandidateChunk(
        chunk_uid="dup-uid",
        document_id=doc_id,
        filename="policy.pdf",
        department="hr",
        raw_text="Leave policy details",
        page_number=None,
        section_title=None,
    )
    dense_duplicate = CandidateChunk(
        chunk_uid="dup-uid",
        document_id=doc_id,
        filename="policy.pdf",
        department="hr",
        raw_text="Leave policy details",
    )
    bm25_match = CandidateChunk(
        chunk_uid="dup-uid",
        document_id=doc_id,
        filename="policy.pdf",
        department="hr",
        raw_text="Leave policy details",
        page_number=4,
        section_title="PTO",
    )

    fused = reciprocal_rank_fusion([dense_first, dense_duplicate], [bm25_match], k=60, top_n=8)

    assert len(fused) == 1
    assert fused[0].chunk_uid == "dup-uid"
    # Duplicate inside dense list must only contribute once (rank 1), plus rank 1 from BM25.
    assert fused[0].rrf_score == pytest.approx(2.0 / 61.0)
    assert fused[0].page_number == 4
    assert fused[0].section_title == "PTO"


@pytest.mark.asyncio
async def test_bm25_handles_empty_corpus_and_zero_scores(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    retrieval = HybridRetrievalService(vector_service=_FakeVectorService())

    # Empty corpus
    async with db_session_factory() as db:
        empty_hits = await retrieval.bm25_search(
            question="rotation policy",
            department="engineering",
            db=db,
        )
        assert empty_hits == []

    # Seed one indexed doc and one FAILED doc, then query unrelated terms
    async with db_session_factory() as db:
        indexed_doc = Document(
            id=uuid.uuid4(),
            filename="indexed.txt",
            sha256_hash="a" * 64,
            department="engineering",
            file_type=".txt",
            file_size=100,
            status=IngestionStatus.INDEXED,
            chunk_count=1,
            embedding_model="BAAI/bge-small-en-v1.5",
        )
        failed_doc = Document(
            id=uuid.uuid4(),
            filename="failed.txt",
            sha256_hash="b" * 64,
            department="engineering",
            file_type=".txt",
            file_size=100,
            status=IngestionStatus.FAILED,
            chunk_count=1,
            embedding_model="BAAI/bge-small-en-v1.5",
        )
        db.add_all([indexed_doc, failed_doc])
        await db.flush()
        db.add_all(
            [
                ChunkStore(
                    id=uuid.uuid4(),
                    document_id=indexed_doc.id,
                    chunk_uid=f"{indexed_doc.id}:0",
                    chunk_index=0,
                    raw_text="Kubernetes deployment checklist",
                    department="engineering",
                    metadata_json={},
                ),
                ChunkStore(
                    id=uuid.uuid4(),
                    document_id=failed_doc.id,
                    chunk_uid=f"{failed_doc.id}:0",
                    chunk_index=0,
                    raw_text="Unrelated failed quantum banana",
                    department="engineering",
                    metadata_json={},
                ),
            ]
        )
        await db.commit()

    async with db_session_factory() as db:
        # Query terms matching nothing in INDEXED docs (and must ignore FAILED doc)
        zero_hits = await retrieval.bm25_search(
            question="quantum banana",
            department="engineering",
            db=db,
        )
        assert zero_hits == []


@pytest.mark.asyncio
async def test_refusal_gate_short_circuits_before_openrouter(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    doc_id = uuid.uuid4()
    chunk_uid = f"{doc_id}:0"
    async with db_session_factory() as db:
        doc = Document(
            id=doc_id,
            filename="runbook.txt",
            sha256_hash="c" * 64,
            department="engineering",
            file_type=".txt",
            file_size=50,
            status=IngestionStatus.INDEXED,
            chunk_count=1,
            embedding_model="BAAI/bge-small-en-v1.5",
        )
        db.add(doc)
        await db.flush()
        db.add(
            ChunkStore(
                id=uuid.uuid4(),
                document_id=doc_id,
                chunk_uid=chunk_uid,
                chunk_index=0,
                raw_text="Database backups run nightly at 02:00 UTC.",
                department="engineering",
                metadata_json={},
            )
        )
        await db.commit()

    settings = Settings(
        app_env="test",
        database_url="sqlite+aiosqlite:///:memory:",
        demo_api_key="test-demo-key",
        reranker_score_threshold=0.35,
    )
    spy_gen = _SpyGenerationService(
        raw_llm_json=f'{{"answer": "Should never run", "cited_chunk_uids": ["{chunk_uid}"], "insufficient_context": false}}'
    )
    low_score_reranker = _FakeRerankerService(score_override=0.12)

    app = FastAPI()
    app.state.limiter = limiter
    register_exception_handlers(app)
    app.add_middleware(RequestContextAndTimingMiddleware)
    app.include_router(query.router)

    async def _override_db():
        async with db_session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_vector_service] = lambda: _FakeVectorService()
    app.dependency_overrides[get_reranker_service] = lambda: low_score_reranker
    app.dependency_overrides[get_generation_service] = lambda: spy_gen

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac:
        resp = await ac.post(
            "/query",
            headers={"X-Demo-Key": "test-demo-key", "X-Department": "engineering"},
            json={"question": "When do database backups run?"},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["hallucination_guard_triggered"] is True
    assert body["answer"] == REFUSAL_MESSAGE
    assert body["citations"] == []
    assert body["retrieved_chunks"] == []
    assert body["model"] is None
    assert spy_gen.call_count == 0


def test_invalid_citation_rejection() -> None:
    doc_id = uuid.uuid4()
    valid_chunk = RerankedChunk(
        chunk_uid=f"{doc_id}:0",
        document_id=doc_id,
        filename="verified_policy.pdf",
        department="hr",
        raw_text="Employees receive 20 days of annual leave.",
        page_number=3,
        section_title="Leave",
        score=0.91,
        rrf_score=0.032,
    )

    # Mixed valid + fabricated citation: fabricated ID must be stripped
    mixed_json = (
        f'{{"answer": "Employees receive 20 days of leave.", '
        f'"cited_chunk_uids": ["{valid_chunk.chunk_uid}", "fake-doc:99"], '
        f'"insufficient_context": false}}'
    )
    res_mixed = parse_and_validate_generation(
        mixed_json,
        [valid_chunk],
        model_name="meta-llama/llama-3.3-70b-instruct:free",
    )
    assert res_mixed.hallucination_guard_triggered is False
    assert len(res_mixed.citations) == 1
    assert res_mixed.citations[0].chunk_uid == valid_chunk.chunk_uid
    assert res_mixed.citations[0].filename == "verified_policy.pdf"
    assert res_mixed.citations[0].page_number == 3

    # Only fabricated citations: refusal guard must trigger
    all_fake_json = (
        '{"answer": "Employees receive 99 days of leave.", '
        '"cited_chunk_uids": ["hallucinated-uid-1"], '
        '"insufficient_context": false}'
    )
    res_fake = parse_and_validate_generation(
        all_fake_json,
        [valid_chunk],
        model_name="meta-llama/llama-3.3-70b-instruct:free",
    )
    assert res_fake.hallucination_guard_triggered is True
    assert res_fake.answer == REFUSAL_MESSAGE
    assert res_fake.citations == []
