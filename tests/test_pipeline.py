import hashlib
import json
import math
from types import SimpleNamespace
from typing import Any

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pytest
import pytest_asyncio
from qdrant_client.models import PointStruct
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.api.routes import documents, health, query
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.middleware import RequestContextAndTimingMiddleware
from app.core.security import limiter
from app.db.models import Base
from app.db.session import get_db
from app.services.embeddings import get_vector_service
from app.services.generation import (
    REFUSAL_MESSAGE,
    OpenRouterGenerationService,
    get_generation_service,
)
from app.services.reranking import RerankedChunk, RerankResult, get_reranker_service
from app.services.retrieval import CandidateChunk


class _InMemoryVectorService:
    """In-memory vector & embedding fake supporting both ingestion upsert and dense search."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.points: dict[str, PointStruct] = {}

    def _embed(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        raw = [((digest[i % len(digest)] / 255.0) * 2.0 - 1.0) for i in range(self.dimension)]
        norm = math.sqrt(sum(v * v for v in raw)) or 1.0
        return [v / norm for v in raw]

    def embed_texts_sync(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query_sync(self, text: str) -> list[float]:
        return self._embed(text)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return self.embed_texts_sync(texts)

    async def embed_query(self, text: str) -> list[float]:
        return self.embed_query_sync(text)

    async def upsert_points(self, points: list[PointStruct]) -> None:
        for point in points:
            self.points[str(point.id)] = point

    async def search_dense(
        self,
        *,
        query_vector: list[float],
        department: str,
        limit: int = 10,
    ) -> list[dict[str, object]]:
        hits: list[tuple[float, dict[str, object]]] = []
        for point in self.points.values():
            payload = dict(point.payload or {})
            if payload.get("department") != department:
                continue
            vec = list(point.vector)  # type: ignore[arg-type]
            score = sum(a * b for a, b in zip(query_vector, vec, strict=True))
            payload["_dense_score"] = float(score)
            hits.append((float(score), payload))
        hits.sort(key=lambda item: -item[0])
        return [payload for _, payload in hits[:limit]]


class _PipelineFakeReranker:
    """Reranker test double with adjustable relevance score and refusal threshold."""

    def __init__(self, *, threshold: float = 0.35, score_override: float = 0.85) -> None:
        self.threshold = threshold
        self.score_override = score_override

    async def rerank(
        self,
        *,
        question: str,
        candidates: list[CandidateChunk],
        top_n: int = 4,
    ) -> RerankResult:
        if not candidates or self.score_override < self.threshold:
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


class _FakeAsyncOpenAI:
    """Minimal AsyncOpenAI replacement recording calls and returning scripted completions."""

    def __init__(self, handler: Any) -> None:
        self.calls: list[dict[str, Any]] = []
        self._handler = handler
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        content = self._handler(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )

    async def close(self) -> None:
        return None


@pytest.fixture(autouse=True)
def reset_rate_limiter() -> None:
    if hasattr(limiter, "_storage") and hasattr(limiter._storage, "reset"):
        limiter._storage.reset()


@pytest_asyncio.fixture
async def pipeline_env():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", future=True)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)

    settings = Settings(
        app_env="test",
        database_url="sqlite+aiosqlite:///:memory:",
        demo_api_key="pipeline-demo-key",
        openrouter_api_key="sk-or-test-key",
        reranker_score_threshold=0.35,
        rate_limit_ingest="100/minute",
        rate_limit_query="100/minute",
    )
    vector_service = _InMemoryVectorService()
    reranker = _PipelineFakeReranker(threshold=0.35, score_override=0.90)

    scripted_mode = {"mode": "grounded"}

    def _completion_handler(kwargs: dict[str, Any]) -> str:
        user_msg = kwargs["messages"][1]["content"]
        # Extract first chunk_uid attribute from <passage ... chunk_uid="...">
        marker = 'chunk_uid="'
        start = user_msg.index(marker) + len(marker)
        end = user_msg.index('"', start)
        real_chunk_uid = user_msg[start:end]

        if scripted_mode["mode"] == "mixed_invalid_citation":
            return json.dumps(
                {
                    "answer": "Employees receive 20 days of annual leave.",
                    "cited_chunk_uids": [real_chunk_uid, "fabricated-chunk:999"],
                    "insufficient_context": False,
                }
            )
        if scripted_mode["mode"] == "all_invalid_citations":
            return json.dumps(
                {
                    "answer": "Employees receive 99 days of leave.",
                    "cited_chunk_uids": ["fabricated-only:123"],
                    "insufficient_context": False,
                }
            )
        return json.dumps(
            {
                "answer": "Full-time employees accrue 20 days of paid annual leave per year.",
                "cited_chunk_uids": [real_chunk_uid],
                "insufficient_context": False,
            }
        )

    fake_openai = _FakeAsyncOpenAI(_completion_handler)
    generation_service = OpenRouterGenerationService(settings, client=fake_openai)  # type: ignore[arg-type]

    app = FastAPI()
    app.state.limiter = limiter
    register_exception_handlers(app)
    app.add_middleware(RequestContextAndTimingMiddleware)
    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(query.router)

    async def _override_db():
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_vector_service] = lambda: vector_service
    app.dependency_overrides[get_reranker_service] = lambda: reranker
    app.dependency_overrides[get_generation_service] = lambda: generation_service

    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac:
            yield {
                "client": ac,
                "reranker": reranker,
                "fake_openai": fake_openai,
                "scripted_mode": scripted_mode,
            }
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_end_to_end_ingest_then_grounded_query_and_citation_stripping(
    pipeline_env: dict[str, Any],
) -> None:
    client: AsyncClient = pipeline_env["client"]
    reranker: _PipelineFakeReranker = pipeline_env["reranker"]
    fake_openai: _FakeAsyncOpenAI = pipeline_env["fake_openai"]
    scripted_mode: dict[str, str] = pipeline_env["scripted_mode"]

    headers = {"X-Demo-Key": "pipeline-demo-key", "X-Department": "hr"}
    policy_md = (
        b"# Annual Leave Policy\n\n"
        b"Full-time employees accrue 20 days of paid annual leave per calendar year. "
        b"Up to 5 unused days may carry over into the next calendar year.\n"
    )

    # 1. Ingest Markdown policy
    ingest_resp = await client.post(
        "/ingest",
        headers=headers,
        files={"file": ("hr_leave_policy.md", policy_md, "text/markdown")},
    )
    assert ingest_resp.status_code == 201
    ingest_body = ingest_resp.json()
    assert ingest_body["status"] == "INDEXED"
    doc_id = ingest_body["document_id"]

    # 2. Verify document appears in GET /documents
    docs_resp = await client.get("/documents", headers=headers)
    assert docs_resp.status_code == 200
    assert docs_resp.json()["total"] == 1
    assert docs_resp.json()["items"][0]["id"] == doc_id

    # 3. Grounded query returns verified metadata-backed citation
    query_resp = await client.post(
        "/query",
        headers=headers,
        json={"question": "How many days of paid annual leave do employees accrue?"},
    )
    assert query_resp.status_code == 200
    query_body = query_resp.json()
    assert query_body["hallucination_guard_triggered"] is False
    assert "20 days" in query_body["answer"]
    assert len(query_body["citations"]) == 1
    assert query_body["citations"][0]["document_id"] == doc_id
    assert query_body["citations"][0]["filename"] == "hr_leave_policy.md"
    assert query_body["citations"][0]["section_title"] == "Annual Leave Policy"
    assert len(fake_openai.calls) == 1

    # 4. Mixed valid + fabricated citation strips the invalid citation
    scripted_mode["mode"] = "mixed_invalid_citation"
    mixed_resp = await client.post(
        "/query",
        headers=headers,
        json={"question": "How many days of paid annual leave do employees accrue?"},
    )
    assert mixed_resp.status_code == 200
    mixed_body = mixed_resp.json()
    assert mixed_body["hallucination_guard_triggered"] is False
    assert len(mixed_body["citations"]) == 1
    assert mixed_body["citations"][0]["chunk_uid"] != "fabricated-chunk:999"

    # 5. All-fabricated citations trigger refusal guard post-generation
    scripted_mode["mode"] = "all_invalid_citations"
    fake_cit_resp = await client.post(
        "/query",
        headers=headers,
        json={"question": "How many days of paid annual leave do employees accrue?"},
    )
    assert fake_cit_resp.status_code == 200
    fake_cit_body = fake_cit_resp.json()
    assert fake_cit_body["hallucination_guard_triggered"] is True
    assert fake_cit_body["answer"] == REFUSAL_MESSAGE
    assert fake_cit_body["citations"] == []

    # 6. Refusal gate short-circuits BEFORE calling OpenRouter when score < threshold
    calls_before_refusal = len(fake_openai.calls)
    reranker.score_override = 0.10
    refusal_resp = await client.post(
        "/query",
        headers=headers,
        json={"question": "What is the CEO's personal mobile number?"},
    )
    assert refusal_resp.status_code == 200
    refusal_body = refusal_resp.json()
    assert refusal_body["hallucination_guard_triggered"] is True
    assert refusal_body["answer"] == REFUSAL_MESSAGE
    assert refusal_body["citations"] == []
    assert refusal_body["retrieved_chunks"] == []
    assert len(fake_openai.calls) == calls_before_refusal
