import hashlib
import math
from typing import Any

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pytest
import pytest_asyncio
from qdrant_client.models import PointStruct
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.api.routes import documents, health
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.middleware import RequestContextAndTimingMiddleware
from app.core.security import limiter
from app.db.models import Base, ChunkStore, Document, IngestionStatus
from app.db.session import get_db
from app.services.embeddings import get_vector_service
from app.services.ingestion import IngestionService, deterministic_point_id


class FakeVectorService:
    """Deterministic in-memory stand-in for FastEmbed + AsyncQdrantClient during unit tests."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.points: dict[str, PointStruct] = {}
        self.upsert_calls = 0
        self.fail_on_upsert: Exception | None = None

    def _deterministic_vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        raw = [((digest[i % len(digest)] / 255.0) * 2.0 - 1.0) for i in range(self.dimension)]
        norm = math.sqrt(sum(v * v for v in raw)) or 1.0
        return [v / norm for v in raw]

    def embed_texts_sync(self, texts: list[str]) -> list[list[float]]:
        return [self._deterministic_vector(text) for text in texts]

    def embed_query_sync(self, text: str) -> list[float]:
        return self._deterministic_vector(text)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return self.embed_texts_sync(texts)

    async def embed_query(self, text: str) -> list[float]:
        return self.embed_query_sync(text)

    async def upsert_points(self, points: list[PointStruct]) -> None:
        if self.fail_on_upsert is not None:
            raise self.fail_on_upsert
        self.upsert_calls += 1
        for point in points:
            self.points[str(point.id)] = point

    async def delete_document_points(self, document_id: str) -> None:
        to_remove = [
            pid
            for pid, pt in self.points.items()
            if str((pt.payload or {}).get("document_id")) == str(document_id)
        ]
        for pid in to_remove:
            del self.points[pid]


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        app_env="test",
        database_url="sqlite+aiosqlite:///:memory:",
        demo_api_key="test-demo-key-secret",
        qdrant_url="local",
        allowed_departments=["general", "engineering", "hr"],
        max_upload_size_bytes=2 * 1024 * 1024,
        rate_limit_ingest="100/minute",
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

    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    try:
        yield session_factory
    finally:
        await engine.dispose()


@pytest.fixture
def fake_vector_service() -> FakeVectorService:
    return FakeVectorService()


@pytest.fixture
def test_app(
    test_settings: Settings,
    db_session_factory: async_sessionmaker[AsyncSession],
    fake_vector_service: FakeVectorService,
) -> FastAPI:
    app = FastAPI()
    app.state.limiter = limiter
    app.state.vector_service = fake_vector_service
    register_exception_handlers(app)
    app.add_middleware(RequestContextAndTimingMiddleware)
    app.include_router(health.router)
    app.include_router(documents.router)

    async def _override_get_db():
        async with db_session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_vector_service] = lambda: fake_vector_service
    return app


@pytest_asyncio.fixture
async def client(test_app: FastAPI):
    transport = ASGITransport(app=test_app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as ac:
        yield ac


@pytest.mark.asyncio
async def test_sha256_deduplication_and_department_isolation(
    client: AsyncClient,
    fake_vector_service: FakeVectorService,
) -> None:
    headers_eng = {"X-Demo-Key": "test-demo-key-secret", "X-Department": "engineering"}
    payload = b"Nexora enterprise runbook. Always rotate secrets on schedule. Never commit keys."

    # First upload creates indexed document
    resp1 = await client.post(
        "/ingest",
        headers=headers_eng,
        files={"file": ("runbook.txt", payload, "text/plain")},
    )
    assert resp1.status_code == 201
    body1 = resp1.json()
    assert body1["already_exists"] is False
    assert body1["status"] == "INDEXED"
    assert body1["department"] == "engineering"
    assert body1["chunk_count"] >= 1
    assert fake_vector_service.upsert_calls == 1

    # Second upload with identical content in same department skips re-embedding
    resp2 = await client.post(
        "/ingest",
        headers=headers_eng,
        files={"file": ("runbook_duplicate.txt", payload, "text/plain")},
    )
    assert resp2.status_code == 200
    body2 = resp2.json()
    assert body2["already_exists"] is True
    assert body2["document_id"] == body1["document_id"]
    assert body2["status"] == "INDEXED"
    assert fake_vector_service.upsert_calls == 1

    # Identical file uploaded to a different department is isolated and indexed independently
    headers_hr = {"X-Demo-Key": "test-demo-key-secret", "X-Department": "hr"}
    resp3 = await client.post(
        "/ingest",
        headers=headers_hr,
        files={"file": ("runbook.txt", payload, "text/plain")},
    )
    assert resp3.status_code == 201
    body3 = resp3.json()
    assert body3["already_exists"] is False
    assert body3["department"] == "hr"
    assert body3["document_id"] != body1["document_id"]
    assert fake_vector_service.upsert_calls == 2

    # Listing documents only returns items for the caller's department
    list_eng = await client.get("/documents", headers=headers_eng)
    assert list_eng.status_code == 200
    assert list_eng.json()["total"] == 1
    assert list_eng.json()["items"][0]["department"] == "engineering"


@pytest.mark.asyncio
async def test_rejects_oversized_file(client: AsyncClient) -> None:
    headers = {"X-Demo-Key": "test-demo-key-secret", "X-Department": "general"}
    oversized = b"A" * (2 * 1024 * 1024 + 1)

    resp = await client.post(
        "/ingest",
        headers=headers,
        files={"file": ("huge.txt", oversized, "text/plain")},
    )
    assert resp.status_code == 413
    assert resp.json()["error"] == "payload_too_large"


@pytest.mark.asyncio
async def test_rejects_unsupported_extension_and_invalid_pdf_signature(
    client: AsyncClient,
) -> None:
    headers = {"X-Demo-Key": "test-demo-key-secret", "X-Department": "general"}

    resp_exe = await client.post(
        "/ingest",
        headers=headers,
        files={"file": ("malware.exe", b"MZ\x90\x00", "application/octet-stream")},
    )
    assert resp_exe.status_code == 400
    assert resp_exe.json()["error"] == "validation_error"

    resp_fake_pdf = await client.post(
        "/ingest",
        headers=headers,
        files={"file": ("fake.pdf", b"not actually a pdf header", "application/pdf")},
    )
    assert resp_fake_pdf.status_code == 400
    assert resp_fake_pdf.json()["error"] == "validation_error"


@pytest.mark.asyncio
async def test_requires_valid_demo_key(client: AsyncClient) -> None:
    resp = await client.post(
        "/ingest",
        files={"file": ("note.txt", b"hello world", "text/plain")},
    )
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_state_machine_transitions_and_failure_recovery(
    test_settings: Settings,
    db_session_factory: async_sessionmaker[AsyncSession],
    fake_vector_service: FakeVectorService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_transitions: list[IngestionStatus] = []
    original_transition = IngestionService._transition_status

    async def spy_transition(
        self: IngestionService,
        db: AsyncSession,
        document: Document,
        status: IngestionStatus,
        *,
        error_message: str | None = None,
    ) -> None:
        observed_transitions.append(status)
        await original_transition(self, db, document, status, error_message=error_message)

    monkeypatch.setattr(IngestionService, "_transition_status", spy_transition)

    service = IngestionService(settings=test_settings, vector_service=fake_vector_service)
    md_content = (
        b"# Security Policy\n\n"
        b"All API keys must be stored in environment variables. "
        b"Logs must redact sensitive credentials before emission.\n"
    )

    async with db_session_factory() as db:
        result = await service.ingest_document(
            filename="security.md",
            content_type="text/markdown",
            content=md_content,
            department="engineering",
            db=db,
        )

    assert result.status == "INDEXED"
    assert observed_transitions == [
        IngestionStatus.PARSED,
        IngestionStatus.CHUNKS_STORED,
        IngestionStatus.VECTORS_UPSERTED,
        IngestionStatus.INDEXED,
    ]

    # Verify deterministic uuid5 point IDs stored in Qdrant match ChunkStore chunk_uid
    async with db_session_factory() as db:
        chunks = (
            await db.execute(select(ChunkStore).where(ChunkStore.document_id == result.document_id))
        ).scalars().all()
        assert len(chunks) == result.chunk_count
        for chunk in chunks:
            expected_id = deterministic_point_id(chunk.chunk_uid)
            assert expected_id in fake_vector_service.points
            assert fake_vector_service.points[expected_id].payload["department"] == "engineering"

    # Simulate Qdrant outage on a new document, then verify FAILED state and clean retry recovery
    observed_transitions.clear()
    fake_vector_service.fail_on_upsert = RuntimeError(
        "Qdrant unreachable with api_key=secret-value-123"
    )
    failing_content = b"First sentence for failure test. Second sentence for chunking."

    async with db_session_factory() as db:
        with pytest.raises(RuntimeError):
            await service.ingest_document(
                filename="retry_me.txt",
                content_type="text/plain",
                content=failing_content,
                department="general",
                db=db,
            )

        failed_doc = (
            await db.execute(select(Document).where(Document.filename == "retry_me.txt"))
        ).scalar_one()
        assert failed_doc.status == IngestionStatus.FAILED
        assert failed_doc.error_message is not None
        assert "secret-value-123" not in failed_doc.error_message

    # Retry once Qdrant recovers
    fake_vector_service.fail_on_upsert = None
    async with db_session_factory() as db:
        recovered = await service.ingest_document(
            filename="retry_me.txt",
            content_type="text/plain",
            content=failing_content,
            department="general",
            db=db,
        )
        assert recovered.status == "INDEXED"
        assert recovered.already_exists is False
        assert recovered.document_id == failed_doc.id


@pytest.mark.asyncio
async def test_delete_document_removes_db_and_vectors_with_department_isolation(
    test_app: FastAPI,
    fake_vector_service: FakeVectorService,
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    headers_eng = {"X-Demo-Key": "test-demo-key-secret", "X-Department": "engineering"}
    headers_hr = {"X-Demo-Key": "test-demo-key-secret", "X-Department": "hr"}
    sample = b"Engineering runbook entry one. Second sentence for chunking."

    transport = ASGITransport(app=test_app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        ingest_resp = await client.post(
            "/ingest",
            headers=headers_eng,
            files={"file": ("eng_notes.txt", sample, "text/plain")},
        )
        assert ingest_resp.status_code == 201
        doc_id = ingest_resp.json()["document_id"]
        assert len(fake_vector_service.points) > 0

        # Cross-department delete must return 404 and leave document intact
        cross_del = await client.delete(f"/documents/{doc_id}", headers=headers_hr)
        assert cross_del.status_code == 404
        assert len(fake_vector_service.points) > 0

        # Same-department delete removes Qdrant points, ChunkStore, and Document
        ok_del = await client.delete(f"/documents/{doc_id}", headers=headers_eng)
        assert ok_del.status_code == 200
        body = ok_del.json()
        assert body["document_id"] == doc_id
        assert body["department"] == "engineering"
        assert body["deleted"] is True
        assert len(fake_vector_service.points) == 0

        # Repeating delete returns 404
        second_del = await client.delete(f"/documents/{doc_id}", headers=headers_eng)
        assert second_del.status_code == 404

    async with db_session_factory() as db:
        docs = (await db.execute(select(Document))).scalars().all()
        chunks = (await db.execute(select(ChunkStore))).scalars().all()
        assert docs == []
        assert chunks == []


@pytest.mark.asyncio
async def test_admin_key_protects_ingest_and_delete_when_configured(
    test_app: FastAPI,
    test_settings: Settings,
) -> None:
    from pydantic import SecretStr

    admin_settings = test_settings.model_copy(
        update={"admin_api_key": SecretStr("admin-secret-xyz")}
    )
    test_app.dependency_overrides[get_settings] = lambda: admin_settings

    demo_headers = {"X-Demo-Key": "test-demo-key-secret", "X-Department": "engineering"}
    admin_headers = {**demo_headers, "X-Admin-Key": "admin-secret-xyz"}
    sample = b"Admin-protected policy sentence one. Second sentence for chunking."

    transport = ASGITransport(app=test_app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        # /auth-check reports admin_required=True, admin_authorized=False without X-Admin-Key
        check_demo = await client.get("/auth-check", headers=demo_headers)
        assert check_demo.status_code == 200
        assert check_demo.json()["admin_required"] is True
        assert check_demo.json()["admin_authorized"] is False

        # /documents read remains allowed with X-Demo-Key only
        docs_resp = await client.get("/documents", headers=demo_headers)
        assert docs_resp.status_code == 200

        # /ingest blocked without X-Admin-Key (403)
        denied_ingest = await client.post(
            "/ingest",
            headers=demo_headers,
            files={"file": ("admin_doc.txt", sample, "text/plain")},
        )
        assert denied_ingest.status_code == 403

        # /ingest succeeds with X-Admin-Key
        ok_ingest = await client.post(
            "/ingest",
            headers=admin_headers,
            files={"file": ("admin_doc.txt", sample, "text/plain")},
        )
        assert ok_ingest.status_code == 201
        doc_id = ok_ingest.json()["document_id"]

        # /delete blocked without X-Admin-Key (403)
        denied_del = await client.delete(f"/documents/{doc_id}", headers=demo_headers)
        assert denied_del.status_code == 403

        # /delete succeeds with X-Admin-Key
        ok_del = await client.delete(f"/documents/{doc_id}", headers=admin_headers)
        assert ok_del.status_code == 200
