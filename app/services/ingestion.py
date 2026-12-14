import asyncio
import logging
import uuid

from qdrant_client.models import PointStruct
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.exceptions import ValidationError
from app.core.logging import redact_string
from app.db.models import ChunkStore, Document, IngestionStatus
from app.schemas.api import DocumentIngestResponse
from app.services.chunking import ChunkPayload, SemanticChunkingService
from app.services.embeddings import EmbeddingAndVectorStore, LangChainFastEmbedAdapter
from app.services.parsing import extract_segments, validate_upload

logger = logging.getLogger("nexora.ingestion")


def deterministic_point_id(chunk_uid: str) -> str:
    """Compute a deterministic UUIDv5 Qdrant point ID for idempotent upserts."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"nexora:chunk:{chunk_uid}"))


class IngestionService:
    """Coordinates validation, parsing, semantic chunking, PostgreSQL state, and Qdrant upserts."""

    def __init__(
        self,
        *,
        settings: Settings,
        vector_service: EmbeddingAndVectorStore,
        chunking_service: SemanticChunkingService | None = None,
    ) -> None:
        self._settings = settings
        self._vector_service = vector_service
        self._chunking_service = chunking_service or SemanticChunkingService(
            embeddings=LangChainFastEmbedAdapter(vector_service)
        )

    async def _find_existing_document(
        self,
        db: AsyncSession,
        *,
        sha256_hash: str,
        department: str,
    ) -> Document | None:
        stmt = select(Document).where(
            Document.sha256_hash == sha256_hash,
            Document.department == department,
        )
        result = await db.execute(stmt)
        return result.scalar_one_or_none()

    async def _transition_status(
        self,
        db: AsyncSession,
        document: Document,
        status: IngestionStatus,
        *,
        error_message: str | None = None,
    ) -> None:
        document.status = status
        document.error_message = error_message
        db.add(document)
        await db.commit()
        await db.refresh(document)

    async def _create_or_prepare_document(
        self,
        db: AsyncSession,
        *,
        filename: str,
        ext: str,
        file_size: int,
        sha256_hash: str,
        department: str,
    ) -> tuple[Document, bool]:
        existing = await self._find_existing_document(
            db,
            sha256_hash=sha256_hash,
            department=department,
        )
        if existing is not None:
            if existing.status == IngestionStatus.INDEXED:
                return existing, True

            # Recover incomplete or failed prior ingestion for the same SHA-256 + department.
            await db.execute(delete(ChunkStore).where(ChunkStore.document_id == existing.id))
            existing.filename = filename
            existing.file_type = ext
            existing.file_size = file_size
            existing.chunk_count = 0
            existing.embedding_model = self._settings.embedding_model
            await self._transition_status(db, existing, IngestionStatus.PENDING, error_message=None)
            return existing, False

        document = Document(
            id=uuid.uuid4(),
            filename=filename,
            sha256_hash=sha256_hash,
            department=department,
            file_type=ext,
            file_size=file_size,
            status=IngestionStatus.PENDING,
            chunk_count=0,
            embedding_model=self._settings.embedding_model,
        )
        db.add(document)
        try:
            await db.commit()
            await db.refresh(document)
            return document, False
        except IntegrityError:
            await db.rollback()
            raced = await self._find_existing_document(
                db,
                sha256_hash=sha256_hash,
                department=department,
            )
            if raced is not None and raced.status == IngestionStatus.INDEXED:
                return raced, True
            raise

    @staticmethod
    def _build_qdrant_points(
        *,
        document: Document,
        sha256_hash: str,
        chunks: list[ChunkPayload],
        vectors: list[list[float]],
    ) -> list[PointStruct]:
        if len(vectors) != len(chunks):
            raise RuntimeError(
                f"Embedding count mismatch: expected {len(chunks)}, received {len(vectors)}."
            )

        points: list[PointStruct] = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            payload = {
                "document_id": str(document.id),
                "chunk_uid": chunk.chunk_uid,
                "chunk_index": chunk.chunk_index,
                "filename": document.filename,
                "department": document.department,
                "page_number": chunk.page_number,
                "section_title": chunk.section_title,
                "raw_text": chunk.raw_text,
                "sha256_hash": sha256_hash,
            }
            points.append(
                PointStruct(
                    id=deterministic_point_id(chunk.chunk_uid),
                    vector=vector,
                    payload=payload,
                )
            )
        return points

    async def ingest_document(
        self,
        *,
        filename: str | None,
        content_type: str | None,
        content: bytes,
        department: str,
        db: AsyncSession,
    ) -> DocumentIngestResponse:
        """
        Validate, deduplicate, parse, chunk, embed, and index an uploaded document.

        State machine: PENDING -> PARSED -> CHUNKS_STORED -> VECTORS_UPSERTED -> INDEXED (or FAILED).
        """
        safe_name, ext, sha256_hex = validate_upload(
            filename=filename,
            content_type=content_type,
            content=content,
            settings=self._settings,
        )

        document, already_exists = await self._create_or_prepare_document(
            db,
            filename=safe_name,
            ext=ext,
            file_size=len(content),
            sha256_hash=sha256_hex,
            department=department,
        )

        if already_exists:
            logger.info(
                "Duplicate document detected; skipping re-ingestion",
                extra={
                    "document_id": str(document.id),
                    "department": department,
                    "sha256_prefix": sha256_hex[:12],
                },
            )
            return DocumentIngestResponse(
                document_id=document.id,
                filename=document.filename,
                department=document.department,
                file_type=document.file_type,
                file_size=document.file_size,
                sha256_hash=document.sha256_hash,
                status=document.status.value,
                chunk_count=document.chunk_count,
                already_exists=True,
                created_at=document.created_at,
            )

        try:
            # 1. Parse document text & retain page/section metadata
            segments = await asyncio.to_thread(extract_segments, ext=ext, content=content)
            await self._transition_status(db, document, IngestionStatus.PARSED)

            # 2. Semantic chunking + persist raw chunks in PostgreSQL
            chunk_payloads = await self._chunking_service.achunk_segments(
                document_id=document.id,
                segments=segments,
                filename=safe_name,
                department=department,
            )
            if not chunk_payloads:
                raise ValidationError("Document produced no indexable text chunks.")

            chunk_rows = [
                ChunkStore(
                    id=uuid.uuid4(),
                    document_id=document.id,
                    chunk_uid=chunk.chunk_uid,
                    chunk_index=chunk.chunk_index,
                    raw_text=chunk.raw_text,
                    page_number=chunk.page_number,
                    section_title=chunk.section_title,
                    metadata_json=chunk.metadata_json,
                    department=department,
                )
                for chunk in chunk_payloads
            ]
            db.add_all(chunk_rows)
            document.chunk_count = len(chunk_rows)
            await self._transition_status(db, document, IngestionStatus.CHUNKS_STORED)

            # 3. Generate embeddings and upsert vectors with deterministic UUID5 IDs
            vectors = await self._vector_service.embed_texts(
                [chunk.raw_text for chunk in chunk_payloads]
            )
            points = self._build_qdrant_points(
                document=document,
                sha256_hash=sha256_hex,
                chunks=chunk_payloads,
                vectors=vectors,
            )
            await self._vector_service.upsert_points(points)
            await self._transition_status(db, document, IngestionStatus.VECTORS_UPSERTED)

            # 4. Mark complete only after both stores succeed
            await self._transition_status(db, document, IngestionStatus.INDEXED)

            logger.info(
                "Document ingested successfully",
                extra={
                    "document_id": str(document.id),
                    "department": department,
                    "chunk_count": document.chunk_count,
                },
            )
            return DocumentIngestResponse(
                document_id=document.id,
                filename=document.filename,
                department=document.department,
                file_type=document.file_type,
                file_size=document.file_size,
                sha256_hash=document.sha256_hash,
                status=document.status.value,
                chunk_count=document.chunk_count,
                already_exists=False,
                created_at=document.created_at,
            )

        except Exception as exc:
            await db.rollback()
            sanitized_error = redact_string(f"{type(exc).__name__}: {exc}")[:1000]
            try:
                await self._transition_status(
                    db,
                    document,
                    IngestionStatus.FAILED,
                    error_message=sanitized_error,
                )
            except Exception:
                await db.rollback()

            logger.warning(
                "Document ingestion failed",
                extra={
                    "document_id": str(document.id),
                    "department": department,
                    "error_type": type(exc).__name__,
                },
            )
            raise
