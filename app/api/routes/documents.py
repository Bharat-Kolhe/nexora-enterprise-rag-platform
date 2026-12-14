from uuid import UUID

from fastapi import APIRouter, Depends, File, Query, Request, Response, UploadFile, status
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.exceptions import NotFoundError, PayloadTooLargeError
from app.core.security import AuthContext, get_department_scope, limiter, require_admin_scope
from app.db.models import ChunkStore, Document, IngestionStatus
from app.db.session import get_db
from app.schemas.api import (
    DocumentDeleteResponse,
    DocumentIngestResponse,
    DocumentListResponse,
    DocumentSummary,
)
from app.services.embeddings import EmbeddingAndVectorStore, get_vector_service
from app.services.ingestion import IngestionService

router = APIRouter(tags=["Documents"])

_settings = get_settings()


@router.post(
    "/ingest",
    response_model=DocumentIngestResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and ingest a knowledge document",
)
@limiter.limit(_settings.rate_limit_ingest)
async def ingest_document(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    auth: AuthContext = Depends(require_admin_scope),
    db: AsyncSession = Depends(get_db),
    vector_service: EmbeddingAndVectorStore = Depends(get_vector_service),
    settings: Settings = Depends(get_settings),
) -> DocumentIngestResponse:
    """Ingest a PDF, DOCX, TXT, or Markdown file into the caller's department scope."""
    max_bytes = settings.max_upload_size_bytes
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise PayloadTooLargeError(
            f"Uploaded file exceeds maximum allowed size of {max_bytes} bytes."
        )

    service = IngestionService(settings=settings, vector_service=vector_service)
    result = await service.ingest_document(
        filename=file.filename,
        content_type=file.content_type,
        content=content,
        department=auth.department,
        db=db,
    )
    response.status_code = (
        status.HTTP_200_OK if result.already_exists else status.HTTP_201_CREATED
    )
    return result


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    summary="List documents within the caller's department",
)
async def list_documents(
    status_filter: IngestionStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    auth: AuthContext = Depends(get_department_scope),
    db: AsyncSession = Depends(get_db),
) -> DocumentListResponse:
    """List ingested documents filtered strictly by the authenticated caller's department."""
    filters = [Document.department == auth.department]
    if status_filter is not None:
        filters.append(Document.status == status_filter)

    total_stmt = select(func.count(Document.id)).where(*filters)
    total = (await db.execute(total_stmt)).scalar_one()

    docs_stmt = (
        select(Document)
        .where(*filters)
        .order_by(Document.created_at.desc())
        .offset(offset)
        .limit(limit)
    )
    docs = (await db.execute(docs_stmt)).scalars().all()

    return DocumentListResponse(
        items=[DocumentSummary.model_validate(doc) for doc in docs],
        total=int(total),
    )


@router.delete(
    "/documents/{document_id}",
    response_model=DocumentDeleteResponse,
    summary="Delete a document from PostgreSQL and Qdrant within caller's department",
)
async def delete_document(
    document_id: UUID,
    auth: AuthContext = Depends(require_admin_scope),
    db: AsyncSession = Depends(get_db),
    vector_service: EmbeddingAndVectorStore = Depends(get_vector_service),
) -> DocumentDeleteResponse:
    """Delete an ingested document's vectors, chunks, and metadata scoped to department."""
    stmt = select(Document).where(
        Document.id == document_id,
        Document.department == auth.department,
    )
    doc = (await db.execute(stmt)).scalar_one_or_none()
    if doc is None:
        raise NotFoundError(
            f"Document '{document_id}' not found in department '{auth.department}'."
        )

    await vector_service.delete_document_points(str(doc.id))
    await db.execute(delete(ChunkStore).where(ChunkStore.document_id == doc.id))
    await db.delete(doc)
    await db.commit()

    return DocumentDeleteResponse(
        document_id=doc.id,
        filename=doc.filename,
        department=doc.department,
        deleted=True,
    )
