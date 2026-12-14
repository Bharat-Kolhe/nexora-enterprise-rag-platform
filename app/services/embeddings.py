import asyncio
import logging
import threading
from typing import Iterable

from fastapi import Request
from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from app.core.config import Settings, get_settings
from app.core.exceptions import ServiceUnavailableError

logger = logging.getLogger("nexora.embeddings")


class EmbeddingAndVectorStore:
    """Lifespan-managed singleton wrapper around FastEmbed and AsyncQdrantClient."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._embedder: TextEmbedding | None = None
        self._embedder_lock = threading.Lock()
        self._qdrant: AsyncQdrantClient | None = None
        self._collection_ready = False
        self._collection_lock = asyncio.Lock()

    @property
    def embedder(self) -> TextEmbedding:
        """Return the loaded FastEmbed TextEmbedding instance (thread-safe lazy fallback)."""
        if self._embedder is None:
            with self._embedder_lock:
                if self._embedder is None:
                    logger.info(
                        "Loading FastEmbed model",
                        extra={"model": self._settings.embedding_model},
                    )
                    self._embedder = TextEmbedding(model_name=self._settings.embedding_model)
        return self._embedder

    @property
    def qdrant(self) -> AsyncQdrantClient:
        """Return the configured AsyncQdrantClient or fail closed if unconfigured."""
        if self._qdrant is None:
            raise ServiceUnavailableError("Qdrant vector store is not configured.")
        return self._qdrant

    @property
    def is_qdrant_ready(self) -> bool:
        return self._qdrant is not None

    async def startup(self) -> None:
        """Initialize FastEmbed model and AsyncQdrantClient on application startup."""
        await asyncio.to_thread(lambda: self.embedder)

        qdrant_url = (self._settings.qdrant_url or "").strip()
        if qdrant_url.lower() == "local":
            logger.info("Initializing embedded Qdrant client", extra={"path": "./qdrant_data"})
            self._qdrant = AsyncQdrantClient(path="./qdrant_data")
        elif qdrant_url:
            api_key = (
                self._settings.qdrant_api_key.get_secret_value()
                if self._settings.qdrant_api_key
                else None
            )
            logger.info("Initializing remote Qdrant client", extra={"qdrant_url": qdrant_url})
            self._qdrant = AsyncQdrantClient(url=qdrant_url, api_key=api_key)
        else:
            logger.warning(
                "QDRANT_URL is empty; vector upsert and search will remain unavailable until configured."
            )
            self._qdrant = None
            return

        await self.ensure_collection()

    async def shutdown(self) -> None:
        """Close Qdrant connections and release model references."""
        if self._qdrant is not None:
            try:
                await self._qdrant.close()
            except Exception as exc:
                logger.warning(
                    "Error while closing Qdrant client",
                    extra={"error_type": type(exc).__name__},
                )
            finally:
                self._qdrant = None
                self._collection_ready = False
        self._embedder = None

    async def ensure_collection(self) -> None:
        """Ensure the target Qdrant collection and payload indexes exist."""
        if self._collection_ready:
            return

        async with self._collection_lock:
            if self._collection_ready:
                return

            client = self.qdrant
            collection_name = self._settings.qdrant_collection_name
            exists = await client.collection_exists(collection_name=collection_name)
            if not exists:
                await client.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(
                        size=self._settings.embedding_dimension,
                        distance=Distance.COSINE,
                    ),
                )
                logger.info(
                    "Created Qdrant collection",
                    extra={
                        "collection": collection_name,
                        "dimension": self._settings.embedding_dimension,
                    },
                )

            for field_name in ("department", "document_id"):
                try:
                    await client.create_payload_index(
                        collection_name=collection_name,
                        field_name=field_name,
                        field_schema=PayloadSchemaType.KEYWORD,
                    )
                except Exception:
                    # Embedded local Qdrant does not require server-side payload indexes.
                    pass

            self._collection_ready = True

    def embed_texts_sync(self, texts: Iterable[str]) -> list[list[float]]:
        """Synchronously generate 384-dim embeddings for a batch of texts."""
        items = list(texts)
        if not items:
            return []
        vectors = list(self.embedder.embed(items))
        return [vec.tolist() if hasattr(vec, "tolist") else [float(x) for x in vec] for vec in vectors]

    def embed_query_sync(self, text: str) -> list[float]:
        """Synchronously generate an embedding vector for a single query string."""
        if hasattr(self.embedder, "query_embed"):
            vec = next(iter(self.embedder.query_embed(text)))
        else:
            vec = next(iter(self.embedder.embed([text])))
        return vec.tolist() if hasattr(vec, "tolist") else [float(x) for x in vec]

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Asynchronously embed a list of document chunks without blocking the event loop."""
        return await asyncio.to_thread(self.embed_texts_sync, texts)

    async def embed_query(self, text: str) -> list[float]:
        """Asynchronously embed a search query without blocking the event loop."""
        return await asyncio.to_thread(self.embed_query_sync, text)

    async def upsert_points(self, points: list[PointStruct]) -> None:
        """Upsert vector points into Qdrant idempotently."""
        if not points:
            return
        await self.ensure_collection()
        await self.qdrant.upsert(
            collection_name=self._settings.qdrant_collection_name,
            points=points,
            wait=True,
        )

    async def search_dense(
        self,
        *,
        query_vector: list[float],
        department: str,
        limit: int = 10,
    ) -> list[dict[str, object]]:
        """Query Qdrant for dense semantic matches strictly filtered by department."""
        if not query_vector:
            return []
        client = self.qdrant
        collection_name = self._settings.qdrant_collection_name
        if not await client.collection_exists(collection_name=collection_name):
            return []

        response = await client.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=Filter(
                must=[
                    FieldCondition(
                        key="department",
                        match=MatchValue(value=department),
                    )
                ]
            ),
            limit=limit,
            with_payload=True,
        )
        results: list[dict[str, object]] = []
        for point in response.points:
            payload = dict(point.payload or {})
            payload["_dense_score"] = float(point.score) if point.score is not None else 0.0
            results.append(payload)
        return results

    async def delete_document_points(self, document_id: str) -> None:
        """Remove all Qdrant points associated with a given document ID."""
        if self._qdrant is None:
            return
        await self.ensure_collection()
        await self.qdrant.delete(
            collection_name=self._settings.qdrant_collection_name,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=document_id),
                    )
                ]
            ),
            wait=True,
        )


class LangChainFastEmbedAdapter(Embeddings):
    """LangChain Embeddings adapter delegating to the shared FastEmbed singleton."""

    def __init__(self, vector_service: EmbeddingAndVectorStore) -> None:
        self._vector_service = vector_service

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._vector_service.embed_texts_sync(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._vector_service.embed_query_sync(text)


_singleton_lock = threading.Lock()
_vector_service: EmbeddingAndVectorStore | None = None


def init_vector_service(settings: Settings | None = None) -> EmbeddingAndVectorStore:
    """Create or return the singleton EmbeddingAndVectorStore instance."""
    global _vector_service
    if _vector_service is None:
        with _singleton_lock:
            if _vector_service is None:
                _vector_service = EmbeddingAndVectorStore(settings or get_settings())
    return _vector_service


def get_vector_service(request: Request) -> EmbeddingAndVectorStore:
    """FastAPI dependency returning the lifespan-managed EmbeddingAndVectorStore."""
    state_service = getattr(request.app.state, "vector_service", None)
    if state_service is not None:
        return state_service
    return init_vector_service()
