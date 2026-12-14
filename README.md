# Nexora — Enterprise Hybrid RAG Backend

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![SQLAlchemy Async](https://img.shields.io/badge/SQLAlchemy-2.0%20Async-D71F00)](https://www.sqlalchemy.org/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Hybrid%20Vector%20Store-DC244C)](https://qdrant.tech/)
[![Live API](https://img.shields.io/badge/Live%20API-Render-46E3B7?logo=render&logoColor=black)](https://nexora-enterprise-rag-platform.onrender.com/docs)

**Nexora** is an enterprise Retrieval-Augmented Generation (RAG) backend built with **FastAPI**, **async PostgreSQL (SQLAlchemy 2.0 + Alembic)**, **Qdrant**, **FastEmbed**, **BM25 + Reciprocal Rank Fusion**, **FlashRank**, and **OpenRouter**.

It addresses the production failure modes of naive vector-only RAG pipelines: dual-write inconsistency across relational and vector stores, poor recall on exact error codes/acronyms, cross-department leakage, prompt injection inside documents, and hallucinated citations.

- **Live API Base URL:** `https://nexora-enterprise-rag-platform.onrender.com`
- **Interactive Swagger Docs:** [`/docs`](https://nexora-enterprise-rag-platform.onrender.com/docs)
- **Public Health Check:** [`/health`](https://nexora-enterprise-rag-platform.onrender.com/health) *(first request on Render free tier may take ~30–50s on cold start)*

---

## Architecture

```mermaid
flowchart TD
    Client[API Client] --> MW[FastAPI + Timing & JSON Logging Middleware]
    MW --> Auth[Constant-Time X-Demo-Key + X-Department Scope + Rate Limiter]

    Auth -->|POST /ingest| Val[Bounded 2MB Stream + MIME/Magic Bytes + SHA-256 Dedup]
    Val --> Parse[PDF / DOCX / TXT / MD Parsers]
    Parse --> Chunk[LangChain SemanticChunker via FastEmbed Singleton]
    Chunk --> PG[(PostgreSQL: Document & ChunkStore)]
    Chunk --> Emb[384-dim BAAI/bge-small-en-v1.5]
    Emb --> QD[(Qdrant: Cloud or Embedded Local)]

    Auth -->|POST /query| Ret[Hybrid Retrieval]
    Ret --> Dense[Qdrant Dense Search - Top 10, Department Filter]
    Ret --> BM25[PostgreSQL BM25Okapi - Top 10, INDEXED & Department Filter]
    Dense --> RRF[Reciprocal Rank Fusion k=60 - Top 8]
    BM25 --> RRF
    RRF --> RR[FlashRank ms-marco-MiniLM-L-12-v2 - Top 4]
    RR --> Gate{Score >= Threshold?}
    Gate -- No --> Refuse[Short-Circuit Refusal: hallucination_guard_triggered=true]
    Gate -- Yes --> LLM[XML-Escaped Context + OpenRouter Primary/Fallback]
    LLM --> Cit[Post-Generation Citation Validator]
    Cit --> Resp[Grounded Answer + Verified Citations]
```

---

## Core Engineering Highlights

- **Recoverable Multi-Store Ingestion (`app/services/ingestion.py`):** PostgreSQL and Qdrant cannot share an ACID transaction. Ingestion tracks explicit state transitions (`PENDING -> PARSED -> CHUNKS_STORED -> VECTORS_UPSERTED -> INDEXED | FAILED`), deduplicates by `(sha256_hash, department)`, and uses deterministic `uuid5` Qdrant point IDs so retries are idempotent.
- **Hybrid Search + RRF (`app/services/retrieval.py`):** Combines Qdrant semantic search (top 10) with PostgreSQL `BM25Okapi` lexical search (top 10) using Reciprocal Rank Fusion (`k=60`, top 8), capturing both semantic intent and exact codes (`ERR-K8S-409`, `SOC2-CC6.1`).
- **FlashRank Reranking & Pre-LLM Refusal Gate (`app/services/reranking.py`):** Reranks the top 8 candidates down to 4 using `ms-marco-MiniLM-L-12-v2`. Queries below `RERANKER_SCORE_THRESHOLD` (`0.35`, experimental) short-circuit before calling OpenRouter with `hallucination_guard_triggered: true`.
- **Shared ONNX Singletons (`app/services/embeddings.py`):** Avoids PyTorch (~1+ GB) and reuses a single lifespan-managed FastEmbed instance across both `SemanticChunker` and query embedding to stay within Render's 512 MB RAM budget.
- **Security & Citation Integrity (`app/core/security.py`, `app/services/generation.py`):** Constant-time `hmac.compare_digest` auth (fail-closed `503` when unset), strict backend `department` filters (`403` on body override), bounded 2 MB stream reads, XML-escaped `<context_passages>` delimiters, secret-redacting JSON logs, and post-generation `chunk_uid` verification against stored metadata.

---

## Measured Evaluation Results

Evaluated against the live pipeline using `scripts/evaluate.py` and the 10-case enterprise dataset (`eval/dataset.json` — covering answerable queries, exact keyword lookups, unanswerable prompts, and cross-department isolation probes):

| Category | Metric | Measured Result | Notes |
| :--- | :--- | :--- | :--- |
| **RAGAS Quality** | **Faithfulness** | `1.0000` | 100% of generated claims verified against retrieved chunks |
| **RAGAS Quality** | **Context Recall** | `1.0000` | 100% of ground-truth evidence retrieved |
| **RAGAS Quality** | **Answer Relevancy** | `0.9021` | 90.2% relevance across answered queries |
| **RAGAS Quality** | **Context Precision** | `null` (`N/A`) | Omitted due to free-tier evaluator JSON formatting on that sub-metric |
| **Guardrails** | **Refusal Accuracy** | `0.8000` | 80% overall; 100% of unanswerable & cross-department cases blocked |
| **Guardrails** | **Refusal Rate** | `0.6000` | 60% refused across the mixed dataset (`0.35` threshold baseline) |
| **Latency** | **Mean / P95** | `7838.55 ms` / `24417.01 ms` | End-to-end latency under OpenRouter free-tier routing |

---

## API Reference & Quickstart

| Endpoint | Auth | Rate Limit | Purpose |
| :--- | :--- | :--- | :--- |
| `GET /health` | Public | — | API status & PostgreSQL `SELECT 1` check |
| `GET /auth-check` | `X-Demo-Key` | — | Verify API key and `X-Department` scope |
| `POST /ingest` | `X-Demo-Key` | `3/minute` | Upload `.pdf`, `.docx`, `.txt`, `.md` (`<= 2 MB`) |
| `GET /documents` | `X-Demo-Key` | — | List indexed/failed documents in caller's department |
| `POST /query` | `X-Demo-Key` | `5/minute` | Hybrid RAG query returning grounded answer + citations |

```bash
# Health check against live Render deployment
curl -i https://nexora-enterprise-rag-platform.onrender.com/health

# Ingest a document (replace with your configured X-Demo-Key)
curl -X POST https://nexora-enterprise-rag-platform.onrender.com/ingest \
  -H "X-Demo-Key: YOUR_DEMO_API_KEY" \
  -H "X-Department: engineering" \
  -F "file=@./runbook.md;type=text/markdown"

# Ask a grounded question
curl -X POST https://nexora-enterprise-rag-platform.onrender.com/query \
  -H "Content-Type: application/json" \
  -H "X-Demo-Key: YOUR_DEMO_API_KEY" \
  -H "X-Department: engineering" \
  -d '{"question": "How is ERR-K8S-409 resolved?", "top_k": 4}'
```

---

## Run Locally (Python 3.12)

```bash
git clone <your-repo-url> && cd nexora
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

cp .env.example .env                # Windows: Copy-Item .env.example .env
# Set DATABASE_URL, DEMO_API_KEY, and OPENROUTER_API_KEY in .env (QDRANT_URL=local works locally)

alembic revision --autogenerate -m "initial_schema"
alembic upgrade head
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

**Key `.env` Variables** *(see `.env.example` for all options)*:
- `DATABASE_URL`: PostgreSQL URL using `postgresql+asyncpg://...` (use `?ssl=require` for Neon).
- `QDRANT_URL` / `QDRANT_API_KEY`: `local` (embedded `./qdrant_data`) or Qdrant Cloud HTTPS URL + key.
- `OPENROUTER_API_KEY` / `PRIMARY_LLM_MODEL` / `FALLBACK_LLM_MODEL`: OpenRouter credentials and model IDs (defaults fall back to `openrouter/free`).
- `DEMO_API_KEY` / `ALLOWED_DEPARTMENTS`: Shared API key and permitted `X-Department` scopes.

---

## Testing, Evaluation & Docker

```bash
# Run deterministic unit & pipeline tests (in-memory SQLite + boundary mocks)
pytest -v

# Run offline RAGAS evaluation (uses requirements-dev.txt to keep prod image lean)
pip install -r requirements-dev.txt
python scripts/evaluate.py --api-url http://127.0.0.1:8000

# Optional local demo client (dev-only utility)
streamlit run frontend/app.py
```

**Docker & Render Deployment:**
```bash
docker build -t nexora-api .
docker run --rm -p 8000:8000 --env-file .env nexora-api
```
Includes a non-root multi-stage `Dockerfile` (`python:3.12-slim`, `$PORT`-aware) and `render.yaml` Blueprint.

---

## Caveats & Next-Step Scale Roadmap

- **Current Caveats:** OpenRouter `:free` endpoints are rate-limited upstream and require free-endpoint data policy opt-in in OpenRouter privacy settings; `QDRANT_URL=local` is ephemeral on Render free tier (use Qdrant Cloud for persistence); `RERANKER_SCORE_THRESHOLD=0.35` is an initial baseline requiring domain calibration.
- **Scale Roadmap:** Replace per-query in-memory `BM25Okapi` scoring with PostgreSQL `tsvector` + GIN indexes for large corpora, offload ingestion to a PostgreSQL outbox + worker queue, back SlowAPI with Redis for multi-worker deployments, and upgrade `X-Demo-Key` to OIDC/JWT claims.
