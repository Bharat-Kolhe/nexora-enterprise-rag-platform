# Nexora — Enterprise Hybrid RAG Platform

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![SQLAlchemy Async](https://img.shields.io/badge/SQLAlchemy-2.0%20Async-D71F00)](https://www.sqlalchemy.org/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Hybrid%20Vector%20Store-DC244C)](https://qdrant.tech/)
[![Docker](https://img.shields.io/badge/Docker-Non--Root%20Multi--Stage-2496ED?logo=docker&logoColor=white)](./Dockerfile)

**Nexora** is an enterprise Retrieval-Augmented Generation (RAG) backend engineered with **FastAPI**, **async PostgreSQL (SQLAlchemy 2.0 + Alembic)**, **Qdrant**, **FastEmbed**, **BM25 + Reciprocal Rank Fusion**, **FlashRank**, and **OpenRouter**.

It is designed around the failure modes that break naive "PDF chatbot" prototypes in production: dual-write inconsistency between relational and vector stores, poor recall on exact error codes/acronyms, cross-tenant data leakage, prompt injection hidden inside documents, hallucinated citations, and unbounded memory footprints.

---

## Table of Contents

1. [System Architecture](#system-architecture)
2. [Ingestion State Machine](#ingestion-state-machine)
3. [Engineering Design Decisions & Trade-offs](#engineering-design-decisions--trade-offs)
4. [Database Schema & Indexing](#database-schema--indexing)
5. [Security Threat Model & Mitigations](#security-threat-model--mitigations)
6. [Repository Structure](#repository-structure)
7. [Local Setup (Windows, macOS, Linux)](#local-setup)
8. [Environment Configuration Reference](#environment-configuration-reference)
9. [API Reference & Examples](#api-reference--examples)
10. [Optional Streamlit Demo UI](#optional-streamlit-demo-ui)
11. [Testing & Offline RAGAS Evaluation](#testing--offline-ragas-evaluation)
12. [Docker & Render Deployment](#docker--render-deployment)
13. [Operational Caveats & Scale Roadmap](#operational-caveats--scale-roadmap)

---

## System Architecture

```mermaid
flowchart TD
    Client[API Client / Streamlit UI] --> MW[FastAPI + Timing & Request-ID Middleware]
    MW --> Auth[Constant-Time X-Demo-Key + X-Department Scope + SlowAPI Rate Limiter]

    Auth -->|POST /ingest| Val[Bounded 2MB Stream Read + MIME / Magic-Byte Validation + SHA-256]
    Val --> Dedup{Existing SHA-256 in Department?}
    Dedup -->|INDEXED| Idemp[Return already_exists=true]
    Dedup -->|New or FAILED| Parse[PDF / DOCX / TXT / MD Parsers]
    Parse --> Chunk[LangChain SemanticChunker via Shared FastEmbed Singleton]
    Chunk --> PG[(PostgreSQL: Document & ChunkStore)]
    Chunk --> Embed[384-dim BAAI/bge-small-en-v1.5 Vectors]
    Embed --> Qdrant[(Qdrant: Local Embedded or Cloud)]

    Auth -->|POST /query| Ret[Hybrid Retrieval Service]
    Ret --> Dense[Qdrant Dense Search - Top 10, Department Filter]
    Ret --> Lexical[PostgreSQL BM25Okapi - Top 10, INDEXED & Department Filter]
    Dense --> RRF[Reciprocal Rank Fusion k=60 - Top 8, Dedup by chunk_uid]
    Lexical --> RRF
    RRF --> Rerank[FlashRank ms-marco-MiniLM-L-12-v2 - Top 4]
    Rerank --> Gate{Top Score >= Threshold?}
    Gate -- No --> Refuse[Short-Circuit Refusal: hallucination_guard_triggered=true]
    Gate -- Yes --> Prompt[XML-Escaped Context Boundaries + OpenRouter Primary/Fallback LLM]
    Prompt --> CitVal[Post-Generation Citation Validator]
    CitVal --> Resp[Grounded Answer + Metadata-Backed Citations]
```

---

## Ingestion State Machine

PostgreSQL and Qdrant are independent storage engines and cannot share a single ACID transaction. Treating dual writes as "atomic" leads to orphaned vectors or incomplete documents marked searchable. Nexora tracks explicit lifecycle state transitions in PostgreSQL and uses deterministic `uuid5` Qdrant point IDs so retries are idempotent:

```mermaid
stateDiagram-v2
    [*] --> PENDING: Create/Reset Document row
    PENDING --> PARSED: Extract & normalize segments
    PARSED --> CHUNKS_STORED: SemanticChunker + persist ChunkStore rows
    CHUNKS_STORED --> VECTORS_UPSERTED: FastEmbed + idempotent uuid5 Qdrant upsert
    VECTORS_UPSERTED --> INDEXED: Mark searchable in both stores

    PENDING --> FAILED: Validation/parse error
    PARSED --> FAILED: Chunking/DB error
    CHUNKS_STORED --> FAILED: Embedding/Qdrant error
    VECTORS_UPSERTED --> FAILED: Finalization error
    FAILED --> PENDING: Retry cleans stale chunks & re-runs safely
```

---

## Engineering Design Decisions & Trade-offs

| Decision                                                          | Alternative Considered                                                                          | Rationale & Trade-off                                                                                                                                                                                       |
| :---------------------------------------------------------------- | :---------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Recoverable state machine + deterministic `uuid5` point IDs**   | Naive dual-write assuming SQL-style atomicity; or full Kafka/Celery outbox                      | Avoids distributed broker overhead for MVP while guaranteeing failed runs never show up as `INDEXED` and retries overwrite identical point IDs cleanly.                                                     |
| **Hybrid Dense + `BM25Okapi` fused via RRF (`k=60`)**             | Dense-only vector search; or weighted linear score combination                                  | Dense embeddings miss exact identifiers (`ERR-K8S-409`, `FIN-EXP-204`, `SOC2-CC6.1`). RRF combines rank positions without normalizing incompatible cosine vs. BM25 score distributions.                     |
| **Shared `FastEmbed` + `FlashRank` ONNX singletons**              | `sentence-transformers` + PyTorch; or instantiating separate embedders for chunking & retrieval | Eliminates PyTorch (~1+ GB) and prevents loading `bge-small-en-v1.5` twice (`LangChainFastEmbedAdapter` delegates `SemanticChunker` calls to the lifespan singleton).                                       |
| **Experimental reranker refusal gate (`0.35`)**                   | Unconditional LLM calls; or relying solely on prompt instructions to abstain                    | Short-circuits before OpenRouter when retrieved context is weak, saving tokens/latency and preventing hallucination. Threshold `0.35` is configurable and meant to be calibrated via `scripts/evaluate.py`. |
| **Strict backend department filtering + body-override rejection** | Filtering results in application code post-LLM or trusting LLM prompt rules                     | Qdrant payload filters, PostgreSQL `WHERE` clauses, and explicit `403` rejection on mismatched JSON body `department` guarantee zero cross-department leakage regardless of LLM behavior.                   |
| **Separated `requirements.txt` and `requirements-dev.txt`**       | Bundling `ragas`, `datasets`, and `streamlit` in production `requirements.txt`                  | Protects lean Docker image size and Render's 512 MB RAM target by keeping evaluation and UI tooling strictly out of runtime containers.                                                                     |

---

## Database Schema & Indexing

Defined in `app/db/models.py` and managed via async Alembic (`migrations/env.py`):

- **`documents`**
  - Primary key: `id` (`UUID`)
  - Integrity & scoping: `UniqueConstraint("sha256_hash", "department", name="uq_documents_sha256_department")` (allows identical files in isolated departments while deduplicating within a department)
  - Query index: `ix_documents_department_status` on `(department, status)`
  - Fields: `filename`, `sha256_hash`, `department`, `file_type`, `file_size`, `status` (`ingestion_status` enum), `chunk_count`, `embedding_model`, `error_message`, `created_at`, `updated_at`
- **`chunk_store`**
  - Primary key: `id` (`UUID`)
  - Foreign key: `document_id` -> `documents.id` (`ON DELETE CASCADE`)
  - Uniqueness & retrieval indexes: `chunk_uid` (`UNIQUE`), `UniqueConstraint("document_id", "chunk_index")`, `ix_chunk_store_department_document` on `(department, document_id)`
  - Fields: `chunk_uid`, `chunk_index`, `raw_text`, `page_number`, `section_title`, `metadata_json` (`JSONB` on PostgreSQL, `JSON` fallback for SQLite unit tests), `department`, `created_at`

---

## Security Threat Model & Mitigations

| Threat Vector                               | Control Implemented                                                                                                                                                                      | Verification                                        |
| :------------------------------------------ | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------- |
| **Timing side-channel / unconfigured auth** | `require_demo_key` uses `hmac.compare_digest` and fails closed (`503`) if `DEMO_API_KEY` is unset; `401` on missing/invalid `X-Demo-Key`.                                                | `tests/test_security.py`                            |
| **Cross-department data exfiltration**      | Mandatory `department` filters on Qdrant + PostgreSQL (`ChunkStore` joined with `Document.status == INDEXED`); JSON body `department` mismatch raises `403`.                             | `tests/test_security.py`                            |
| **Prompt injection in ingested documents**  | `escape_xml_text` / `escape_xml_attr` escapes `<`, `>`, `&`, `"` inside `<context_passages>` and `<user_question>`, preventing closing-tag breakout.                                     | `tests/test_security.py`                            |
| **LLM citation hallucination**              | `validate_citations` discards any `chunk_uid` absent from retrieved chunks and populates `Citation` strictly from stored metadata; zero valid citations triggers refusal.                | `tests/test_retrieval.py`, `tests/test_pipeline.py` |
| **Memory DoS / file spoofing on upload**    | Bounded `file.read(max_upload_size_bytes + 1)` rejects `>2 MB` streams (`413`) before buffering; verifies extension, MIME type, UTF-8 validity, and magic bytes (`%PDF-`, `PK\x03\x04`). | `tests/test_ingestion.py`                           |
| **Secret leakage in logs & errors**         | `SecretRedactingFilter` scrubs Bearer tokens, `sk-`/`or-`/`qdr-` keys, URL passwords, and registered runtime secrets from JSON logs and stored `error_message` fields.                   | `tests/test_security.py`, `tests/test_ingestion.py` |

---

## Repository Structure

```text
nexora/
├── app/
│   ├── main.py                      # FastAPI factory, lifespan singletons, CORS, middleware
│   ├── api/routes/
│   │   ├── health.py                # GET /health (public), GET /auth-check (protected)
│   │   ├── documents.py             # POST /ingest (3/min), GET /documents
│   │   └── query.py                 # POST /query (5/min)
│   ├── core/
│   │   ├── config.py                # Typed pydantic-settings with list/URL normalization
│   │   ├── logging.py               # Structured JSON logger + SecretRedactingFilter
│   │   ├── security.py              # Constant-time X-Demo-Key, department scope, upload checks
│   │   ├── middleware.py            # X-Process-Time-Ms, X-Request-ID, X-Content-Type-Options
│   │   └── exceptions.py            # Standardized JSON error handlers
│   ├── db/
│   │   ├── session.py               # Async SQLAlchemy engine, session dependency, health query
│   │   └── models.py                # Document and ChunkStore ORM models
│   ├── schemas/api.py               # Pydantic v2 request/response contracts
│   └── services/
│       ├── parsing.py               # PDF, DOCX, TXT, Markdown extraction & normalization
│       ├── chunking.py              # LangChain SemanticChunker wrapper
│       ├── embeddings.py            # Lifespan FastEmbed + AsyncQdrantClient (local or cloud)
│       ├── ingestion.py             # Recoverable state machine + deterministic uuid5 points
│       ├── retrieval.py             # Department-scoped Qdrant + BM25 + RRF (k=60)
│       ├── reranking.py             # Lifespan FlashRank reranker + refusal gate
│       └── generation.py            # AsyncOpenAI (OpenRouter) + XML delimiters + citation guard
├── eval/
│   └── dataset.json                 # 10-case enterprise evaluation dataset
├── frontend/
│   └── app.py                       # Optional single-file Streamlit demo UI
├── migrations/
│   ├── env.py                       # Async Alembic migration runner
│   └── script.py.mako
├── scripts/
│   └── evaluate.py                  # Offline RAGAS evaluation runner (OpenRouter + FastEmbed)
├── tests/
│   ├── test_ingestion.py            # Deduplication, validation, state machine recovery
│   ├── test_retrieval.py            # RRF math, empty/zero BM25, refusal short-circuit, citations
│   ├── test_security.py             # Tenant isolation, auth fail-closed, XML escape, log scrub
│   └── test_pipeline.py             # End-to-end /ingest -> /documents -> /query integration
├── alembic.ini
├── Dockerfile
├── .dockerignore
├── render.yaml
├── requirements.txt                 # Production runtime dependencies only
└── requirements-dev.txt             # Evaluation (RAGAS) & optional Streamlit UI dependencies
```

---

## Local Setup

### Prerequisites

- **Python 3.12**
- **PostgreSQL** (local instance or a hosted database such as Neon)
- **OpenRouter API Key** (required for `POST /query`)

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Use requirements.txt for API runtime, or requirements-dev.txt to include pytest/RAGAS/Streamlit
pip install -r requirements-dev.txt

cp .env.example .env
# Edit .env and set DATABASE_URL, DEMO_API_KEY, and OPENROUTER_API_KEY (QDRANT_URL=local works out of the box)

alembic revision --autogenerate -m "initial_schema"
alembic upgrade head

uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# Use requirements.txt for API runtime, or requirements-dev.txt to include pytest/RAGAS/Streamlit
pip install -r requirements-dev.txt

Copy-Item .env.example .env
notepad .env

alembic revision --autogenerate -m "initial_schema"
alembic upgrade head

uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

---

## Environment Configuration Reference

| Variable                   | Required     | Default                                                        | Description                                                                  |
| :------------------------- | :----------- | :------------------------------------------------------------- | :--------------------------------------------------------------------------- |
| `APP_NAME`                 | No           | `Nexora`                                                       | Application display name                                                     |
| `APP_ENV`                  | No           | `development`                                                  | `development`, `staging`, `production`, or `test`                            |
| `APP_VERSION`              | No           | `0.1.0`                                                        | API semantic version                                                         |
| `LOG_LEVEL`                | No           | `INFO`                                                         | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`                              |
| `API_HOST`                 | No           | `0.0.0.0`                                                      | Bind host                                                                    |
| `API_PORT`                 | No           | `8000`                                                         | Bind port                                                                    |
| `DATABASE_URL`             | Yes          | `postgresql+asyncpg://postgres:postgres@localhost:5432/nexora` | Auto-normalizes `postgres://` and `postgresql://` to `postgresql+asyncpg://` |
| `DB_POOL_SIZE`             | No           | `5`                                                            | SQLAlchemy async pool size                                                   |
| `DB_MAX_OVERFLOW`          | No           | `10`                                                           | SQLAlchemy overflow connections                                              |
| `DB_ECHO`                  | No           | `false`                                                        | SQL query echo (keep `false` in production)                                  |
| `QDRANT_URL`               | Yes          | `local`                                                        | `local` for embedded `./qdrant_data`, or Qdrant Cloud HTTPS URL              |
| `QDRANT_API_KEY`           | Cloud only   | `""`                                                           | Leave blank when `QDRANT_URL=local`                                          |
| `QDRANT_COLLECTION_NAME`   | No           | `nexora_chunks`                                                | Target Qdrant collection                                                     |
| `OPENROUTER_API_KEY`       | For `/query` | `""`                                                           | OpenRouter secret key                                                        |
| `OPENROUTER_BASE_URL`      | No           | `https://openrouter.ai/api/v1`                                 | OpenAI-compatible inference base URL                                         |
| `PRIMARY_LLM_MODEL`        | No           | `meta-llama/llama-3.3-70b-instruct:free`                       | Primary generation model                                                     |
| `FALLBACK_LLM_MODEL`       | No           | `qwen/qwen-2.5-72b-instruct:free`                              | Automatic fallback on primary model error                                    |
| `LLM_MAX_TOKENS`           | No           | `800`                                                          | Max completion output tokens                                                 |
| `DEMO_API_KEY`             | Yes          | `""`                                                           | Shared API key verified via `X-Demo-Key` (fails closed `503` if empty)       |
| `DEFAULT_DEPARTMENT`       | No           | `general`                                                      | Scope used when `X-Department` header is omitted                             |
| `ALLOWED_DEPARTMENTS`      | No           | `general,engineering,hr,finance,legal`                         | Comma-separated or JSON list of permitted departments                        |
| `CORS_ORIGINS`             | No           | `http://localhost:3000,http://localhost:5173`                  | Explicit allowed CORS origins                                                |
| `RATE_LIMIT_QUERY`         | No           | `5/minute`                                                     | SlowAPI limit on `POST /query`                                               |
| `RATE_LIMIT_INGEST`        | No           | `3/minute`                                                     | SlowAPI limit on `POST /ingest`                                              |
| `MAX_UPLOAD_SIZE_BYTES`    | No           | `2097152`                                                      | Max upload size (2 MB)                                                       |
| `ALLOWED_EXTENSIONS`       | No           | `.pdf,.docx,.txt,.md`                                          | Permitted upload extensions                                                  |
| `EMBEDDING_MODEL`          | No           | `BAAI/bge-small-en-v1.5`                                       | FastEmbed ONNX model                                                         |
| `EMBEDDING_DIMENSION`      | No           | `384`                                                          | Vector dimensionality                                                        |
| `RERANKER_MODEL`           | No           | `ms-marco-MiniLM-L-12-v2`                                      | FlashRank cross-encoder model                                                |
| `RERANKER_SCORE_THRESHOLD` | No           | `0.35`                                                         | Experimental refusal gate threshold                                          |

---

## API Reference & Examples

| Method & Path     | Auth         | Rate Limit | Description                                                                                                                                         |
| :---------------- | :----------- | :--------- | :-------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET /health`     | Public       | None       | Returns API readiness and PostgreSQL `SELECT 1` status (`ok` / `degraded`).                                                                         |
| `GET /auth-check` | `X-Demo-Key` | None       | Verifies API key and resolves `X-Department` scope.                                                                                                 |
| `POST /ingest`    | `X-Demo-Key` | `3/minute` | Validates, hashes, chunks, embeds, and indexes `.pdf`, `.docx`, `.txt`, `.md` (`<= 2 MB`). Returns `201` on new index or `200` if `already_exists`. |
| `GET /documents`  | `X-Demo-Key` | None       | Lists documents in caller's department (`?status=INDEXED&limit=50&offset=0`).                                                                       |
| `POST /query`     | `X-Demo-Key` | `5/minute` | Runs hybrid retrieval + RRF + FlashRank + refusal gate + OpenRouter grounded generation.                                                            |

### Quick `curl` Walkthrough

```bash
# 1. Health check (no auth required)
curl -i http://127.0.0.1:8000/health

# 2. Verify auth & department scope
curl -i \
  -H "X-Demo-Key: YOUR_DEMO_API_KEY" \
  -H "X-Department: engineering" \
  http://127.0.0.1:8000/auth-check

# 3. Ingest a runbook
curl -X POST http://127.0.0.1:8000/ingest \
  -H "X-Demo-Key: YOUR_DEMO_API_KEY" \
  -H "X-Department: engineering" \
  -F "file=@./runbook.md;type=text/markdown"

# 4. List department documents
curl \
  -H "X-Demo-Key: YOUR_DEMO_API_KEY" \
  -H "X-Department: engineering" \
  http://127.0.0.1:8000/documents

# 5. Ask a grounded question
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -H "X-Demo-Key: YOUR_DEMO_API_KEY" \
  -H "X-Department: engineering" \
  -d '{"question": "How is ERR-K8S-409 resolved?", "top_k": 4}'
```

**Example Grounded Response:**

```json
{
  "answer": "ERR-K8S-409 indicates a Helm release lock conflict from an interrupted upgrade; inspect release history and run helm rollback before retrying.",
  "citations": [
    {
      "document_id": "550e8400-e29b-41d4-a716-446655440000",
      "filename": "eng_incident_runbook.md",
      "chunk_uid": "550e8400-e29b-41d4-a716-446655440000:2",
      "page_number": null,
      "section_title": "Kubernetes Rollout Errors",
      "score": 0.9142
    }
  ],
  "retrieved_chunks": [...],
  "hallucination_guard_triggered": false,
  "model": "meta-llama/llama-3.3-70b-instruct:free",
  "request_id": "9f2a1d84e3f14a81b1a0c9f7e12d4b01"
}
```

---

## Optional Streamlit Demo UI

An optional single-file UI (`frontend/app.py`) is provided for interactive document uploads, department switching, and inspecting citation cards. Its dependencies (`streamlit`, `requests`) live exclusively in `requirements-dev.txt`.

```bash
pip install -r requirements-dev.txt
streamlit run frontend/app.py
```

---

## Testing & Offline RAGAS Evaluation

### Pytest Suite

All tests run deterministically in-memory (SQLite `aiosqlite` + boundary mocks/fakes) without external network dependencies:

```bash
pytest -v
```

- `tests/test_ingestion.py`: SHA-256 deduplication, department isolation, `> 2 MB` rejection (`413`), unsupported/spoofed file rejection (`400`), state machine transition sequence, and `FAILED` -> retry recovery.
- `tests/test_retrieval.py`: RRF score math (`1/(60 + rank)`), duplicate `chunk_uid` deduplication, empty/zero-score BM25 handling, refusal gate short-circuit before LLM invocation, and invalid citation stripping.
- `tests/test_security.py`: Cross-department retrieval isolation, JSON body `department` override rejection (`403`), fail-closed auth (`401`/`503`), XML tag escaping against prompt injection, and secret redaction in structured JSON logs.
- `tests/test_pipeline.py`: End-to-end `/ingest` -> `/documents` -> `/query` pipeline integration.

### Offline RAGAS Evaluation

`eval/dataset.json` contains 10 enterprise test cases spanning answerable policy questions, exact keyword/acronym lookups (`ERR-K8S-409`, `FIN-EXP-204`, `SOC2-CC6.1`), unanswerable prompts, and cross-department isolation probes.

```bash
pip install -r requirements-dev.txt
python scripts/evaluate.py \
  --api-url http://127.0.0.1:8000 \
  --dataset eval/dataset.json \
  --output eval/eval_results.json
```

`scripts/evaluate.py` evaluates responses with OpenRouter + FastEmbed and exports Faithfulness, Answer Relevancy, Context Precision, Context Recall, p95 latency, and refusal accuracy to `eval/eval_results.json`.

#### Measured Evaluation Results (10-Case Benchmark — `eval/dataset.json`)

Measured against the live full pipeline (**Hybrid Dense + BM25 + RRF + FlashRank + Refusal Gate**) using `scripts/evaluate.py` (`RERANKER_SCORE_THRESHOLD=0.35`, OpenRouter free-tier inference & evaluator):

**RAGAS Quality Metrics**

| Metric                | Measured Value | Notes                                                                 |
| :-------------------- | :------------- | :-------------------------------------------------------------------- |
| **Faithfulness**      | `1.0000`       | 100% of generated claims verified against retrieved chunks            |
| **Context Recall**    | `1.0000`       | 100% of ground-truth evidence retrieved                               |
| **Answer Relevancy**  | `0.9021`       | 90.2% relevance across answered queries                               |
| **Context Precision** | `null` (`N/A`) | Omitted due to free-tier evaluator JSON formatting on that sub-metric |

**Operational & Guardrail Metrics**

| Metric               | Measured Value           | Notes                                                                                               |
| :------------------- | :----------------------- | :-------------------------------------------------------------------------------------------------- |
| **Refusal Accuracy** | `0.8000`                 | 80% across the 10-case benchmark; 100% of unanswerable and cross-department isolation cases blocked |
| **Refusal Rate**     | `0.6000`                 | 60% refused across the mixed dataset (reflects conservative `0.35` threshold baseline)              |
| **Mean Latency**     | `7838.55 ms` (~7.84 s)   | End-to-end including OpenRouter free-tier inference                                                 |
| **P95 Latency**      | `24417.01 ms` (~24.42 s) | 95th percentile end-to-end latency under free-tier provider routing                                 |

**Pipeline Comparison Matrix**

| Metric                  | Dense Only         | Hybrid (Dense + BM25 + RRF) | Hybrid + FlashRank + Refusal Gate (Measured) |
| :---------------------- | :----------------- | :-------------------------- | :------------------------------------------- |
| Faithfulness            | _Not yet measured_ | _Not yet measured_          | **`1.0000`**                                 |
| Answer Relevancy        | _Not yet measured_ | _Not yet measured_          | **`0.9021`**                                 |
| Context Precision       | _Not yet measured_ | _Not yet measured_          | `null` (`N/A`)                               |
| Context Recall          | _Not yet measured_ | _Not yet measured_          | **`1.0000`**                                 |
| Mean / P95 Latency (ms) | _Not yet measured_ | _Not yet measured_          | **`7838.55` / `24417.01`**                   |
| Refusal Accuracy        | _Not yet measured_ | _Not yet measured_          | **`0.8000`**                                 |

---

## Docker & Render Deployment

### Local Docker Container

The multi-stage `Dockerfile` builds a lean `python:3.12-slim` image, excludes dev dependencies and `.env` via `.dockerignore`, runs as non-root user `nexora` (UID `10001`), and honors Render's `$PORT`:

```bash
docker build -t nexora-api .

# Run with local embedded Qdrant persisted in a named Docker volume
docker run --rm -p 8000:8000 --env-file .env -v nexora_qdrant:/app/qdrant_data nexora-api
```

### Render Blueprint (`render.yaml`)

1. Apply Alembic migrations against your hosted PostgreSQL database (`alembic upgrade head`) and push the repository to GitHub.
2. In Render Dashboard: **New +** -> **Blueprint** -> select the repository.
3. Configure the `sync: false` secrets in Render: `DATABASE_URL`, `QDRANT_URL` (Qdrant Cloud URL), `QDRANT_API_KEY`, `OPENROUTER_API_KEY`, `DEMO_API_KEY`, and `CORS_ORIGINS`.
4. Render builds the Docker image and polls `GET /health`.

---

## Operational Caveats & Scale Roadmap

### Current Operational Caveats

1. **512 MB RAM budget on Render Free:** FastEmbed (`bge-small-en-v1.5`) + FlashRank (`ms-marco-MiniLM-L-12-v2`) avoid PyTorch, yet combined RSS footprint during concurrent uploads should still be profiled under real traffic.
2. **Ephemeral disk with `QDRANT_URL=local`:** Local embedded Qdrant (`./qdrant_data`) is ideal for local development, but container restarts on Render free tier wipe local disk—use **Qdrant Cloud** in production.
3. **OpenRouter `:free` models:** Free model routes, rate limits, and availability can change upstream; both `PRIMARY_LLM_MODEL` and `FALLBACK_LLM_MODEL` are environment-configurable.
4. **Reranker threshold (`0.35`):** Treat `RERANKER_SCORE_THRESHOLD` as an empirical starting point requiring calibration against your domain dataset.

### Next-Step Architecture Evolutions

- **Scalable Lexical Search:** Replace per-query in-memory `BM25Okapi` corpus scoring (`app/services/retrieval.py`) with PostgreSQL `tsvector` + GIN indexes (or Qdrant sparse BM25 vectors) once chunk counts per department exceed tens of thousands.
- **Transactional Outbox & Background Workers:** Move ingestion parsing/embedding off the HTTP request lifecycle onto an async worker queue backed by a PostgreSQL outbox table for large multi-document batches.
- **Enterprise Auth & Distributed Rate Limits:** Replace `X-Demo-Key` with OIDC/JWT claims mapping users to multiple departments, and back SlowAPI with Redis when running multiple Uvicorn workers.
