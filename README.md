# Nexora — Enterprise Hybrid RAG Platform

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.41-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20Store-DC244C)](https://qdrant.tech/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Live Demo](https://img.shields.io/badge/Live%20App-Render-46E3B7?logo=render&logoColor=black)](https://nexora-enterprise-rag-platform.onrender.com)

**Nexora** is a multi-tenant, department-isolated Retrieval-Augmented Generation (RAG) platform built with **FastAPI**, **async PostgreSQL (SQLAlchemy 2.0 + Alembic)**, **Qdrant**, **FastEmbed**, **BM25 + Reciprocal Rank Fusion (RRF)**, **FlashRank**, **OpenRouter**, and a **Streamlit** workspace.

It solves the real production failure modes that break basic RAG prototypes: dual-write drift between SQL and vector stores, poor recall on exact error codes/acronyms, cross-department data leakage, prompt injection hidden in documents, and hallucinated citations.

- **Live Web UI:** [nexora-enterprise-rag-platform.onrender.com](https://nexora-enterprise-rag-platform.onrender.com)
- **Interactive Swagger API Docs:** [`/docs`](https://nexora-enterprise-rag-platform.onrender.com/docs)
- **Health Check:** [`/health`](https://nexora-enterprise-rag-platform.onrender.com/health) *(Render free tier cold starts can take ~30–50s on the first request)*

---

## How It Works

A single container runs **Nginx** on `$PORT` in front of **Streamlit** (`127.0.0.1:8501`) and **FastAPI** (`127.0.0.1:8000`):

```mermaid
flowchart TD
    User[Browser / API Client] --> Nginx[Nginx Reverse Proxy on $PORT]
    Nginx -->|"/ (UI & WebSockets)"| UI[Streamlit Workspace :8501]
    UI -->|Internal Loopback| API[FastAPI Backend :8000]
    Nginx -->|"/health /auth-check /ingest /documents /query /docs"| API

    API --> Auth[X-Demo-Key + X-Department Scope + Optional X-Admin-Key]

    Auth -->|POST /ingest| Val[2MB Stream Check + MIME/Magic Bytes + SHA-256 Dedup]
    Val --> Parse[PDF / DOCX / TXT / MD Parsers]
    Parse --> Chunk[SemanticChunker via FastEmbed Singleton]
    Chunk --> PG[(PostgreSQL: documents & chunk_store)]
    Chunk --> Qdrant[(Qdrant: 384-dim bge-small-en-v1.5)]

    Auth -->|POST /query| Ret[Hybrid Retrieval]
    Ret --> Dense[Qdrant Dense Search - Top 10, Department Filter]
    Ret --> BM25[PostgreSQL BM25Okapi - Top 10, INDEXED & Department Filter]
    Dense --> RRF[Reciprocal Rank Fusion k=60 - Top 8]
    BM25 --> RRF
    RRF --> RR[FlashRank ms-marco-MiniLM-L-12-v2 - Top 4]
    RR --> Gate{Top Score >= Threshold?}
    Gate -- No --> Refuse[Short-Circuit Refusal before LLM]
    Gate -- Yes --> LLM[XML-Escaped Context + OpenRouter Primary/Fallback]
    LLM --> Cit[Post-Generation chunk_uid Citation Validator]
    Cit --> Resp[Grounded Answer + Verified Citations]
```

### Core Engineering Highlights
- **Recoverable Dual-Store Ingestion (`app/services/ingestion.py`):** Tracks explicit lifecycle states (`PENDING -> PARSED -> CHUNKS_STORED -> VECTORS_UPSERTED -> INDEXED | FAILED`), deduplicates by `(sha256_hash, department)`, and uses deterministic `uuid5` Qdrant point IDs for idempotent retries.
- **Hybrid Retrieval + RRF (`app/services/retrieval.py`):** Fuses Qdrant semantic search with PostgreSQL `BM25Okapi` lexical search (`k=60`) so both conceptual queries and exact identifiers (`ERR-K8S-409`, `FIN-EXP-204`, `SOC2-CC6.1`) rank accurately.
- **FlashRank Reranking & Refusal Gate (`app/services/reranking.py`):** Cross-encoder reranks top 8 fused chunks down to `min(top_k, 4)`. Weak evidence short-circuits before calling OpenRouter (`hallucination_guard_triggered: true`).
- **Low-RAM ONNX Singletons (`app/services/embeddings.py`):** Reuses one lifespan-managed FastEmbed ONNX instance across chunking and querying (no PyTorch dependency).
- **Security & Public Demo Protection (`app/core/security.py`, `app/services/generation.py`):**
  - Constant-time `X-Demo-Key` verification (fails closed `503` if `DEMO_API_KEY` is unset).
  - Strict backend `X-Department` isolation (`403` on JSON body department override).
  - Optional `ADMIN_API_KEY` (`X-Admin-Key`) so public deployments can allow read/query access via `NEXORA_DEMO_KEY` while locking `POST /ingest` and `DELETE /documents/{document_id}` to admins.
  - XML-escaped `<context_passages>` delimiters, secret-redacting JSON logs, and post-LLM `chunk_uid` citation validation.

---

## Measured Evaluation Results

Evaluated against a running pipeline using `scripts/evaluate.py` and the 10-case dataset in `eval/dataset.json` (covering answerable policies, exact error/control codes, unanswerable prompts, and cross-department probes — recorded in `eval/eval_results.json` with `evaluator_llm: "openrouter/free"`, `reranker_score_threshold: 0.01`, and `ragas_evaluated_samples: 4`):

| Category | Metric | Measured Result | Notes |
| :--- | :--- | :--- | :--- |
| **RAGAS Quality** | **Faithfulness** | `1.0000` | 100% of claims verified against retrieved chunks |
| **RAGAS Quality** | **Context Recall** | `1.0000` | 100% of ground-truth evidence retrieved |
| **RAGAS Quality** | **Answer Relevancy** | `0.9021` | 90.2% relevance across answered samples |
| **RAGAS Quality** | **Context Precision** | `null` (`N/A`) | Free-tier evaluator JSON formatting failure on that sub-metric |
| **Guardrails** | **Refusal Accuracy** | `0.8000` | 80% overall; 100% of unanswerable & cross-department probes blocked |
| **Guardrails** | **Refusal Rate** | `0.6000` | 60% refused across the 10-case benchmark |
| **Latency** | **Mean / P95** | `7838.55 ms` / `24417.01 ms` | End-to-end latency under OpenRouter free-tier routing |

---

## Run Locally (Python 3.12)

### 1. Install Dependencies & Configure `.env`

**Windows (PowerShell):**
```powershell
git clone https://github.com/Bharat-Kolhe/nexora-enterprise-rag-platform.git
cd nexora-enterprise-rag-platform

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt

Copy-Item .env.example .env
```

**macOS / Linux:**
```bash
git clone https://github.com/Bharat-Kolhe/nexora-enterprise-rag-platform.git
cd nexora-enterprise-rag-platform

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

cp .env.example .env
```

Edit `.env` and set at least:
- `DATABASE_URL` — PostgreSQL URL (`postgresql+asyncpg://...`; add `?ssl=require` for Neon).
- `QDRANT_URL` — `local` (embedded `./qdrant_data`) or Qdrant Cloud HTTPS URL (+ `QDRANT_API_KEY`).
- `OPENROUTER_API_KEY` — required for `POST /query`.
- `DEMO_API_KEY` — shared key for `X-Demo-Key` authentication.
- *(Optional)* `ADMIN_API_KEY` — if set, `POST /ingest` and `DELETE /documents/{document_id}` also require `X-Admin-Key`.

### 2. Initialize Database Schema

Run the Alembic migration (creates `documents` and `chunk_store` tables):
```powershell
alembic upgrade head
```
*(If pointing at an existing database that already has these tables without an `alembic_version` row, run `alembic stamp head` once instead.)*

### 3. Start Backend & Streamlit UI

Open two terminals with `.venv` activated:

**Terminal 1 — FastAPI Backend:**
```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
OpenAPI docs: `http://127.0.0.1:8000/docs`

**Terminal 2 — Streamlit Workspace:**
```powershell
streamlit run frontend/app.py
```

---

## API Reference & Quick Examples

| Method & Path | Auth | Rate Limit | Description |
| :--- | :--- | :--- | :--- |
| `GET /health` | Public | — | API readiness and PostgreSQL `SELECT 1` status (`ok` / `degraded`) |
| `GET /auth-check` | `X-Demo-Key` | — | Verifies key, `X-Department` scope, and whether `X-Admin-Key` is required/unlocked |
| `POST /ingest` | `X-Demo-Key` (+ `X-Admin-Key` if set) | `3/minute` | Uploads, validates (`<= 2 MB`), chunks, embeds, and indexes `.pdf`, `.docx`, `.txt`, `.md` |
| `GET /documents` | `X-Demo-Key` | — | Lists department documents (`?status=INDEXED&limit=50&offset=0`) |
| `DELETE /documents/{document_id}` | `X-Demo-Key` (+ `X-Admin-Key` if set) | — | Removes document points from Qdrant and rows from PostgreSQL |
| `POST /query` | `X-Demo-Key` | `5/minute` | Runs hybrid retrieval + RRF + FlashRank + refusal gate + grounded LLM generation |

```bash
# 1. Health check
curl -i http://127.0.0.1:8000/health

# 2. Ingest a sample document into engineering
curl -X POST http://127.0.0.1:8000/ingest \
  -H "X-Demo-Key: YOUR_DEMO_API_KEY" \
  -H "X-Admin-Key: YOUR_ADMIN_API_KEY" \
  -H "X-Department: engineering" \
  -F "file=@./eval/corpus/eng_incident_runbook.md;type=text/markdown"

# 3. Query with grounded citations
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -H "X-Demo-Key: YOUR_DEMO_API_KEY" \
  -H "X-Department: engineering" \
  -d '{"question": "How is ERR-K8S-409 resolved?", "top_k": 4}'
```

---

## Testing & Offline RAGAS Evaluation

**Unit & Integration Tests** *(in-memory SQLite + mocks, no network required)*:
```powershell
pytest -v
```

**Offline RAGAS Evaluation** *(requires running API with `eval/corpus/` ingested into matching departments: `engineering`, `finance`, `hr`, `legal`)*:
```powershell
python scripts/evaluate.py --api-url http://127.0.0.1:8000 --dataset eval/dataset.json --output eval/eval_results.json
```

---

## Docker & Render Deployment

### Local Single-Container Docker Run
The [Dockerfile](./Dockerfile) builds a non-root multi-stage image running **Nginx + FastAPI + Streamlit** via [deploy/start.sh](./deploy/start.sh):

```bash
docker build -t nexora-platform .
docker run --rm -p 8000:8000 --env-file .env -v nexora_qdrant:/app/qdrant_data nexora-platform
```
- UI: `http://127.0.0.1:8000/`
- Swagger Docs: `http://127.0.0.1:8000/docs`

### Render Deployment (`render.yaml`)
1. Run `alembic upgrade head` against your hosted PostgreSQL database (e.g., Neon).
2. Deploy via **Render Blueprint** (`render.yaml`) or a **Docker Web Service** with `healthCheckPath: /health`.
3. Configure these environment variables in Render:
   - `DATABASE_URL` (PostgreSQL URL with `?ssl=require` if Neon)
   - `QDRANT_URL` & `QDRANT_API_KEY` (use **Qdrant Cloud** — local disk is ephemeral on Render free tier)
   - `OPENROUTER_API_KEY`
   - `DEMO_API_KEY` (e.g., a dedicated demo key)
   - `NEXORA_DEMO_KEY` (set equal to `DEMO_API_KEY` so the UI opens in instant public demo mode)
   - `ADMIN_API_KEY` (private key required for `POST /ingest` and `DELETE /documents/{id}`)
   - `NEXORA_API_URL=http://127.0.0.1:8000`
   - `CORS_ORIGINS` (your Render origin, e.g., `https://nexora-enterprise-rag-platform.onrender.com`)

---

## Key Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DATABASE_URL` | `postgresql+asyncpg://postgres:postgres@localhost:5432/nexora` | Async PostgreSQL connection string |
| `QDRANT_URL` / `QDRANT_API_KEY` | `""` (`local` in `.env.example`) | `local` for `./qdrant_data` or Qdrant Cloud URL + key |
| `OPENROUTER_API_KEY` | `""` | OpenRouter API key for `/query` |
| `PRIMARY_LLM_MODEL` | `meta-llama/llama-3.3-70b-instruct:free` | Primary OpenRouter model |
| `FALLBACK_LLM_MODEL` | `qwen/qwen-2.5-72b-instruct:free` | Automatic fallback model |
| `DEMO_API_KEY` | `""` | Required `X-Demo-Key` (fails closed `503` if empty) |
| `ADMIN_API_KEY` | `""` | Optional `X-Admin-Key` protecting ingest & delete routes |
| `NEXORA_DEMO_KEY` | `""` | Optional UI env var to auto-authenticate public demo sessions |
| `RERANKER_SCORE_THRESHOLD` | `0.35` | FlashRank minimum score before triggering refusal gate |

See [.env.example](./.env.example) for the full configuration reference.

---

## Repository Layout

```text
├── app/
│   ├── api/routes/         # health.py, documents.py (/ingest, /documents, DELETE), query.py
│   ├── core/               # config.py, security.py, middleware.py, exceptions.py, logging.py
│   ├── db/                 # models.py (Document, ChunkStore), session.py
│   ├── schemas/            # Pydantic v2 API contracts
│   └── services/           # parsing, chunking, embeddings, ingestion, retrieval, reranking, generation
├── deploy/                 # nginx.conf.template and start.sh for single-container Render deploy
├── eval/                   # dataset.json, eval_results.json, and 5-doc eval/corpus/
├── frontend/               # Streamlit workspace (app.py)
├── migrations/             # Async Alembic setup + c7412d6fb684_init_tables.py
├── scripts/                # evaluate.py (offline RAGAS benchmark runner)
├── tests/                  # Pytest suite (ingestion, retrieval, security, end-to-end pipeline)
├── Dockerfile              # Non-root multi-stage build (FastAPI + Streamlit + Nginx)
├── render.yaml             # Render Blueprint configuration
├── requirements.txt        # Runtime dependencies (API + Streamlit)
└── requirements-dev.txt    # Dev, testing (pytest), and evaluation (ragas) dependencies
```

## License

Licensed under the [MIT License](./LICENSE).
