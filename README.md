<div align="center">

# rag-eval-bench

**Automated RAG Regression Testing, Hybrid Retrieval & Benchmarking Engine**

[![CI](https://github.com/karimaaleme11/rag-eval-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/karimaaleme11/rag-eval-bench/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL pgvector](https://img.shields.io/badge/PostgreSQL-pgvector%20HNSW-4169E1?logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)
[![Redis](https://img.shields.io/badge/Redis-Retrieval%20Cache-DC382D?logo=redis&logoColor=white)](https://redis.io/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Tests](https://img.shields.io/badge/pytest-53%20passed%20%7C%2088.13%25%20cov-10B981)](#verified-smoke-test-results)

[Quickstart](#quickstart) •
[Architecture](#architecture) •
[Workbench UI](#interactive-workbench-ui) •
[API Contracts](#api-contracts) •
[Evaluation & CI Gate](#evaluation--ci-gate) •
[Benchmarks](#benchmarks)

</div>

---

## Why `rag-eval-bench`?

Most RAG failures are silent: a chunking tweak drops recall, an embedding change breaks exact keyword matches, or an LLM hallucinates citations without failing a unit test. `rag-eval-bench` turns RAG quality into a deterministic, observable engineering pipeline:

- **Separates retrieval misses from generation failures:** Measures `Recall@k`, `MRR`, and `NDCG@k` independently from inline `[chunk_id]` citation faithfulness and `INSUFFICIENT_CONTEXT` abstention.
- **Enforces CI regression gates:** Runs A/B comparisons (e.g., `vector_only` vs. `hybrid_rrf`) via CLI or API and exits with code `1` if accuracy regresses or `p95` latency breaches thresholds.
- **Verifies production ingestion & caching:** Guarantees idempotent SHA-256 document deduplication, atomic PostgreSQL transactions, and automatic Redis cache invalidation on new document uploads.

---

## Architecture

```mermaid
flowchart LR
    UI["Client / Workbench (/ui) & CLI"] --> API["FastAPI Service (/api/v1/*)"]
    API --> ING["Ingestion (PDF/MD/TXT, SHA-256, Chunker)"]
    API --> RET["Hybrid Retrieval (Embeddings + RRF)"]
    API --> EVAL["Evaluation Harness & CI Gate"]
    ING --> PG[("PostgreSQL 16 (pgvector HNSW + tsvector GIN)")]
    RET --> PG
    RET <--> REDIS[("Redis Cache (TTL + Ingest Invalidation)")]
    EVAL --> PG
```

---

## Interactive Workbench (`/ui`)

`rag-eval-bench` ships with a self-contained developer workbench at **`http://localhost:8000/ui`** (no Node build step required), alongside the interactive OpenAPI reference at **`/docs`**:

- **01 · Ingest Studio:** Drag-and-drop `.txt`, `.md`, or `.pdf` upload with optional JSON metadata, `NEW DOCUMENT` vs. `DEDUPLICATED` SHA-256 status badge, copyable `document_id` / `content_hash`, and clear `400`/`413`/`415`/`422` validation states.
- **02 · Grounded Query & Cache Lab:** Side-by-side grounded answer with clickable `[chunk_id]` citation chips, RRF similarity scores, and a `CACHE HIT` vs. `CACHE MISS` telemetry panel (`retrieval_ms`, `generation_ms`, `total_ms`).
- **03 · Eval & Gate Inspector:** Run single or A/B baseline evaluations directly in the browser, inspect `Recall@K`, `MRR`, `NDCG@K`, `Faithfulness`, and `p95` latency deltas, and view the `PASS` vs. `CI REGRESSION GATE: FAIL (exit 1)` verdict.

---

## Quickstart

Requires Python 3.11+ (CI and Docker run Python 3.12).

### 1. Start the Full Stack (Docker Compose)

```bash
docker compose up -d --build
```

### 2. Verify Readiness (`postgres` + `redis` Latency Probes)

```bash
curl -i --retry 10 --retry-all-errors --retry-delay 1 http://localhost:8000/api/v1/health
```

Open the workbench at **`http://localhost:8000/ui`** (or OpenAPI at `http://localhost:8000/docs`).

### 3. Smoke-Test Ingest & Grounded Query

```bash
# 1. Ingest a document (run twice to verify SHA-256 deduplication)
curl -X POST http://localhost:8000/api/v1/documents/ingest \
  -F "file=@README.md" \
  -F 'metadata={"source":"quickstart"}'

# 2. Query twice to observe CACHE MISS -> CACHE HIT speedup
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question":"How does rag-eval-bench deduplicate documents?"}'
```

<details>
<summary>Local Python setup & offline test suite (without Docker)</summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

ruff check src tests
mypy src
pytest --cov=rag_eval_bench --cov-fail-under=85
```

</details>

---

## API Contracts

| Method & Path | Purpose | Key Response Fields |
| :--- | :--- | :--- |
| `GET /api/v1/health` | Liveness & readiness probe for Postgres + Redis | `status`, `components.{postgres,redis}.{status,latency_ms}` |
| `POST /api/v1/documents/ingest` | Extract, SHA-256 deduplicate, chunk & embed `.txt`/`.md`/`.pdf` | `document_id`, `content_hash`, `chunk_count`, `deduplicated` |
| `POST /api/v1/query` | Hybrid RRF search + grounded Q&A with `[chunk_id]` citations | `answer`, `cited_chunk_ids`, `similarity_scores`, `cache_hit`, `*_ms` |
| `POST /api/v1/evaluate` | Run golden dataset evaluation & optional A/B comparison | `summary` (`mean_recall_at_k`, `mean_mrr`, `passed_gate`), `ab_comparison` |
| `GET /ui` | Self-contained developer & evaluation workbench UI | HTML workbench (`200 OK`) |
| `GET /docs` | Interactive Swagger / OpenAPI documentation | OpenAPI UI (`200 OK`) |

---

## Evaluation & CI Gate

Run the A/B regression gate against the Docker stack (mounting `benchmarks/` and `configs/` read-only):

```bash
docker compose run --rm --no-deps \
  -v "$PWD/benchmarks:/app/benchmarks:ro" \
  -v "$PWD/configs:/app/configs:ro" \
  -w /app api \
  rag-eval-bench run \
    --dataset benchmarks/golden_qa.json \
    --config configs/hybrid.yaml \
    --baseline-config configs/vector_only.yaml
```

The CLI exits `0` when all quality thresholds pass and `1` when accuracy drops below `min_recall_at_k` / `min_mrr` / `min_faithfulness` or regresses against the baseline.

---

## Benchmarks

Evaluated against `benchmarks/golden_qa.json` (50 FastAPI / PostgreSQL / Redis questions) once the corpus is seeded:

| Retrieval Mode | Recall@5 | MRR | NDCG@5 | Faithfulness | p95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Vector-Only (`configs/vector_only.yaml`) | `[PENDING — run against golden corpus]` | `[PENDING — run against golden corpus]` | `[PENDING — run against golden corpus]` | `[PENDING — run against golden corpus]` | `[PENDING — run against golden corpus]` |
| Hybrid RRF (`configs/hybrid.yaml`) | `[PENDING — run against golden corpus]` | `[PENDING — run against golden corpus]` | `[PENDING — run against golden corpus]` | `[PENDING — run against golden corpus]` | `[PENDING — run against golden corpus]` |

### Verified Smoke-Test Results

Observed directly from local CI gates and the live `docker compose` stack (`postgres` + `redis` + `api`):

- **Deterministic QA Suite:** `53 passed` in `1.06s–1.28s` with `88.13%` line coverage (`ruff check src tests` and `mypy src` strict mode passing).
- **Idempotent Persistence:** Uploading `/tmp/sample_rag.md` returned `deduplicated: false` on first upload, `deduplicated: true` on re-upload, and `deduplicated: true` with the same `document_id` after `docker compose restart api`.
- **Redis Cache Speedup & Invalidation:** Repeating `POST /api/v1/query` dropped retrieval latency from `18.53 ms` (`cache_hit: false`) to `0.67 ms` (`cache_hit: true`), and automatically invalidated to `cache_hit: false` (`3.34 ms`) after ingesting a new document.
- **Validation & Error Handling:** Verified HTTP `400` on empty/corrupted files, `413` on oversized uploads, `415` on unsupported extensions, and `422` on malformed metadata/queries.

---

## Project Structure

```text
rag-eval-bench/
├── benchmarks/golden_qa.json          # 50-question golden evaluation dataset
├── configs/                           # hybrid.yaml & vector_only.yaml gate configs
├── docker/Dockerfile                  # Multi-stage non-root Python 3.12 image
├── docker-compose.yml                 # api + pgvector/pgvector:pg16 + redis
├── .github/workflows/ci.yml           # ruff, mypy, pytest --cov-fail-under=85
├── src/rag_eval_bench/
│   ├── api/
│   │   ├── main.py                    # App factory, lifespan, request-ID middleware, /health
│   │   ├── routes_ingest.py           # POST /api/v1/documents/ingest
│   │   ├── routes_query.py            # POST /api/v1/query
│   │   ├── routes_eval.py             # POST /api/v1/evaluate
│   │   ├── routes_ui.py               # GET /ui & / redirect
│   │   └── static/                    # Self-contained HTML/CSS/JS workbench
│   ├── core/                          # pydantic-settings config & JSON logging
│   ├── db/                            # schema.sql, AsyncConnectionPool, repository
│   ├── ingestion/                     # PDF/MD/TXT extractor, SHA-256, sliding chunker
│   ├── retrieval/                     # Batched embeddings, RRF hybrid search, generator, Redis cache
│   ├── evaluation/                    # Recall@k, MRR, NDCG@k, faithfulness, A/B runner
│   └── cli.py                         # rag-eval-bench run CLI entrypoint
└── tests/                             # Unit, parametrized, and TestClient integration tests
```

---

## Local-First Design & Optional Staging Notes

`http://localhost:8000/ui` is the default target so any developer or reviewer can reproduce the full `pgvector` + Redis + FastAPI stack locally with a single `docker compose up -d --build` command and zero cloud credentials.

Before exposing this service on a public host or staging environment:
- Place the API behind a TLS-terminating reverse proxy (e.g., Caddy, Nginx, or cloud ALB) and add authentication + rate limiting.
- Override default `POSTGRES_PASSWORD`, set `ENVIRONMENT=prod`, and supply `EMBEDDING_API_URL` / `EMBEDDING_API_KEY` and `LLM_API_URL` / `LLM_API_KEY` via environment secrets rather than defaults.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, quality gates, and PR expectations.
