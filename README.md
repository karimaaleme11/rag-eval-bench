<div align="center">

<br/>

# `rag-eval-bench`

### Retrieval-Augmented Generation, Treated Like Production Infrastructure.

An open-source **RAG evaluation workbench, hybrid retrieval engine, and CI regression gate** built on FastAPI, PostgreSQL (`pgvector` + `tsvector`), and Redis.

<br/>

[![CI](https://github.com/karimaaleme11/rag-eval-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/karimaaleme11/rag-eval-bench/actions/workflows/ci.yml)
&nbsp;&nbsp;·&nbsp;&nbsp;
`Python 3.11+` &nbsp;·&nbsp; `FastAPI` &nbsp;·&nbsp; `pgvector HNSW` &nbsp;·&nbsp; `Redis` &nbsp;·&nbsp; `53 tests · 88.13% cov`

<br/>

[Quickstart](#quickstart) &nbsp;&nbsp;|&nbsp;&nbsp;
[Architecture](#architecture) &nbsp;&nbsp;|&nbsp;&nbsp;
[Workbench `/ui`](#the-workbench-ui) &nbsp;&nbsp;|&nbsp;&nbsp;
[CI Gate](#ci-regression-gate) &nbsp;&nbsp;|&nbsp;&nbsp;
[Benchmarks](#benchmarks)

<br/>

</div>

---

<table>
<tr>
<td width="33%" valign="top">

### `01` · Deterministic Ingest
- Extracts & normalizes `.pdf`, `.md`, and `.txt`
- **SHA-256** content hashing for idempotent re-uploads
- Sentence-aware sliding chunker with exact `start_char` / `end_char` offsets

</td>
<td width="33%" valign="top">

### `02` · Hybrid RRF & Cache
- Concurrent **dense cosine** (`pgvector` HNSW) + **full-text** (`tsvector` GIN)
- **Reciprocal Rank Fusion** (`1 / (60 + rank)`)
- Redis TTL cache with automatic invalidation on new document ingest

</td>
<td width="33%" valign="top">

### `03` · CI Regression Gate
- Separates retrieval (`Recall@k`, `MRR`, `NDCG@k`) from citation faithfulness
- Enforces inline `[chunk_id]` grounding or `INSUFFICIENT_CONTEXT`
- Exits `1` in CI on threshold or A/B regression

</td>
</tr>
</table>

---

## Architecture

```mermaid
flowchart LR
    subgraph Clients["Clients & CI"]
        UI["Workbench UI (/ui)"]
        CLI["CLI Gate (rag-eval-bench run)"]
    end

    subgraph App["FastAPI Service (/api/v1/*)"]
        ING["Ingest & Chunker"]
        RET["Hybrid RRF & Generator"]
        EVAL["Eval & A/B Runner"]
    end

    subgraph Data["Storage & Cache Plane"]
        PG[("PostgreSQL 16\npgvector HNSW + GIN")]
        RD[("Redis\nTTL + Ingest Invalidation")]
    end

    UI --> ING & RET & EVAL
    CLI --> EVAL
    ING --> PG
    ING -. "invalidate_all()" .-> RD
    RET --> PG
    RET <--> RD
    EVAL --> PG
```

---

## The Workbench (`/ui`)

Instead of raw Swagger forms, `rag-eval-bench` serves a self-contained dark-slate evaluation workbench at **`http://localhost:8000/ui`** (zero Node build step required), with OpenAPI docs available at `/docs`.

| Workspace | What You Can Inspect |
| :--- | :--- |
| **01 · Ingest Studio** | Drag-and-drop `.txt`/`.md`/`.pdf` upload, JSON metadata tags, `NEW DOCUMENT` vs. `DEDUPLICATED` SHA-256 badge, copyable `document_id`, and `400`/`413`/`415`/`422` validation states. |
| **02 · Grounded Query & Cache Lab** | Side-by-side grounded answer with clickable `[chunk_id]` citation chips, RRF score breakdown, and live `CACHE HIT` vs. `CACHE MISS` latency telemetry. |
| **03 · Eval & Gate Inspector** | Run single or A/B baseline comparisons in-browser, inspect `Recall@K`, `MRR`, `NDCG@K`, `Faithfulness`, and `p95` deltas, and view the `PASS` / `FAIL (exit 1)` verdict. |

---

## Quickstart

> Requires **Python 3.11+** (Docker and GitHub Actions run Python 3.12).

```bash
# 1. Start PostgreSQL (pgvector), Redis, and the FastAPI service
docker compose up -d --build

# 2. Verify live readiness (Postgres + Redis latency probes)
curl -i --retry 10 --retry-all-errors --retry-delay 1 http://localhost:8000/api/v1/health
```

Open **`http://localhost:8000/ui`** in your browser, or run a quick ingest + query smoke test:

```bash
curl -X POST http://localhost:8000/api/v1/documents/ingest \
  -F "file=@README.md" \
  -F 'metadata={"source":"quickstart"}'

curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question":"How does rag-eval-bench deduplicate documents?"}'
```

<details>
<summary><b>Local Python Setup & Offline Quality Gates</b> (without Docker)</summary>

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

## CI Regression Gate

Run an A/B comparison (`hybrid_rrf` vs. `vector_only`) against `benchmarks/golden_qa.json`:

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

The CLI exits **`0`** when all thresholds pass, and **`1`** if `Recall@k`, `MRR`, or `Faithfulness` drops below `configs/hybrid.yaml` thresholds or regresses against the baseline.

---

## Benchmarks

> [!NOTE]
> **Verified Smoke-Test Results (Live Docker Stack & CI):**
> - **Test Suite:** `53 passed` in `1.06s–1.28s` · `88.13%` coverage · `ruff` & strict `mypy` passing
> - **Idempotent Persistence:** Identical upload returned `deduplicated: false` -> `true` with the same `document_id`, persisting across `docker compose restart api`
> - **Redis Cache Speedup:** Retrieval latency dropped from **`18.53 ms`** (`cache_hit: false`) to **`0.67 ms`** (`cache_hit: true`), and invalidated automatically on new document ingest (`3.34 ms` miss)
> - **Error Contracts:** Verified HTTP `400` (empty/corrupted), `413` (oversized), `415` (unsupported extension), and `422` (malformed metadata/query)

Golden corpus benchmark (`benchmarks/golden_qa.json`, 50 questions — pending seeded corpus run):

| Retrieval Mode | Recall@5 | MRR | NDCG@5 | Faithfulness | p95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Vector-Only (`configs/vector_only.yaml`) | `[PENDING — run against golden corpus]` | `[PENDING — run against golden corpus]` | `[PENDING — run against golden corpus]` | `[PENDING — run against golden corpus]` | `[PENDING — run against golden corpus]` |
| Hybrid RRF (`configs/hybrid.yaml`) | `[PENDING — run against golden corpus]` | `[PENDING — run against golden corpus]` | `[PENDING — run against golden corpus]` | `[PENDING — run against golden corpus]` | `[PENDING — run against golden corpus]` |

---

<details>
<summary><b>API Contracts</b></summary>

| Method & Path | Purpose | Key Response Fields |
| :--- | :--- | :--- |
| `GET /api/v1/health` | Liveness & readiness probe for Postgres + Redis | `status`, `components.{postgres,redis}.{status,latency_ms}` |
| `POST /api/v1/documents/ingest` | Extract, SHA-256 deduplicate, chunk & embed `.txt`/`.md`/`.pdf` | `document_id`, `content_hash`, `chunk_count`, `deduplicated` |
| `POST /api/v1/query` | Hybrid RRF search + grounded Q&A with `[chunk_id]` citations | `answer`, `cited_chunk_ids`, `similarity_scores`, `cache_hit`, `*_ms` |
| `POST /api/v1/evaluate` | Run golden dataset evaluation & optional A/B comparison | `summary` (`mean_recall_at_k`, `mean_mrr`, `passed_gate`), `ab_comparison` |
| `GET /ui` | Self-contained developer & evaluation workbench UI | HTML workbench (`200 OK`) |
| `GET /docs` | Interactive Swagger / OpenAPI documentation | OpenAPI UI (`200 OK`) |

</details>

<details>
<summary><b>Project Structure</b></summary>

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

</details>

<details>
<summary><b>Local-First Design & Optional Staging Notes</b></summary>

`http://localhost:8000/ui` is the default reproducibility target so anyone can run the full `pgvector` + Redis + FastAPI stack locally with `docker compose up -d --build` and zero cloud credentials.

Before deploying to a public host or staging environment:
- Terminate TLS behind a reverse proxy (Caddy, Nginx, or cloud ALB) and enable authentication + rate limiting.
- Override default `POSTGRES_PASSWORD`, set `ENVIRONMENT=prod`, and inject `EMBEDDING_API_URL` / `EMBEDDING_API_KEY` and `LLM_API_URL` / `LLM_API_KEY` via secrets.

</details>

---

<div align="center">

See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, quality gates, and PR expectations.

</div>
