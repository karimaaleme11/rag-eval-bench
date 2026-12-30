# rag-eval-bench

[![CI](https://github.com/karimaaleme11/rag-eval-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/karimaaleme11/rag-eval-bench/actions/workflows/ci.yml)

An open-source **Automated RAG Regression Testing, Hybrid Retrieval & Benchmarking Engine** built with FastAPI, PostgreSQL (`pgvector` HNSW + `tsvector` GIN), Redis, and a strict pytest CI quality gate.

## Architecture

```text
+-----------------------------------------------------------------------+
|                         Clients & CI Pipelines                        |
|      REST API (FastAPI)                  CLI (rag-eval-bench run)     |
+---------------+-----------------------------------+-------------------+
                |                                   |
                v                                   v
+-----------------------------------------------------------------------+
|                         Application & Domain                          |
|  - ingestion/  : PDF/MD/TXT extraction, SHA-256 dedup, sliding chunker|
|  - retrieval/  : Batched embeddings, RRF hybrid search, Redis cache   |
|  - evaluation/ : Recall@k, MRR, NDCG@k, faithfulness, A/B gate        |
+---------------+-----------------------------------+-------------------+
                |                                   |
                v                                   v
+-------------------------------+   +-----------------------------------+
|   PostgreSQL 16 (pgvector)    |   |              Redis                |
|  - HNSW vector_cosine_ops     |   |  - Retrieval cache (TTL)          |
|  - GIN tsvector full-text     |   |  - Auto-invalidation on ingest    |
|  - Eval runs & results audit  |   +-----------------------------------+
+-------------------------------+
```

## Quickstart

### 1. Local Installation & Test Suite

Requires Python 3.11+ (CI and Docker run Python 3.12).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Lint, strict type check, and deterministic test suite (>=85% coverage)
ruff check src tests
mypy src
pytest --cov=rag_eval_bench --cov-fail-under=85
```

### 2. Run the Full Stack with Docker Compose

```bash
docker compose up --build
```

Verify service readiness (`postgres` + `redis` latency probes):

```bash
curl http://localhost:8000/api/v1/health
```

### 3. Run the CLI Regression & A/B Evaluation Gate

Compare a candidate Hybrid RRF configuration against a Vector-Only baseline (exits non-zero on regression):

```bash
rag-eval-bench run \
  --dataset benchmarks/golden_qa.json \
  --config configs/hybrid.yaml \
  --baseline-config configs/vector_only.yaml
```

## Benchmark Comparison (Vector-Only vs. Hybrid RRF)

Run against `benchmarks/golden_qa.json` (50 FastAPI / PostgreSQL / Redis technical documentation questions):

| Retrieval Mode | Recall@5 | MRR | NDCG@5 | Citation Faithfulness | p95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Vector-Only (`configs/vector_only.yaml`) | `[ADD METRIC]` | `[ADD METRIC]` | `[ADD METRIC]` | `[ADD METRIC]` | `[ADD METRIC]` |
| Hybrid RRF (`configs/hybrid.yaml`) | `[ADD METRIC]` | `[ADD METRIC]` | `[ADD METRIC]` | `[ADD METRIC]` | `[ADD METRIC]` |

## Project Layout

- `src/rag_eval_bench/api/` — FastAPI service, health probes, `/ingest`, `/query`, `/evaluate`
- `src/rag_eval_bench/ingestion/` — Text extraction, SHA-256 deduplication, sentence-aware chunker
- `src/rag_eval_bench/db/` — `pgvector` schema, connection pool, transactional repository
- `src/rag_eval_bench/retrieval/` — Batched embeddings, RRF hybrid search, Redis cache
- `src/rag_eval_bench/evaluation/` — Retrieval/faithfulness metrics, A/B runner, CI gate
- `tests/` — Unit, parametrized edge-case, and mocked integration tests

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup and PR quality gates.
