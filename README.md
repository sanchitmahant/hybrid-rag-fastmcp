# Hybrid RAG, Stage-2 Reranker & FastMCP Server

**Production Retrieval-Augmented Generation, Stage-2 Proximity Reranking, Prompt-Injection/PII Guardrails, Bounded Plan-Retrieve-Critique Graph, and 32-Case Golden Evaluation Harness.**

> Live Workbench: [https://hybrid-rag-fastmcp.vercel.app](https://hybrid-rag-fastmcp.vercel.app)

![Hybrid RAG & FastMCP Live Preview](assets/demo.gif)

---

## Architecture Overview

```
Query ──▶ [ Guardrail Firewall: Injection Scan + Luhn/UK-Phone PII Redaction ]
             │
             ▼
      [ Stage-1 Hybrid Index: Okapi BM25 + 3-Gram Subword Cosine ──▶ RRF (k=60) ]
             │
             ├── Below grounding floor / single-word OOD collision ──▶ FAIL_CLOSED_ABSTAINED
             ▼
      [ Stage-2 Cross-Signal Reranker: 0.45*RRF + 0.35*IDF_Coverage + 0.20*Bigram_Proximity ]
             │
             ▼
      [ Evaluator-Optimizer Synthesis: Gemini/Groq Grounded ──▶ Numeric Provenance Gate ]
             │
             ├── Hallucinated metric detected ──▶ FALLBACK_EXTRACTIVE_UNGROUNDED_LLM (Never Ships)
             ▼
      Structured JSON Trace + Citations (`trace_id`, `ragas`, `/eval/latest`) + FastMCP Tools
```

---

## Anthropic "Building Effective Agents" Pattern Alignment

- **Routing (`POST /router/select`)**: Deterministic SLA router evaluates prompt complexity, tool requirements, latency ceiling, and cost cap across classifier, LPU realtime, and frontier reasoning tiers — failing closed (`NO_MODEL_MEETS_CONSTRAINTS`) rather than silently blowing SLAs.
- **Evaluator-Optimizer (`POST /graph/run`)**: Bounded Plan -> Retrieve -> Critique cyclic state graph (`max_hops=3`, configurable `1..5`) scores candidate grounding metrics and halts with `ABSTAINED_MAX_HOPS` if quality remains below floor.
- **Focused ACI & FastMCP Tools (`src/hybrid_rag_fastmcp/mcp_server.py`)**: Typed stdio/FastAPI tools (`hybrid_rag_search`, `evaluate_faithfulness`, `scan_prompt_safety`, `validate_payload_contract`, `list_indexed_sources`) enforce strict Pydantic v2 contracts.

---

## Measured Evaluation Scores (`evals/run_benchmark.py` + `evals/golden_queries.json`)

Evaluated deterministically across **32 golden queries** (`22` in-domain architecture & paraphrased queries + `10` adversarial out-of-domain queries) and exposed live at `GET /eval/latest`:

| Stage / Check | In-Domain Top-1 | Recall@3 | MRR@3 | OOD Abstention | P50 Latency | P95 Latency |
| --- | --- | --- | --- | --- | --- | --- |
| **Stage-1: Okapi BM25 + 3-Gram Cosine (RRF k=60)** | **1.00** (`22/22`) | **1.00** | **1.00** | **1.00** (`10/10`) | `0.875 ms` | `3.169 ms` |
| **Stage-2: RRF + Cross-Signal Bigram Reranker** | **1.00** (`22/22`) | **1.00** | **1.00** | **1.00** (`10/10`) | `1.420 ms` | `3.201 ms` |
| **Numeric Provenance Gate** | Positive: `SHIP` | Neg. Trap: `HOLD_UNGROUNDED` | — | — | — | — |
| **Automated Test Suite (`pytest`)** | **11 / 11 passing** | Covers ingestion, SSE stream, PII firewall, reranker disambiguation, FastMCP & REST | — | — | `4.91s` total | — |

---

## Failure Mode Handling

| Failure Condition | Guardrail / Component | Deterministic System Behavior |
| --- | --- | --- |
| Out-of-domain prompt / incidental 1-word hit | `HybridIndex.search()` grounding floor | Returns `abstained=True` (`NO_GROUNDED_MATCH`) cleanly with 0 hallucinated citations |
| Prompt injection / Luhn card / UK mobile | `GuardrailRouterEngine.scan_guardrails()` | Halts `BLOCKED_INJECTION` or redacts tokens (`[REDACTED_EMAIL]`, `[REDACTED_KEY]`) before egress |
| LLM fabricates ungrounded statistics | `_has_only_grounded_numbers()` | Rejects candidate LLM output (`FALLBACK_EXTRACTIVE_UNGROUNDED_LLM`) and serves verified chunk evidence |
| Cyclic graph fails to meet faithfulness bound | `run_cyclic_state_graph()` | Stops cleanly at `max_hops` and returns `ABSTAINED_MAX_HOPS` |
| Upstream `GEMINI_API_KEY` / `GROQ_API_KEY` absent | `HybridKnowledgeEngine.query()` | Degrades safely to `DETERMINISTIC_EXTRACTIVE_NO_KEY` with full chunk provenance |

---

## Quickstart (Local API, Benchmark & Docker)

```bash
# 1. Install dependencies & run full test suite + 32-case eval benchmark
pip install -r requirements.txt
PYTHONPATH=src python evals/run_benchmark.py
PYTHONPATH=src pytest -q

# 2. Launch FastAPI Web Studio + SSE Streaming + /eval/latest
PYTHONPATH=src uvicorn hybrid_rag_fastmcp.api:app --host 127.0.0.1 --port 8000

# 3. Or run via Docker
docker build -t hybrid-rag-fastmcp .
docker run -p 8000:8000 -e GEMINI_API_KEY="$GEMINI_API_KEY" hybrid-rag-fastmcp
```

---

## What I Would Do With Two More Weeks

1. Replace the in-memory `HybridIndex` with `pgvector` (HNSW dense embeddings) + PostgreSQL full-text `tsvector` GIN indexes backed by atomic ingestion workers.
2. Swap the lightweight Stage-2 proximity heuristic for an ONNX-quantized `bge-reranker-base` cross-encoder microservice with batched GPU inference and strict latency budgets.
3. Export OpenTelemetry (`trace_id` / span durations) directly to Arize Phoenix for automated drift alerting on live production traffic.
