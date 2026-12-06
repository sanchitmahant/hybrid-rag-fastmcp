# Hybrid RAG, Guardrails & FastMCP Microservice

<p align="center"><a href="https://hybrid-rag-fastmcp.vercel.app/"><img src="https://img.shields.io/badge/RUN_LIVE_DEMO-hybrid--rag--fastmcp.vercel.app-4338ca?style=for-the-badge" alt="Live Demo"/></a></p>

> Secondary Unified Workbench Studio: [sanchitkaushal.com/apps/hybrid-rag-studio/](https://sanchitkaushal.com/apps/hybrid-rag-studio/)

<p align="center"><img src="./assets/demo.gif" alt="hybrid-rag-fastmcp interactive walkthrough" width="100%"/></p>


Production-style Python service combining **Okapi BM25**, **character-trigram TF-IDF cosine similarity**, and **Reciprocal Rank Fusion (`k=60`)** with fail-closed out-of-domain abstention, Pydantic v2 contract enforcement, prompt-injection/PII guardrails, numeric faithfulness evaluation, a bounded cyclic state graph, and a Model Context Protocol (**FastMCP**) server.

## Architecture

```text
Query / Payload
   │
   ├─► Guardrails & PII Redactor (injection regex + Luhn card / UK phone / email / API key)
   ├─► Hybrid Retriever (Okapi BM25 k1=1.5,b=0.75 + 3-gram TF-IDF Cosine ──► RRF k=60)
   │       └─► Below grounding floor (< 0.15 / empty lexical overlap) ──► NO_GROUNDED_MATCH
   ├─► Cyclic State Graph (PlannerNode ──► RetrieverNode ──► CriticNode ──► Finalize / Abstain)
   ├─► Numeric Provenance & Faithfulness Evaluator (blocks ungrounded metrics ──► HOLD_UNGROUNDED)
   ├─► SLA Model Router (routes complexity / latency / cost across LPU & reasoning tiers)
   └─► FastAPI Standalone Web Studio (/) + SSE Streaming + FastMCP stdio Tools
```

```mermaid
flowchart LR
    Q[User Query] --> G[PII & Prompt-Injection Firewall]
    G -->|Clean| R[Okapi BM25 + 3-Gram TF-IDF RRF k=60]
    G -->|Injection| X1[BLOCKED_GUARDRAIL]
    R -->|Below 0.15 Floor| X2[NO_GROUNDED_MATCH]
    R -->|Grounded Chunks| C[Critic & Numeric Fidelity Check]
    C -->|Ungrounded Stat| X3[HOLD_UNGROUNDED]
    C -->|Verified| OUT[Cited Response + FastMCP JSON]
```

## How This System Handles Failures

| Failure Mode | Enforcement Mechanism | Observed Outcome |
| :--- | :--- | :--- |
| Out-of-domain / missing evidence | RRF score floor (`0.15`) + empty lexical overlap check | Abstains fail-closed with `NO_GROUNDED_MATCH` |
| Hallucinated statistics in LLM answer | Regex numeric token diff (`verify_numeric_fidelity`) | Halts release with `HOLD_UNGROUNDED` |
| Prompt injection / API key / PII leakage | Pattern firewall + Luhn card validator | Returns `BLOCKED_GUARDRAIL` + redacted text |
| Unbounded agent retry loop | Bounded `max_hops` (`1-5`) in `state_graph.py` | Terminates cleanly as `ABSTAINED_MAX_HOPS` |
| Invalid downstream JSON/tool args | Strict Pydantic v2 field bounds & validators | Returns `REJECTED` before any execution |

## Measured Retrieval & Eval Benchmark

Executed via `python evals/run_benchmark.py` across 10 in-domain architecture queries and 3 out-of-domain abstention probes:

| Metric | Measured Result |
| :--- | :--- |
| Top-1 Retrieval Accuracy | `1.0000` (10 / 10) |
| Recall@3 & MRR@3 | `1.0000` |
| Out-of-Domain Abstention Accuracy | `1.0000` (3 / 3) |
| Grounded Numeric Answer Verdict | `SHIP` |
| Ungrounded Metric Probe Verdict | `HOLD_UNGROUNDED` |
| Query Latency (`p50` / `p95`) | `0.194 ms` / `0.301 ms` |

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
python evals/run_benchmark.py
```

### Run FastAPI REST + SSE Server

```bash
uvicorn hybrid_rag_fastmcp.api:app --host 127.0.0.1 --port 8080
# Open http://127.0.0.1:8080 for the interactive 5-tab Web Studio
```

Key endpoints:
- `GET /` — Standalone Web Studio UI (Retrieval, Faithfulness, SLA Router, State Graph, Pydantic Contracts)
- `GET /health`
- `POST /rag/query` & `POST /rag/stream` (Server-Sent Events)
- `POST /rag/ingest`
- `POST /contracts/validate`
- `POST /guardrails/scan`
- `POST /eval/faithfulness`
- `POST /router/select`
- `POST /graph/run`

### Run FastMCP Server

```bash
python -m hybrid_rag_fastmcp.mcp_server --demo
# Or launch over stdio for MCP clients:
python -m hybrid_rag_fastmcp.mcp_server
```
