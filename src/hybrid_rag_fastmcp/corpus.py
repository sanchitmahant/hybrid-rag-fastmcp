"""Clean reference technical corpus for hybrid retrieval and evaluation benchmarks."""
from __future__ import annotations

from typing import Dict, List

DEFAULT_CORPUS: List[Dict[str, str]] = [
    {
        "id": "arch_hybrid_rag_rrf",
        "source": "docs/retrieval_architecture.md",
        "content": (
            "Hybrid retrieval fuses Okapi BM25 sparse lexical scoring (k1=1.5, b=0.75) with "
            "character-trigram TF-IDF cosine similarity via Reciprocal Rank Fusion (RRF, k=60). "
            "Queries whose lexical overlap and trigram cosine fall below the 0.15 floor abstain "
            "cleanly with NO_GROUNDED_MATCH rather than fabricating ungrounded answers."
        ),
    },
    {
        "id": "arch_pydantic_boundaries",
        "source": "docs/contract_validation.md",
        "content": (
            "All tool-calling arguments and structured LLM JSON outputs are validated at runtime "
            "using Pydantic v2 schemas before database or broker mutation. Sub-floor unit prices "
            "below 1.01, negative quantities, or short idempotency keys under 8 characters return "
            "status=REJECTED instead of permissive defaults."
        ),
    },
    {
        "id": "arch_fastmcp_transport",
        "source": "docs/mcp_gateway.md",
        "content": (
            "FastMCP model context servers expose typed JSON tools for hybrid search, faithfulness "
            "verification, prompt-injection scanning, and contract checks over stdio and FastAPI SSE."
        ),
    },
    {
        "id": "arch_guardrails_pii_injection",
        "source": "docs/safety_guardrails.md",
        "content": (
            "Inbound prompts pass through regex injection detection (instruction overrides, delimiter "
            "escapes, system prompt extraction) and Luhn-validated payment card, UK mobile, email, "
            "and API-key redaction before invoking external model endpoints."
        ),
    },
    {
        "id": "arch_numeric_faithfulness",
        "source": "docs/eval_faithfulness.md",
        "content": (
            "The claim faithfulness evaluator decomposes candidate answers into sentences and checks "
            "every extracted numeric literal against retrieved context chunks. Answers introducing "
            "ungrounded metrics or percentages trigger HOLD_UNGROUNDED in CI and runtime gates."
        ),
    },
    {
        "id": "arch_sla_model_router",
        "source": "docs/model_routing.md",
        "content": (
            "Cost- and latency-aware routing evaluates prompt complexity, tool requirements, and SLA "
            "caps across fast classifier models (210ms base latency), real-time LPU models (145ms), "
            "and frontier reasoning tiers (620ms), returning NO_MODEL_MEETS_CONSTRAINTS fail-closed."
        ),
    },
    {
        "id": "arch_voice_vad_dsp",
        "source": "docs/voice_pipeline.md",
        "content": (
            "Telephony WebSocket gateways decode 8 kHz ITU-T G.711 mu-law frames into signed 16-bit "
            "PCM and compute RMS energy (dBFS) and Zero-Crossing Rate (ZCR) for Voice Activity Detection "
            "with Twilio HMAC-SHA1 webhook verification."
        ),
    },
    {
        "id": "arch_semantic_cache_observability",
        "source": "docs/gateway_observability.md",
        "content": (
            "The LLM semantic cache gateway stores L2-normalized char-trigram embeddings in SQLite WAL "
            "with a 0.86 cosine reuse threshold, emits structured JSON span traces (trace_id, cache_lookup, "
            "provider_chain), and trips circuit breakers across Groq, Gemini, and local Ollama."
        ),
    },
    {
        "id": "arch_state_graph_cycles",
        "source": "docs/state_graph.md",
        "content": (
            "Cyclic Plan-Retrieve-Critique execution graphs bound retrieval expansion to max_hops=3 "
            "(configurable 1 to 5). If grounded overlap stays below the critic threshold after max_hops, "
            "the graph terminates with ABSTAINED_MAX_HOPS."
        ),
    },
    {
        "id": "arch_dom_diff_monitor",
        "source": "docs/browser_monitoring.md",
        "content": (
            "Chrome Manifest V3 web monitors compute FNV-1a 32-bit snapshot digests across selected CSS "
            "or XPath DOM nodes, compile natural-language polling rules into bounded intervals with "
            "+/-20% jitter, and pause automatically on HTTP 429 or CAPTCHA responses."
        ),
    },
    {
        "id": "arch_reranker_cross_signal",
        "source": "docs/stage2_reranking.md",
        "content": (
            "A deterministic Stage-2 pairwise cross-signal reranker rescores the top Stage-1 RRF k=60 "
            "candidate pool using IDF-weighted query term coverage and adjacent bigram proximity, "
            "promoting exact multi-term technical matches ahead of scattered lexical hits."
        ),
    },
    {
        "id": "arch_evaluator_optimizer_dag",
        "source": "docs/agentic_patterns.md",
        "content": (
            "Production agent workflows follow Anthropic Building Effective Agents patterns: bounded "
            "Evaluator-Optimizer loops, human-in-the-loop (HITL) pause and resume gates, and Dead Letter "
            "Queue (DLQ) exponential-backoff replay for fail-closed reliability."
        ),
    },
]
