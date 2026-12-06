"""FastMCP Model Context Protocol server exposing Hybrid RAG, Guardrails & Contract tools."""
from __future__ import annotations

import json
import sys
from typing import Any, Dict, List

try:
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:
    from mcp.server.fastmcp import FastMCP

from .contracts import EvalRequest, GuardrailScanRequest, validate_order_contract
from .guardrails import GuardrailRouterEngine
from .retriever import HybridKnowledgeEngine

mcp = FastMCP("HybridRagFastMCP")
_RAG = HybridKnowledgeEngine()
_GUARD = GuardrailRouterEngine()


@mcp.tool()
def hybrid_rag_search(query: str, top_k: int = 3) -> str:
    """Retrieve grounded architecture chunks using Okapi BM25 + Subword TF-IDF RRF (k=60)."""
    res = _RAG.query(query, top_k=top_k)
    return res.model_dump_json(indent=2)


@mcp.tool()
def evaluate_faithfulness(question: str, contexts: List[str], candidate_answer: str) -> str:
    """Evaluate answer faithfulness, numeric provenance, and injection/PII safety."""
    verdict = _GUARD.evaluate_rag_output(
        EvalRequest(question=question, contexts=contexts, candidate_answer=candidate_answer)
    )
    return verdict.model_dump_json(indent=2)


@mcp.tool()
def scan_prompt_safety(text: str, redact_pii: bool = True) -> str:
    """Detect prompt injections and redact Luhn-valid cards, emails, UK phones, and API keys."""
    return _GUARD.scan_guardrails(GuardrailScanRequest(text=text, redact_pii=redact_pii)).model_dump_json(indent=2)


@mcp.tool()
def validate_payload_contract(
    instrument: str,
    side: str,
    unit_price: float,
    quantity_gbp: float,
    idempotency_key: str,
) -> str:
    """Fail-closed Pydantic v2 payload check returning CONFIRMED or REJECTED."""
    res = validate_order_contract(
        {
            "instrument": instrument,
            "side": side,
            "unit_price": unit_price,
            "quantity_gbp": quantity_gbp,
            "idempotency_key": idempotency_key,
        }
    )
    return res.model_dump_json(indent=2)


@mcp.tool()
def list_indexed_sources() -> str:
    """List chunk IDs and logical source paths currently indexed."""
    summary: Dict[str, Any] = {
        "total_chunks": len(_RAG.index._docs),
        "sources": [{"id": d["id"], "source": d["source"]} for d in _RAG.index._docs],
    }
    return json.dumps(summary, indent=2)


if __name__ == "__main__":
    if "--demo" in sys.argv:
        print(hybrid_rag_search("Reciprocal Rank Fusion BM25 abstention", top_k=2))
    else:
        mcp.run()
