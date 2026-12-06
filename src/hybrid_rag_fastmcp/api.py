"""FastAPI REST & SSE server for Hybrid RAG, Guardrails, State Graph, and Contracts."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, AsyncGenerator, Dict
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from .contracts import (
    ContractValidationResponse,
    DocumentInput,
    EvalRequest,
    EvalVerdict,
    GuardrailScanRequest,
    GuardrailScanResult,
    RagQueryRequest,
    RagQueryResponse,
    RagasMetrics,
    RouteDecision,
    RouteRequest,
    StateGraphRunRequest,
    StateGraphRunResponse,
    validate_order_contract,
)
from .guardrails import GuardrailRouterEngine
from .retriever import HybridKnowledgeEngine
from .state_graph import run_cyclic_state_graph, score_ragas_metrics

app = FastAPI(title="Hybrid RAG & FastMCP Service", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

rag_engine = HybridKnowledgeEngine()
guard_engine = GuardrailRouterEngine()
WEB_DIR = Path(__file__).resolve().parents[2] / "web"


@app.get("/")
def web_index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/apps.css")
def web_css() -> FileResponse:
    return FileResponse(WEB_DIR / "apps.css", media_type="text/css")


@app.get("/apps-common.js")
def web_common_js() -> FileResponse:
    return FileResponse(WEB_DIR / "apps-common.js", media_type="application/javascript")


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "indexed_chunks": len(rag_engine.index._docs),
        "providers_configured": {
            "gemini": bool(os.getenv("GEMINI_API_KEY", "").strip()),
            "groq": bool(os.getenv("GROQ_API_KEY", "").strip()),
        },
    }


@app.post("/rag/query", response_model=RagQueryResponse)
def rag_query(req: RagQueryRequest) -> RagQueryResponse:
    return rag_engine.query(
        req.query,
        top_k=req.top_k,
        min_cosine=req.min_cosine,
        enable_reranker=req.enable_reranker,
        retrieval_mode=req.retrieval_mode,
        use_llm=req.use_llm,
    )


@app.post("/rag/ingest")
def rag_ingest(doc: DocumentInput) -> Dict[str, Any]:
    count = rag_engine.ingest_document(doc.doc_id, doc.title, doc.content, doc.source)
    return {"status": "CONFIRMED", "doc_id": doc.doc_id, "chunks_indexed": count}


@app.post("/rag/stream")
async def rag_stream(req: RagQueryRequest) -> StreamingResponse:
    async def _gen() -> AsyncGenerator[str, None]:
        yield 'data: {"status": "retrieving_hybrid_rrf"}\n\n'
        res = rag_engine.query(req.query, top_k=req.top_k, min_cosine=req.min_cosine)
        for token in res.answer.split():
            yield f"data: {json.dumps({'token': token + ' '})}\n\n"
        yield f"data: {json.dumps({'status': 'completed', 'abstained': res.abstained, 'citations': res.citations})}\n\n"

    return StreamingResponse(_gen(), media_type="text/event-stream")


@app.post("/contracts/validate", response_model=ContractValidationResponse)
def contract_validate(payload: Dict[str, Any]) -> ContractValidationResponse:
    return validate_order_contract(payload)


@app.post("/guardrails/scan", response_model=GuardrailScanResult)
def guardrails_scan(req: GuardrailScanRequest) -> GuardrailScanResult:
    return guard_engine.scan_guardrails(req)


@app.post("/eval/faithfulness", response_model=EvalVerdict)
def eval_faithfulness(req: EvalRequest) -> EvalVerdict:
    return guard_engine.evaluate_rag_output(req)


@app.post("/router/select", response_model=RouteDecision)
def router_select(req: RouteRequest) -> RouteDecision:
    return guard_engine.route_request(req)


@app.post("/graph/run", response_model=StateGraphRunResponse)
def graph_run(req: StateGraphRunRequest) -> StateGraphRunResponse:
    return run_cyclic_state_graph(
        query=req.query,
        max_hops=req.max_hops,
        min_faithfulness=req.min_faithfulness,
        force_ambiguous=req.force_ambiguous,
    )


@app.get("/eval/latest")
def eval_latest() -> Dict[str, Any]:
    eval_path = Path(__file__).resolve().parents[2] / "evals" / "latest_report.json"
    if eval_path.exists():
        return {"ok": True, "source": "evals/latest_report.json", **json.loads(eval_path.read_text(encoding="utf-8"))}
    return {"ok": False, "error": "EVAL_REPORT_NOT_GENERATED"}


@app.get("/eval/ablation")
def eval_ablation() -> Dict[str, Any]:
    ablation_path = Path(__file__).resolve().parents[2] / "evals" / "ablation_report.json"
    if ablation_path.exists():
        return {"ok": True, "source": "evals/ablation_report.json", **json.loads(ablation_path.read_text(encoding="utf-8"))}
    return {"ok": False, "error": "ABLATION_REPORT_NOT_GENERATED"}
