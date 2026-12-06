"""Pydantic v2 schemas and fail-closed payload validation contracts."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, ValidationError, field_validator


class DocumentChunk(BaseModel):
    id: str
    content: str
    score: float = 0.0
    source: str = "internal_kb"
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0


class DocumentInput(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=120)
    title: str = Field(..., min_length=1, max_length=240)
    source: str = Field(default="runtime_ingest", max_length=120)
    content: str = Field(..., min_length=10, max_length=32000)


class RagQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=600)
    top_k: int = Field(default=3, ge=1, le=10)
    min_cosine: float = Field(default=0.15, ge=0.0, le=1.0)
    enable_reranker: bool = Field(default=True)
    retrieval_mode: Literal["bm25_only", "vector_only", "hybrid_rrf", "hybrid_rerank"] = Field(default="hybrid_rerank")
    use_llm: bool = Field(default=False)


class RagQueryResponse(BaseModel):
    answer: str
    citations: List[str]
    retrieved_chunks: List[DocumentChunk]
    abstained: bool = False
    faithfulness_score: float = 0.0
    latency_ms: float = 0.0
    reranked: bool = True
    trace_id: str = ""
    synthesis_mode: str = "DETERMINISTIC_EXTRACTIVE"
    provider_used: Optional[str] = None
    model_used: Optional[str] = None


class FinancialOrderContract(BaseModel):
    """Fail-closed Pydantic v2 schema rejecting bad prices, stakes, or weak idempotency keys."""

    instrument: str = Field(..., min_length=2, max_length=64)
    side: Literal["BUY", "SELL"]
    unit_price: float = Field(..., ge=1.01, le=100000.0)
    quantity_gbp: float = Field(..., gt=0.0, le=50000.0)
    idempotency_key: str = Field(..., min_length=8, max_length=128)

    @field_validator("instrument", "idempotency_key")
    @classmethod
    def _reject_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must not be whitespace-only")
        return stripped


class ContractValidationResponse(BaseModel):
    status: Literal["CONFIRMED", "REJECTED"]
    validated_contract: Optional[FinancialOrderContract] = None
    error: Optional[str] = None


class GuardrailScanRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=8000)
    redact_pii: bool = Field(default=True)


class GuardrailScanResult(BaseModel):
    verdict: Literal["PASS", "REDACTED", "BLOCKED_INJECTION"]
    injection_detected: bool
    injection_flags: List[str] = Field(default_factory=list)
    pii_types_found: List[str] = Field(default_factory=list)
    sanitized_text: str


class EvalRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    contexts: List[str] = Field(..., min_length=1)
    candidate_answer: str = Field(..., min_length=1, max_length=4000)
    expected_facts: List[str] = Field(default_factory=list)
    faithfulness_floor: float = Field(default=0.65, ge=0.1, le=1.0)


class ClaimSupport(BaseModel):
    claim: str
    support_score: float
    supported: bool
    best_context_index: int


class EvalVerdict(BaseModel):
    gate_decision: Literal["SHIP", "BLOCKED_GUARDRAIL", "HOLD_UNGROUNDED", "HOLD_LOW_RELEVANCE"]
    faithfulness_score: float
    answer_relevance_score: float
    context_recall_score: float
    claims: List[ClaimSupport]
    unsupported_claims: List[str]
    guardrail: GuardrailScanResult
    latency_ms: float


class RouteRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=12000)
    requires_tools: bool = False
    requires_strict_json: bool = False
    max_latency_ms: int = Field(default=1500, ge=80, le=30000)
    max_cost_per_1k_tokens_usd: float = Field(default=0.02, gt=0.0, le=1.0)
    expected_output_tokens: int = Field(default=250, ge=16, le=8192)


class ModelCandidateScore(BaseModel):
    model_id: str
    tier: str
    estimated_latency_ms: int
    estimated_cost_usd: float
    eligible: bool
    disqualify_reason: Optional[str] = None


class RouteDecision(BaseModel):
    status: Literal["ROUTED", "NO_MODEL_MEETS_CONSTRAINTS"]
    selected_model: Optional[str] = None
    selected_tier: Optional[str] = None
    complexity_score: float
    complexity_band: Literal["LOW", "MEDIUM", "HIGH"]
    estimated_input_tokens: int
    estimated_cost_usd: float = 0.0
    estimated_latency_ms: int = 0
    rationale: str
    candidates: List[ModelCandidateScore]


class StateGraphRunRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=600)
    max_hops: int = Field(default=3, ge=1, le=5)
    min_faithfulness: float = Field(default=0.75, ge=0.2, le=1.0)
    force_ambiguous: bool = False


class GraphHopTrace(BaseModel):
    hop: int
    node: Literal["PlannerNode", "RetrieverNode", "CriticNode", "RetryRouter", "FinalizeNode", "FailClosedEscalate"]
    action: str
    evidence_ids: List[str] = Field(default_factory=list)
    critique_score: float = Field(ge=0.0, le=1.0)
    verdict: str


class RagasMetrics(BaseModel):
    context_precision: float = Field(ge=0.0, le=1.0)
    faithfulness: float = Field(ge=0.0, le=1.0)
    answer_relevancy: float = Field(ge=0.0, le=1.0)
    ungrounded_numbers: List[str] = Field(default_factory=list)
    passed: bool


class StateGraphRunResponse(BaseModel):
    ok: bool
    status: Literal["FINALIZED_GROUNDED", "ABSTAINED_MAX_HOPS"]
    total_hops: int
    traces: List[GraphHopTrace]
    ragas: RagasMetrics
    final_answer: str


def validate_order_contract(payload: Dict[str, Any]) -> ContractValidationResponse:
    """Validate an incoming payload against FinancialOrderContract fail-closed."""
    try:
        contract = FinancialOrderContract.model_validate(payload)
        return ContractValidationResponse(status="CONFIRMED", validated_contract=contract)
    except ValidationError as exc:
        return ContractValidationResponse(status="REJECTED", error=str(exc))
