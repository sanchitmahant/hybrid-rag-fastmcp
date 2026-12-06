"""Deterministic cyclic Plan -> Retrieve -> Critique agent state graph & RAGAS scorer."""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from .contracts import GraphHopTrace, RagasMetrics, StateGraphRunResponse
from .corpus import DEFAULT_CORPUS
from .retriever import tokenize_words


def _tokens(text: str) -> set[str]:
    return {t for t in tokenize_words(text) if len(t) >= 2}


def score_ragas_metrics(query: str, contexts: List[str], answer: str, threshold: float = 0.75) -> RagasMetrics:
    """Compute Context Precision, Faithfulness (numeric provenance), and Answer Relevancy."""
    q_toks = _tokens(query)
    a_toks = _tokens(answer)
    ctx_joined = "\n".join(contexts)
    ctx_toks = _tokens(ctx_joined)

    relevant_ctxs = 0
    for ctx in contexts:
        ct = _tokens(ctx)
        if q_toks and (len(q_toks & ct) / max(1, len(q_toks))) >= 0.2:
            relevant_ctxs += 1
    ctx_precision = round(relevant_ctxs / max(1, len(contexts)), 3)

    src_nums = set(re.findall(r"\b\d+(?:\.\d+)?%?", ctx_joined))
    ans_nums = re.findall(r"\b\d+(?:\.\d+)?%?", answer)
    ungrounded_nums = [n for n in ans_nums if n not in src_nums]

    supported_toks = len(a_toks & (ctx_toks | q_toks))
    lexical_grounding = supported_toks / max(1, len(a_toks))
    faithfulness = (
        round(min(0.45, lexical_grounding * 0.5), 3)
        if ungrounded_nums
        else round(min(1.0, max(0.0, lexical_grounding)), 3)
    )
    relevancy = round(len(q_toks & a_toks) / max(1, len(q_toks)), 3) if q_toks else 0.0
    passed = faithfulness >= threshold and len(ungrounded_nums) == 0 and relevant_ctxs > 0

    return RagasMetrics(
        context_precision=ctx_precision,
        faithfulness=faithfulness,
        answer_relevancy=relevancy,
        ungrounded_numbers=ungrounded_nums,
        passed=passed,
    )


def run_cyclic_state_graph(
    query: str,
    max_hops: int = 3,
    min_faithfulness: float = 0.75,
    force_ambiguous: bool = False,
    corpus: Optional[List[Dict[str, str]]] = None,
) -> StateGraphRunResponse:
    """Execute bounded Plan -> Retrieve -> Critique -> Retry/Abstain state machine."""
    docs = corpus if corpus is not None else DEFAULT_CORPUS
    traces: List[GraphHopTrace] = [
        GraphHopTrace(
            hop=1,
            node="PlannerNode",
            action=f"Decomposed query into {len(_tokens(query))} search tokens; loop budget={max_hops}.",
            critique_score=0.8,
            verdict="ROUTE_RETRIEVER",
        )
    ]

    active_query = query
    for hop in range(1, max_hops + 1):
        qt = _tokens(active_query)
        scored: List[Tuple[float, Dict[str, str]]] = []
        if not force_ambiguous:
            for doc in docs:
                dt = _tokens(f"{doc.get('source', '')} {doc['content']}")
                overlap = len(qt & dt)
                if overlap > 0:
                    scored.append((overlap / max(1, len(qt)), doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        chosen = [item[1] for item in scored[:2]]
        best_score = scored[0][0] if scored else 0.0

        traces.append(
            GraphHopTrace(
                hop=hop,
                node="RetrieverNode",
                action=f"Queried index ('{active_query[:48]}') -> {len(chosen)} chunk(s).",
                evidence_ids=[d["id"] for d in chosen],
                critique_score=round(min(1.0, best_score), 3),
                verdict="EVIDENCE_FOUND" if chosen else "EMPTY_RETRIEVAL",
            )
        )

        if chosen and best_score >= 0.25:
            candidate_ans = " ".join(d["content"] for d in chosen)
            ragas = score_ragas_metrics(query, [d["content"] for d in chosen], candidate_ans, min_faithfulness)
            traces.append(
                GraphHopTrace(
                    hop=hop,
                    node="CriticNode",
                    action=f"Evaluated faithfulness={ragas.faithfulness:.2f} (threshold {min_faithfulness:.2f}).",
                    evidence_ids=[d["id"] for d in chosen],
                    critique_score=ragas.faithfulness,
                    verdict="CRITIQUE_PASS" if ragas.passed else "CRITIQUE_FAIL",
                )
            )
            if ragas.passed:
                traces.append(
                    GraphHopTrace(
                        hop=hop,
                        node="FinalizeNode",
                        action="Committed grounded synthesis with explicit chunk citations.",
                        evidence_ids=[d["id"] for d in chosen],
                        critique_score=ragas.faithfulness,
                        verdict="FINALIZED_GROUNDED",
                    )
                )
                return StateGraphRunResponse(
                    ok=True,
                    status="FINALIZED_GROUNDED",
                    total_hops=hop,
                    traces=traces,
                    ragas=ragas,
                    final_answer=candidate_ans,
                )

        if hop < max_hops:
            active_query = f"{query} retrieval guardrail validation"
            traces.append(
                GraphHopTrace(
                    hop=hop,
                    node="RetryRouter",
                    action="Insufficient grounded overlap; expanded query terms for next hop.",
                    critique_score=round(min(1.0, best_score), 3),
                    verdict="RETRY_NEXT_HOP",
                )
            )

    empty = RagasMetrics(context_precision=0.0, faithfulness=0.0, answer_relevancy=0.0, passed=False)
    traces.append(
        GraphHopTrace(
            hop=max_hops,
            node="FailClosedEscalate",
            action=f"Reached max_hops={max_hops} without verified evidence; abstained.",
            critique_score=0.0,
            verdict="ABSTAINED_MAX_HOPS",
        )
    )
    return StateGraphRunResponse(
        ok=False,
        status="ABSTAINED_MAX_HOPS",
        total_hops=max_hops,
        traces=traces,
        ragas=empty,
        final_answer="ABSTAINED: Maximum state-graph hops reached without grounded evidence.",
    )
