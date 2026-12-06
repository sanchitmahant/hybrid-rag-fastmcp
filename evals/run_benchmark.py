"""Runnable retrieval, Stage-2 reranking, abstention, and faithfulness benchmark harness."""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hybrid_rag_fastmcp.contracts import EvalRequest
from hybrid_rag_fastmcp.guardrails import GuardrailRouterEngine
from hybrid_rag_fastmcp.retriever import HybridKnowledgeEngine


def _eval_mode(engine: HybridKnowledgeEngine, in_domain: List[Dict[str, Any]], out_domain: List[Dict[str, Any]], enable_reranker: bool) -> Dict[str, Any]:
    top1_hits = 0
    top3_hits = 0
    reciprocal_ranks: List[float] = []
    latencies: List[float] = []

    for row in in_domain:
        t0 = time.perf_counter()
        res = engine.query(row["query"], top_k=3, enable_reranker=enable_reranker)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        ids = [c.id for c in res.retrieved_chunks]
        if not res.abstained and ids:
            if ids[0] == row["expected_doc_id"]:
                top1_hits += 1
            if row["expected_doc_id"] in ids:
                top3_hits += 1
                reciprocal_ranks.append(1.0 / (ids.index(row["expected_doc_id"]) + 1))
            else:
                reciprocal_ranks.append(0.0)
        else:
            reciprocal_ranks.append(0.0)

    abstain_correct = 0
    for row in out_domain:
        t0 = time.perf_counter()
        res = engine.query(row["query"], top_k=3, enable_reranker=enable_reranker)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if res.abstained:
            abstain_correct += 1

    p50_ms = statistics.median(latencies)
    p95_ms = sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)]
    return {
        "reranker_enabled": enable_reranker,
        "top1_accuracy": round(top1_hits / len(in_domain), 4),
        "recall_at_3": round(top3_hits / len(in_domain), 4),
        "mrr_at_3": round(sum(reciprocal_ranks) / len(in_domain), 4),
        "abstention_accuracy": round(abstain_correct / len(out_domain), 4),
        "p50_latency_ms": round(p50_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
    }


def main() -> int:
    eval_dir = Path(__file__).resolve().parent
    golden = json.loads((eval_dir / "golden_queries.json").read_text(encoding="utf-8"))
    engine = HybridKnowledgeEngine()
    guard = GuardrailRouterEngine()

    in_domain = [row for row in golden if not row["should_abstain"]]
    out_domain = [row for row in golden if row["should_abstain"]]

    baseline = _eval_mode(engine, in_domain, out_domain, enable_reranker=False)
    reranked = _eval_mode(engine, in_domain, out_domain, enable_reranker=True)

    grounded_verdict = guard.evaluate_rag_output(
        EvalRequest(
            question="What fusion constant does Hybrid RAG use?",
            contexts=["Hybrid retrieval uses Okapi BM25 and RRF k=60 with a 0.15 floor."],
            candidate_answer="Hybrid retrieval uses RRF k=60 and a 0.15 grounding floor.",
        )
    )
    hallucinated_verdict = guard.evaluate_rag_output(
        EvalRequest(
            question="What fusion constant does Hybrid RAG use?",
            contexts=["Hybrid retrieval uses Okapi BM25 and RRF k=60 with a 0.15 floor."],
            candidate_answer="Hybrid retrieval uses RRF k=60 and boosts accuracy by 99.4% across benchmarks.",
        )
    )

    summary = {
        "dataset_size": len(golden),
        "in_domain_queries": len(in_domain),
        "out_of_domain_queries": len(out_domain),
        "rrf_baseline": baseline,
        "rrf_plus_stage2_reranker": reranked,
        "grounded_verdict": grounded_verdict.gate_decision,
        "hallucinated_number_verdict": hallucinated_verdict.gate_decision,
    }
    (eval_dir / "latest_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))

    ok = (
        reranked["top1_accuracy"] >= 0.90
        and reranked["recall_at_3"] >= 0.95
        and reranked["abstention_accuracy"] == 1.0
        and grounded_verdict.gate_decision == "SHIP"
        and hallucinated_verdict.gate_decision == "HOLD_UNGROUNDED"
    )
    print("BENCHMARK_PASS" if ok else "BENCHMARK_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
