"""Runnable retrieval, abstention, and faithfulness benchmark harness."""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hybrid_rag_fastmcp.contracts import EvalRequest
from hybrid_rag_fastmcp.guardrails import GuardrailRouterEngine
from hybrid_rag_fastmcp.retriever import HybridKnowledgeEngine


def main() -> int:
    golden = json.loads((Path(__file__).resolve().parent / "golden_queries.json").read_text(encoding="utf-8"))
    engine = HybridKnowledgeEngine()
    guard = GuardrailRouterEngine()

    in_domain = [row for row in golden if not row["should_abstain"]]
    out_domain = [row for row in golden if row["should_abstain"]]

    top1_hits = 0
    top3_hits = 0
    reciprocal_ranks = []
    latencies = []

    for row in in_domain:
        t0 = time.perf_counter()
        res = engine.query(row["query"], top_k=3)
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
        res = engine.query(row["query"], top_k=3)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if res.abstained:
            abstain_correct += 1

    # Numeric faithfulness negative & positive checks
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

    top1_acc = top1_hits / len(in_domain)
    top3_recall = top3_hits / len(in_domain)
    mrr = sum(reciprocal_ranks) / len(in_domain)
    abstain_acc = abstain_correct / len(out_domain)
    p50_ms = statistics.median(latencies)
    p95_ms = sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)]

    summary = {
        "in_domain_queries": len(in_domain),
        "out_of_domain_queries": len(out_domain),
        "top1_accuracy": round(top1_acc, 4),
        "recall_at_3": round(top3_recall, 4),
        "mrr_at_3": round(mrr, 4),
        "abstention_accuracy": round(abstain_acc, 4),
        "grounded_verdict": grounded_verdict.gate_decision,
        "hallucinated_number_verdict": hallucinated_verdict.gate_decision,
        "p50_latency_ms": round(p50_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
    }
    print(json.dumps(summary, indent=2))

    ok = (
        top1_acc >= 0.90
        and top3_recall == 1.0
        and abstain_acc == 1.0
        and grounded_verdict.gate_decision == "SHIP"
        and hallucinated_verdict.gate_decision == "HOLD_UNGROUNDED"
    )
    print("BENCHMARK_PASS" if ok else "BENCHMARK_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
