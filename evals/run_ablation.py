"""4-Way Retrieval Ablation Study: BM25-Only vs Vector-Only vs Hybrid RRF vs Hybrid + Stage-2 Reranker."""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hybrid_rag_fastmcp.retriever import HybridKnowledgeEngine


def evaluate_mode(
    engine: HybridKnowledgeEngine,
    queries: List[Dict[str, Any]],
    mode: str,
) -> Dict[str, Any]:
    in_domain = [q for q in queries if not q["should_abstain"]]
    out_domain = [q for q in queries if q["should_abstain"]]

    top1 = 0
    rec3 = 0
    mrr_list: List[float] = []
    latencies: List[float] = []
    by_category: Dict[str, Dict[str, int]] = {}
    failures: List[Dict[str, Any]] = []

    for row in in_domain:
        cat = row["category"]
        by_category.setdefault(cat, {"hits_top1": 0, "total": 0})
        by_category[cat]["total"] += 1

        t0 = time.perf_counter()
        res = engine.query(
            row["query"],
            top_k=3,
            enable_reranker=(mode == "hybrid_rerank"),
            retrieval_mode=mode,
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)
        ids = [c.id for c in res.retrieved_chunks]
        if not res.abstained and ids:
            if ids[0] == row["expected_doc_id"]:
                top1 += 1
                by_category[cat]["hits_top1"] += 1
            else:
                failures.append({"query": row["query"], "category": cat, "expected": row["expected_doc_id"], "got_top1": ids[0]})
            if row["expected_doc_id"] in ids:
                rec3 += 1
                mrr_list.append(1.0 / (ids.index(row["expected_doc_id"]) + 1))
            else:
                mrr_list.append(0.0)
        else:
            mrr_list.append(0.0)
            failures.append({"query": row["query"], "category": cat, "expected": row["expected_doc_id"], "got_top1": "ABSTAINED"})

    abstain_ok = 0
    for row in out_domain:
        t0 = time.perf_counter()
        res = engine.query(
            row["query"],
            top_k=3,
            enable_reranker=(mode == "hybrid_rerank"),
            retrieval_mode=mode,
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if res.abstained:
            abstain_ok += 1

    cat_summary = {
        k: round(v["hits_top1"] / max(1, v["total"]), 4)
        for k, v in by_category.items()
    }
    return {
        "mode": mode,
        "top1_accuracy": round(top1 / len(in_domain), 4),
        "recall_at_3": round(rec3 / len(in_domain), 4),
        "mrr_at_3": round(sum(mrr_list) / len(in_domain), 4),
        "abstention_accuracy": round(abstain_ok / len(out_domain), 4),
        "category_top1": cat_summary,
        "p50_latency_ms": round(statistics.median(latencies), 3),
        "p95_latency_ms": round(sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)], 3),
        "sample_failures": failures[:5],
    }


def main() -> int:
    eval_dir = Path(__file__).resolve().parent
    corpus = json.loads((eval_dir / "hard_corpus.json").read_text(encoding="utf-8"))
    queries = json.loads((eval_dir / "hard_queries.json").read_text(encoding="utf-8"))
    engine = HybridKnowledgeEngine(corpus=corpus)

    modes = ["bm25_only", "vector_only", "hybrid_rrf", "hybrid_rerank"]
    results = [evaluate_mode(engine, queries, m) for m in modes]
    by_mode = {r["mode"]: r for r in results}

    report = {
        "corpus_docs": len(corpus),
        "total_queries": len(queries),
        "in_domain_queries": sum(1 for q in queries if not q["should_abstain"]),
        "out_of_domain_queries": sum(1 for q in queries if q["should_abstain"]),
        "ablation": results,
    }
    (eval_dir / "ablation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

    # Scientific check: hybrid_rerank must match or outperform all single-branch baselines and achieve >=0.90 Top-1 + 1.0 OOD
    hr = by_mode["hybrid_rerank"]
    ok = (
        hr["top1_accuracy"] >= by_mode["bm25_only"]["top1_accuracy"]
        and hr["top1_accuracy"] >= by_mode["vector_only"]["top1_accuracy"]
        and hr["top1_accuracy"] >= 0.90
        and hr["abstention_accuracy"] == 1.0
    )
    print("ABLATION_PASS" if ok else "ABLATION_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
