"""Milestone 2 Evaluation: Quantitative Benchmark of the RAG Knowledge Layer.

Evaluates Top-1 Accuracy, Top-2 Recall@K, and Mean Reciprocal Rank (MRR) across
benchmark software engineering security queries, saving empirical metrics to
`results/rag_metrics.json`.
"""

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.defect.config import RESULTS_DIR
from ai.rag.retriever import CodeRAGRetriever


BENCHMARK_QUERIES = [
    {
        "query": "Format user input string into buffer safely without strcpy or sprintf buffer overflow",
        "expected_id": "SEC-01",
    },
    {
        "query": "Reallocate dynamic array memory and guard against nmemb * size integer multiplication overflow",
        "expected_id": "SEC-02",
    },
    {
        "query": "Check device pointer lookup for NULL and return immediately before initialization dereference",
        "expected_id": "SEC-03",
    },
    {
        "query": "Sanitize login username with alphanumeric whitelist to prevent SQL injection in authentication query",
        "expected_id": "SEC-04",
    },
    {
        "query": "Prevent directory path traversal with .. in user uploaded filename before fopen",
        "expected_id": "SEC-05",
    },
    {
        "query": "Validate network packet payload_len bounds before calling memcpy into frame buffer",
        "expected_id": "SEC-06",
    },
]


def evaluate_rag(output_path=None) -> dict:
    retriever = CodeRAGRetriever()
    start_t = time.perf_counter()

    top1_hits = 0
    top2_hits = 0
    reciprocal_ranks = []
    query_logs = []

    for item in BENCHMARK_QUERIES:
        retrieved = retriever.retrieve(item["query"], top_k=2)
        retrieved_ids = [doc["id"] for doc in retrieved]
        expected = item["expected_id"]

        hit_top1 = retrieved_ids[0] == expected
        hit_top2 = expected in retrieved_ids
        if hit_top1:
            top1_hits += 1
            rr = 1.0
        elif hit_top2:
            rr = 0.5
        else:
            rr = 0.0

        if hit_top2:
            top2_hits += 1
        reciprocal_ranks.append(rr)

        query_logs.append(
            {
                "query": item["query"],
                "expected_rule": expected,
                "retrieved_top2": retrieved_ids,
                "top1_score": retrieved[0]["similarity_score"],
                "hit_top1": hit_top1,
                "hit_top2": hit_top2,
            }
        )

    elapsed_ms = (time.perf_counter() - start_t) * 1000.0
    total = len(BENCHMARK_QUERIES)
    report = {
        "milestone": "M2: Knowledge Layer (RAG & Vector Retrieval)",
        "embedding_backend": retriever.backend,
        "knowledge_base_size": len(retriever.documents),
        "benchmark_queries": total,
        "metrics": {
            "top1_accuracy": round(top1_hits / total, 4),
            "recall_at_2": round(top2_hits / total, 4),
            "mrr": round(sum(reciprocal_ranks) / total, 4),
            "avg_latency_ms_per_query": round(elapsed_ms / total, 2),
        },
        "query_breakdown": query_logs,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(output_path) if output_path else RESULTS_DIR / "rag_metrics_v3.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    res = evaluate_rag()
    print(json.dumps(res, indent=2))
