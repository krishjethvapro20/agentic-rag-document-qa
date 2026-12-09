"""Retrieval smoke check (not a pytest test).

Sets DATA_DIR to a fresh temp dir before importing agentic_rag, indexes the
versioned sample docs with real embeddings and the real reranker, then runs
hybrid+rerank queries and one dense-only comparison pass.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="retrieval_smoke_check_")
os.environ["HYBRID_ENABLED"] = "true"
os.environ["RERANK_ENABLED"] = "true"

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from agentic_rag.config import wait_for_embeddings  # noqa: E402
from agentic_rag.ingestion import index_document, retrieve_parents  # noqa: E402

SAMPLE_DIR = BASE_DIR / "sample_docs_versioned"
FILES = [
    "leave_policy_v1.txt",
    "leave_policy_v2.txt",
    "expense_policy_v1.txt",
    "expense_policy_v2.txt",
]

QUERIES = [
    ("Q1", "How many days of annual leave?", False),
    ("Q2", "meal allowance per day", False),
    ("Q3", "receipt required above what amount", False),
    ("Q4", "According to leave policy v1, how many days?", True),
    ("Q5", "bereavement leave", False),
]


def main() -> None:
    data_dir = Path(os.environ["DATA_DIR"])
    print(f"DATA_DIR: {data_dir}")
    for name in FILES:
        shutil.copy2(SAMPLE_DIR / name, data_dir / name)

    if not wait_for_embeddings(timeout=300.0):
        print("Embedding model did not finish loading within 300 seconds.")
        sys.exit(1)

    for name in FILES:
        result = index_document(str(data_dir / name))
        print(f"Index {name}: {result.get('status')}")

    results_by_label = {}
    for label, query, include_superseded in QUERIES:
        parents = retrieve_parents(query, top_k=3, include_superseded=include_superseded)
        results_by_label[label] = parents
        print(f"\n{label} query: {query} (include_superseded={include_superseded})")
        for p in parents:
            rerank_score = p.get("rerank_score")
            rerank_text = f"{rerank_score:.6f}" if isinstance(rerank_score, (int, float)) else str(rerank_score)
            print(
                f"  source={p.get('source')} version={p.get('version')} status={p.get('status')} "
                f"similarity_score={p.get('similarity_score')} rerank_score={rerank_text}"
            )

    def top_source(label):
        parents = results_by_label.get(label) or []
        return parents[0].get("source") if parents else None

    def has_source(label, source):
        return any(p.get("source") == source for p in results_by_label.get(label) or [])

    q1_pass = top_source("Q1") == "leave_policy_v2.txt" and not has_source("Q1", "leave_policy_v1.txt")
    q2_pass = top_source("Q2") == "expense_policy_v2.txt"
    q3_pass = top_source("Q3") == "expense_policy_v2.txt"
    q4_pass = top_source("Q4") == "leave_policy_v1.txt"

    print("\nPASS/FAIL")
    print(f"Q1: {'PASS' if q1_pass else 'FAIL'} (top={top_source('Q1')}, has_v1={has_source('Q1', 'leave_policy_v1.txt')})")
    print(f"Q2: {'PASS' if q2_pass else 'FAIL'} (top={top_source('Q2')})")
    print(f"Q3: {'PASS' if q3_pass else 'FAIL'} (top={top_source('Q3')})")
    print(f"Q4: {'PASS' if q4_pass else 'FAIL'} (top={top_source('Q4')})")
    print(f"Q5: INFO (no assertion, top={top_source('Q5')})")

    os.environ["RERANK_ENABLED"] = "false"
    os.environ["HYBRID_ENABLED"] = "false"
    print("\nDENSE-ONLY")
    for label, query, include_superseded in QUERIES:
        parents = retrieve_parents(query, top_k=3, include_superseded=include_superseded)
        top = parents[0].get("source") if parents else None
        print(f"DENSE-ONLY {label} top={top} query={query}")


if __name__ == "__main__":
    main()
