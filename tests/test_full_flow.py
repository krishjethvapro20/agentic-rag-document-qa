"""
Full Flow End-to-End Smoke Test
===============================
Verifies the streamlined Agentic RAG pipeline across 4 scenarios:
1. Simple Question (Single Query Lookup)
2. Multi-Part Question (Decomposition)
3. Follow-Up Question with Pronoun Resolution
4. Unanswerable Question (Refusal Fallback)
"""

import re
import sys
import uuid
import time
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

# Ensure Windows console supports UTF-8 encoding
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from agentic_rag.config import wait_for_embeddings
from agentic_rag.ingestion import index_document
from agentic_rag.stores import get_indexed_docs
from agentic_rag.graph import stream_answer

CITATION_PATTERN = re.compile(r"\[\s*[^,\[\]]+?(?:,\s*v\d+)?,\s*p\.?\s*\d+\s*\]", re.IGNORECASE)
REFUSAL_TEMPLATE = (
    "I could not find enough information in the uploaded documents to answer this question. "
    "You can try rephrasing it or uploading a more relevant document."
)


def run_test_query(scenario_name: str, question: str, thread_id: str):
    print("\n" + "=" * 75)
    print(f"[TEST SCENARIO] {scenario_name}")
    print(f"  Question: \"{question}\"")
    print(f"  Thread ID: {thread_id}")
    print("-" * 75)

    t0 = time.perf_counter()
    final_answer = ""
    last_trace = {}

    for event in stream_answer(question, thread_id):
        etype = event.get("type")
        if etype == "status":
            print(f"  -> {event.get('content')}")
        elif etype == "done":
            final_answer = event.get("final_answer", "")
            last_trace = event.get("trace", {})

    elapsed = time.perf_counter() - t0

    print("\n  [FINAL ANSWER]:")
    print("  " + final_answer.replace("\n", "\n  "))
    print("-" * 75)
    print(f"  Metrics -> Coverage: {last_trace.get('coverage', 0.0):.2f} | "
          f"Retries: {last_trace.get('retry_count', 0)} | "
          f"LLM Calls: {last_trace.get('llm_calls', 0)} | "
          f"Time: {elapsed:.2f}s | "
          f"Insufficient Context: {last_trace.get('insufficient_context', False)}")
    print("=" * 75)
    return final_answer, last_trace, elapsed


def assert_answerable_scenario(scenario_name: str, ans: str, trace: dict):
    """Validates real behavior for answerable scenarios (1, 2, and 3)."""
    if "embedding model is still loading" in ans.lower():
        raise AssertionError(f"{scenario_name} failed: returned embedding-loading message instead of answering.")
    coverage = trace.get("coverage", 0.0)
    if coverage <= 0:
        raise AssertionError(f"{scenario_name} failed: expected coverage > 0, got {coverage:.2f}.")
    if not CITATION_PATTERN.search(ans):
        raise AssertionError(f"{scenario_name} failed: expected at least one [file, p.X] citation in answer.")


def main():
    print("=" * 80)
    print("[RUNNING TEST] STREAMLINED AGENTIC RAG PIPELINE VERIFICATION")
    print("=" * 80)

    # 1. Verify Sample Documents
    sample_files = [
        BASE_DIR / "sample_docs" / "quantum_computing.pdf",
        BASE_DIR / "sample_docs" / "machine_learning_systems.pdf",
        BASE_DIR / "sample_docs" / "cloud_architecture.pdf",
        BASE_DIR / "sample_docs" / "distributed_systems_engineering.pdf",
    ]

    for f in sample_files:
        if f.exists():
            res = index_document(str(f))
            print(f"  • {f.name}: {res.get('status')}")

    docs = get_indexed_docs()
    print(f"Total indexed documents: {len(docs)}")

    # 2. Wait for background embedding model to finish loading before Scenario 1
    print("\n[SETUP] Waiting for local embedding model to finish loading (timeout: 300s)...")
    t_emb = time.perf_counter()
    if not wait_for_embeddings(timeout=300.0):
        print("[FAILED] Setup failed: embedding model did not finish loading within 300 seconds.")
        sys.exit(1)
    print(f"[SETUP] Embedding model is ready (loaded in {time.perf_counter() - t_emb:.2f}s).")

    session_thread_id = f"test_session_{uuid.uuid4().hex[:6]}"

    try:
        # Scenario 1: Simple Question (Shor's Algorithm)
        s1_name = "1. Simple Question (Single Query Lookup)"
        ans1, trace1, _ = run_test_query(
            s1_name,
            "What is Shor's algorithm and which encryption system does it threaten?",
            session_thread_id
        )
        assert_answerable_scenario(s1_name, ans1, trace1)
        if trace1.get("llm_calls", 0) > 3:
            raise AssertionError(f"{s1_name} failed: expected <= 3 LLM calls, got {trace1.get('llm_calls')}")

        # Pacing delay to stay under Groq free-tier tokens-per-minute limits
        print("\n[Pacing] Waiting 20 seconds to avoid per-minute rate limits...")
        time.sleep(20)

        # Scenario 2: Multi-Part Comparison (Supervised vs Reinforcement Learning)
        s2_name = "2. Multi-Part Question (Decomposition)"
        ans2, trace2, _ = run_test_query(
            s2_name,
            "Compare supervised learning and reinforcement learning in terms of training inputs, feedback, and objectives.",
            session_thread_id
        )
        assert_answerable_scenario(s2_name, ans2, trace2)
        if len(trace2.get("sub_queries", [])) < 1:
            raise AssertionError(f"{s2_name} failed: expected >= 1 sub-queries.")

        # Pacing delay to stay under Groq free-tier tokens-per-minute limits
        print("\n[Pacing] Waiting 20 seconds to avoid per-minute rate limits...")
        time.sleep(20)

        # Scenario 3: Follow-Up with Pronoun Resolution
        s3_name = "3. Follow-Up Question with Pronoun Resolution"
        ans3, trace3, _ = run_test_query(
            s3_name,
            "What are the common regularization techniques used to prevent overfitting in it?",
            session_thread_id
        )
        assert_answerable_scenario(s3_name, ans3, trace3)

        # Pacing delay to stay under Groq free-tier tokens-per-minute limits
        print("\n[Pacing] Waiting 20 seconds to avoid per-minute rate limits...")
        time.sleep(20)

        # Scenario 4: Unanswerable Question (Refusal Test)
        s4_name = "4. Unanswerable Question (Refusal Fallback)"
        unanswerable_thread = f"test_unanswerable_{uuid.uuid4().hex[:6]}"
        ans4, trace4, _ = run_test_query(
            s4_name,
            "What are the exact battery capacity specifications and retail price points of the Apple iPhone 16 Pro?",
            unanswerable_thread
        )
        if trace4.get("coverage", -1.0) != 0.0:
            raise AssertionError(f"{s4_name} failed: expected coverage == 0.0, got {trace4.get('coverage')}")
        if REFUSAL_TEMPLATE.lower() not in ans4.lower():
            raise AssertionError(f"{s4_name} failed: expected refusal template, got: {ans4}")
        if trace4.get("retry_count", 0) > 1:
            raise AssertionError(f"{s4_name} failed: expected retries <= 1, got {trace4.get('retry_count')}")

    except AssertionError as exc:
        print(f"\n[FAILED] {exc}")
        sys.exit(1)

    print("\n" + "=" * 80)
    print("[SUCCESS] ALL 4 SMOKE TEST SCENARIOS PASSED!")
    print("=" * 80)


if __name__ == "__main__":
    main()
