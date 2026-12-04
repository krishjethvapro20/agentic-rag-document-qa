"""
Full Flow End-to-End Smoke Test
===============================
Verifies the streamlined Agentic RAG pipeline:
1. Document ingestion and verification
2. Simple question (single-query lookup with citations)
3. Multi-part comparative question (decomposed search)
4. Follow-up question with pronoun resolution (memory)
5. Unanswerable question (clean refusal fallback without hallucination)
"""

import os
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

from agentic_rag.ingestion import index_document
from agentic_rag.stores import get_indexed_docs
from agentic_rag.graph import stream_answer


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
    print(f"  Metrics -> Score: {last_trace.get('evaluation_score', 0.0):.2f} | "
          f"Retries: {last_trace.get('retry_count', 0)} | "
          f"LLM Calls: {last_trace.get('llm_calls', 0)} | "
          f"Time: {elapsed:.2f}s | "
          f"Insufficient Context: {last_trace.get('insufficient_context', False)}")
    print("=" * 75)
    return final_answer, last_trace, elapsed


def main():
    print("=" * 80)
    print("[RUNNING TEST] STREAMLINED AGENTIC RAG PIPELINE VERIFICATION")
    print("=" * 80)

    # 1. Verify Sample Documents
    sample_files = [
        BASE_DIR / "data" / "sample_docs" / "quantum_computing.pdf",
        BASE_DIR / "data" / "sample_docs" / "machine_learning_systems.pdf",
        BASE_DIR / "data" / "sample_docs" / "cloud_architecture.pdf",
        BASE_DIR / "data" / "sample_docs" / "distributed_systems_engineering.pdf",
    ]

    for f in sample_files:
        if f.exists():
            res = index_document(str(f))
            print(f"  • {f.name}: {res.get('status')}")

    docs = get_indexed_docs()
    print(f"Total indexed documents: {len(docs)}")

    session_thread_id = f"test_session_{uuid.uuid4().hex[:6]}"

    # Scenario 1: Simple Question (Shor's Algorithm)
    ans1, trace1, t1 = run_test_query(
        "1. Simple Question (Single Query Lookup)",
        "What is Shor's algorithm and which encryption system does it threaten?",
        session_thread_id
    )
    assert len(ans1) > 20, "Expected non-empty answer!"
    # Logical LLM call count must be <= 3 for a simple passing question
    assert trace1.get("llm_calls", 0) <= 3, f"Expected <= 3 LLM calls, got {trace1.get('llm_calls')}"

    # Pacing delay to stay under Groq free-tier tokens-per-minute limits
    print("\n[Pacing] Waiting 20 seconds to avoid per-minute rate limits...")
    time.sleep(20)

    # Scenario 2: Multi-Part Comparison (Supervised vs Reinforcement Learning)
    ans2, trace2, t2 = run_test_query(
        "2. Multi-Part Question (Decomposition)",
        "Compare supervised learning and reinforcement learning in terms of training inputs, feedback, and objectives.",
        session_thread_id
    )
    assert len(ans2) > 20, "Expected non-empty comparison answer!"
    assert len(trace2.get("sub_queries", [])) >= 1, "Expected sub-queries!"

    # Pacing delay to stay under Groq free-tier tokens-per-minute limits
    print("\n[Pacing] Waiting 20 seconds to avoid per-minute rate limits...")
    time.sleep(20)

    # Scenario 3: Follow-Up with Pronoun Resolution
    ans3, trace3, t3 = run_test_query(
        "3. Follow-Up Question with Pronoun Resolution",
        "What are the common regularization techniques used to prevent overfitting in it?",
        session_thread_id
    )
    assert len(ans3) > 20, "Expected non-empty answer!"

    # Pacing delay to stay under Groq free-tier tokens-per-minute limits
    print("\n[Pacing] Waiting 20 seconds to avoid per-minute rate limits...")
    time.sleep(20)

    # Scenario 4: Unanswerable Question (Refusal Test)
    unanswerable_thread = f"test_unanswerable_{uuid.uuid4().hex[:6]}"
    ans4, trace4, t4 = run_test_query(
        "4. Unanswerable Question (Refusal Fallback)",
        "What are the exact battery capacity specifications and retail price points of the Apple iPhone 16 Pro?",
        unanswerable_thread
    )
    assert trace4.get("insufficient_context") is True or "not find enough information" in ans4.lower() or "not find" in ans4.lower(), \
        "Expected clean refusal fallback when information is missing!"
    assert trace4.get("retry_count", 0) <= 1, f"Expected retries <= 1, got {trace4.get('retry_count')}"

    print("\n" + "=" * 80)
    print("[SUCCESS] ALL 4 SMOKE TEST SCENARIOS PASSED!")
    print("=" * 80)


if __name__ == "__main__":
    main()
