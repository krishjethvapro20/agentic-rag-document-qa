"""
E2E versioning check (not a pytest test).
Sets DATA_DIR to a fresh temp dir before importing agentic_rag, indexes
versioned leave-policy docs, and verifies version-aware answers through the
real graph/stream_answer path with the real LLM.
"""

import os
import re
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

# DATA_DIR must be set before importing agentic_rag so all storage is isolated.
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="e2e_versioning_check_")

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

# Ensure Windows console supports UTF-8 encoding
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from agentic_rag.config import wait_for_embeddings  # noqa: E402
from agentic_rag.ingestion import index_document  # noqa: E402
from agentic_rag.graph import stream_answer  # noqa: E402

SAMPLE_DIR = BASE_DIR / "sample_docs_versioned"
FILES = [
    "leave_policy_v1.txt",
    "leave_policy_v2.txt",
    "expense_policy_v1.txt",
    "expense_policy_v2.txt",
]

CITATION_PATTERN = re.compile(r"\[\s*[^,\[\]]+?(?:,\s*v\d+)?,\s*p\.?\s*\d+\s*\]", re.IGNORECASE)
REFUSAL_TEMPLATE = (
    "I could not find enough information in the uploaded documents to answer this question. "
    "You can try rephrasing it or uploading a more relevant document."
)


def citation_for(answer: str, filename: str):
    for match in CITATION_PATTERN.finditer(answer):
        if filename.lower() in match.group(0).lower():
            return match.group(0)
    return None


def run_query(question: str, thread_id: str) -> str:
    final_answer = ""
    for event in stream_answer(question, thread_id):
        if event.get("type") == "done":
            final_answer = event.get("final_answer", "")
    return final_answer


def main() -> None:
    data_dir = Path(os.environ["DATA_DIR"])
    for name in FILES:
        shutil.copy2(SAMPLE_DIR / name, data_dir / name)

    print(f"DATA_DIR: {data_dir}")

    print("[SETUP] Waiting for embedding model to finish loading (timeout: 300s)...")
    if not wait_for_embeddings(timeout=300.0):
        print("[FAILED] Embedding model did not finish loading within 300 seconds.")
        sys.exit(1)
    print("[SETUP] Embedding model is ready.")

    answers = {}

    res = index_document(str(data_dir / "leave_policy_v1.txt"))
    print(f"Index leave_policy_v1.txt: {res.get('status')}")
    q1 = "How many days of annual leave?"
    answers["Q1"] = run_query(q1, f"e2e_q1_{uuid.uuid4().hex[:6]}")

    res = index_document(str(data_dir / "leave_policy_v2.txt"))
    print(f"Index leave_policy_v2.txt: {res.get('status')}")
    q2 = "How many days of annual leave?"
    answers["Q2"] = run_query(q2, f"e2e_q2_{uuid.uuid4().hex[:6]}")

    q3 = "According to leave policy v1, how many days?"
    answers["Q3"] = run_query(q3, f"e2e_q3_{uuid.uuid4().hex[:6]}")

    q4 = "What is the bereavement leave policy?"
    answers["Q4"] = run_query(q4, f"e2e_q4_{uuid.uuid4().hex[:6]}")

    questions = {"Q1": q1, "Q2": q2, "Q3": q3, "Q4": q4}
    for key in ["Q1", "Q2", "Q3", "Q4"]:
        print(f"\n=== {key} ===")
        print(f"Question: {questions[key]}")
        print(f"Answer: {answers[key]}")
        citations = CITATION_PATTERN.findall(answers[key])
        print(f"Citations: {citations}")

    a1, a2, a3, a4 = answers["Q1"], answers["Q2"], answers["Q3"], answers["Q4"]

    q1_pass = ("15" in a1) and citation_for(a1, "leave_policy_v1.txt") is not None
    q2_pass = ("21" in a2) and ("15" not in a2) and citation_for(a2, "leave_policy_v2.txt") is not None
    q3_pass = ("15" in a3) and citation_for(a3, "leave_policy_v1.txt") is not None
    q4_pass = REFUSAL_TEMPLATE.lower() in a4.lower()

    print("\n=== PASS/FAIL ===")
    for label, ok in [("Q1", q1_pass), ("Q2", q2_pass), ("Q3", q3_pass), ("Q4", q4_pass)]:
        print(f"{label}: {'PASS' if ok else 'FAIL'}")

    if not (q1_pass and q2_pass and q3_pass and q4_pass):
        sys.exit(1)


if __name__ == "__main__":
    main()
