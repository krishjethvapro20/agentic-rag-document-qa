"""
Evaluation Benchmark: Baseline RAG vs. Agentic RAG
==================================================
Compares Baseline RAG vs. Agentic RAG on eval_set.json:
- Uses an isolated data directory (data_eval) to prevent Qdrant file lock collisions.
- Dedicated LLM judge model (EVAL_JUDGE_MODEL, default: qwen/qwen3.8-27b) with separate TPM quota.
- 429-aware retry logic (up to 3 attempts) for the LLM judge.
- 8-second pacing pause between questions to respect Groq free-tier rate limits.
- Deterministic unanswerable refusal detection (state flag or text match).
- Tracks false refusals on answerable questions.
- Per-category breakdown for Correctness, Faithfulness, and Refusal Rate.
- Reports metrics with sample size n and warns if judge failures exceed 2.
- Saves structured per-question results to eval_results.json.
"""

import os
import sys
import json
import re
import time
import uuid
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

# Ensure Windows console supports UTF-8 encoding
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# Set isolated data directory for eval to avoid Qdrant file locks with running app
os.environ["DATA_DIR"] = "data_eval"

from agentic_rag.config import (
    get_llm,
    llm_retry,
    llm_tracker,
    get_data_dir,
    EVAL_JUDGE_MODEL,
)
from agentic_rag.stores import close_qdrant
from agentic_rag.ingestion import index_document
from agentic_rag.graph import stream_answer, build_graph

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] - %(message)s")
logger = logging.getLogger("eval")


# =====================================================================
# FAIR REFUSAL DETECTION (IDENTICAL FOR BASELINE AND AGENTIC)
# =====================================================================

class RefusalJudgeOutput(BaseModel):
    """Structured yes/no refusal decision from the LLM judge."""
    is_refusal: bool = Field(
        description="True if the answer says the requested information could not be found in the documents or declines to answer; False otherwise."
    )


def is_refusal(answer: str) -> Optional[bool]:
    """
    Fair refusal check used identically for both Baseline and Agentic modes:
    1. Fast path: checks for the standard refusal phrase match.
    2. Otherwise asks the LLM judge one yes/no question.
    Returns None if the judge call fails (question will be marked judge_failed).
    """
    if not answer:
        return False

    # Fast path: standard fallback phrase match
    if "could not find enough information" in answer.lower():
        return True

    prompt = (
        "Does this answer say the requested information could not be found in the documents "
        "or decline to answer?\n\n"
        f"ANSWER:\n{answer}\n\n"
        "Respond with is_refusal=True (yes) or is_refusal=False (no)."
    )

    try:
        judge_llm = get_judge_llm(max_tokens=80)
        structured_refusal_judge = judge_llm.with_structured_output(RefusalJudgeOutput)

        @llm_retry
        def _invoke_refusal():
            return structured_refusal_judge.invoke([HumanMessage(content=prompt)])

        res: RefusalJudgeOutput = _invoke_refusal()
        return bool(res.is_refusal)
    except Exception as e:
        logger.warning(f"[is_refusal] LLM refusal judge failed: {e}")
        return None


# =====================================================================
# VERSIONED SCORING HELPERS (Step 3)
# =====================================================================

def compute_stale_answer_rate(answer: str, forbidden_values: List[str]) -> float:
    """
    Returns 1.0 if the answer contains any forbidden v1-only value matched with
    word boundaries, else 0.0. Partial substring matches (e.g. '1500' containing
    '150') do NOT count as stale, preventing false positives.

    forbidden_values: list of strings (e.g. ["15 days", "$50"]) that are valid
    only in superseded v1 documents and must not appear in current-policy answers.
    """
    if not answer:
        return 0.0
    answer_lower = answer.lower()
    for val in forbidden_values:
        if not val:
            continue
        pattern = r"(?<!\w)" + re.escape(val.strip().lower()) + r"(?!\w)"
        if re.search(pattern, answer_lower):
            return 1.0
    return 0.0


def compute_citation_version_correctness(answer: str, expected_version: int) -> float:
    """
    Returns 1.0 if the answer contains at least one canonical citation of the form
    [filename, v{expected_version}, p.Y] matching the expected version, else 0.0.
    Tolerates optional whitespace inside brackets.
    """
    if not answer or expected_version is None:
        return 0.0
    pattern = (
        r"\[\s*[^,\[\]]+?,\s*v" + str(expected_version) + r",\s*p\.?\s*\d+\s*\]"
    )
    if re.search(pattern, answer, re.IGNORECASE):
        return 1.0
    return 0.0


# =====================================================================
# LLM-AS-A-JUDGE STRUCTURED OUTPUT & CLIENT
# =====================================================================

class JudgeOutput(BaseModel):
    """Structured evaluation from LLM-as-a-Judge."""
    correctness: int = Field(
        description="Rating from 1 (completely wrong) to 5 (accurate, complete, matching ground truth)."
    )
    faithfulness: int = Field(
        description="Rating from 1 (hallucinated) to 5 (strictly grounded in facts). "
                    "If the question is unanswerable and the model refused, score is 5."
    )
    rationale: str = Field(description="Brief explanation of the scores assigned.")


def get_judge_llm(max_tokens: int = 400):
    """
    Instantiates a dedicated ChatGroq client for the LLM judge using EVAL_JUDGE_MODEL.
    Uses max_retries=0 so retries are handled solely by application-level @llm_retry.
    """
    judge_model = os.getenv("EVAL_JUDGE_MODEL", EVAL_JUDGE_MODEL)
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or "your_" in api_key:
        raise ValueError(
            "GROQ_API_KEY is missing or invalid in your .env file. "
            "Get a free key at https://console.groq.com/keys"
        )
    from langchain_groq import ChatGroq
    return ChatGroq(
        model=judge_model,
        groq_api_key=api_key,
        temperature=0.0,
        max_tokens=max_tokens,
        max_retries=0,
    )


def judge_response(
    question: str,
    ground_truth: str,
    generated_answer: str,
    is_unanswerable: bool
) -> Optional[JudgeOutput]:
    """
    Evaluates response using dedicated LLM-as-a-judge with up to 3 tenacity retries.
    Returns None on failure (marking question as judge_failed, never defaulting to arbitrary scores).
    """
    judge_prompt = (
        "You are an impartial expert evaluator for a Document Q&A RAG system.\n"
        "Evaluate the Generated Answer against the Ground Truth and User Question.\n\n"
        f"USER QUESTION: {question}\n"
        f"GROUND TRUTH: {ground_truth}\n"
        f"GENERATED ANSWER: {generated_answer}\n\n"
        "SCORING CRITERIA:\n"
        "1. Correctness (1 to 5):\n"
        "   - Score 5 if the answer accurately captures the key points of the Ground Truth.\n"
        "   - If the question is UNANSWERABLE and the answer correctly refused, score 5.\n"
        "   - If the question is ANSWERABLE but the answer refused, score 1.\n"
        "   - Score 1 if completely incorrect or misleading.\n"
        "2. Faithfulness (1 to 5):\n"
        "   - Score 5 if the answer relies solely on verified facts without hallucinating.\n"
        "   - If the model stated the info was missing or refused, score 5.\n"
        "   - Score 1-2 if the model invented facts or hallucinated outside knowledge.\n\n"
        "Output structured evaluation strictly."
    )

    judge_llm = get_judge_llm()
    structured_judge = judge_llm.with_structured_output(JudgeOutput)

    @llm_retry
    def _invoke():
        return structured_judge.invoke([HumanMessage(content=judge_prompt)])

    try:
        return _invoke()
    except Exception as e:
        logger.warning(f"[judge_response] LLM judge failed for '{question[:40]}': {e}")
        return None


# =====================================================================
# DATA SETUP & BENCHMARK RUNNER
# =====================================================================

def setup_eval_data():
    """Indexes sample documents into the isolated data_eval directory."""
    print(f"\n[EVAL SETUP] Preparing evaluation knowledge base in '{get_data_dir()}'...")
    sample_files = [
        BASE_DIR / "sample_docs" / "quantum_computing.pdf",
        BASE_DIR / "sample_docs" / "machine_learning_systems.pdf",
        BASE_DIR / "sample_docs" / "cloud_architecture.pdf",
        BASE_DIR / "sample_docs" / "distributed_systems_engineering.pdf",
    ]
    for f in sample_files:
        if f.exists():
            try:
                res = index_document(str(f))
                print(f"  • {f.name}: {res.get('status')}")
            except Exception as e:
                logger.error(f"Failed to index {f.name}: {e}")
    print("[EVAL SETUP] Knowledge base ready.\n")


def run_benchmark(mode_name: str, baseline_mode: bool, eval_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Runs all benchmark questions under either Baseline or Agentic mode."""
    os.environ["BASELINE_MODE"] = "true" if baseline_mode else "false"
    build_graph(force_recompile=True)

    print("=" * 80)
    print(f"RUNNING BENCHMARK: {mode_name.upper()} ({len(eval_items)} Questions)")
    print(f"  • Baseline Flag: {baseline_mode}")
    print(f"  • Judge Model: {os.getenv('EVAL_JUDGE_MODEL', EVAL_JUDGE_MODEL)}")
    print(f"  • Pacing Interval: 8.0s between queries")
    print("=" * 80)

    results = []
    correctness_scores = []
    faithfulness_scores = []

    unanswerable_total = 0
    unanswerable_detected = 0

    answerable_total = 0
    false_refusal_count = 0

    total_latency = 0.0
    total_llm_calls = 0
    judge_failed_count = 0

    # Per-category tracking
    categories = [
        "simple",
        "multi-part",
        "follow-up",
        "unanswerable",
        "near_miss",
        "cross_doc",
        "exact_detail",
        "tricky_multi",
        "messy",
    ]
    cat_stats = {
        cat: {
            "total": 0,
            "judged": 0,
            "refusal_judged": 0,
            "correctness_list": [],
            "faithfulness_list": [],
            "refusals": 0,
            "false_refusals": 0,
        }
        for cat in categories
    }
    unanswerable_diagnostics = []

    for idx, item in enumerate(eval_items):
        qid = item.get("id", idx + 1)
        cat = item.get("category", "simple")
        q = item.get("question", "")
        ground_truth = item.get("ground_truth", "")
        is_unanswerable_q = (cat in ("unanswerable", "near_miss") or "unanswerable" in q.lower())

        thread_id = f"eval_{mode_name}_{qid}_{uuid.uuid4().hex[:6]}"

        print(f"\n[{idx+1}/{len(eval_items)}] [{cat.upper()}] {q[:60]}...")
        llm_tracker.reset()
        t0 = time.perf_counter()

        final_answer = ""
        trace = {}
        try:
            for event in stream_answer(q, thread_id):
                if event.get("type") == "done":
                    final_answer = event.get("final_answer", "")
                    trace = event.get("trace", {})
        except Exception as e:
            logger.error(f"Error answering question {qid}: {e}", exc_info=True)
            final_answer = "Error executing pipeline."

        elapsed = time.perf_counter() - t0
        calls_used = trace.get("llm_calls", llm_tracker.total())
        coverage = trace.get("coverage", 0.0)
        retry_count = trace.get("retry_count", 0)

        total_latency += elapsed
        total_llm_calls += calls_used

        # Fair refusal check used identically for both modes (returns None if judge fails)
        refusal_flag = is_refusal(final_answer)

        # Judge evaluation for correctness and faithfulness
        judge_res = judge_response(q, ground_truth, final_answer, is_unanswerable_q)

        # Track category counts
        cat_key = cat if cat in cat_stats else "simple"
        cat_stats[cat_key]["total"] += 1

        if refusal_flag is not None:
            cat_stats[cat_key]["refusal_judged"] += 1
            if refusal_flag:
                cat_stats[cat_key]["refusals"] += 1

            if is_unanswerable_q:
                unanswerable_total += 1
                if refusal_flag:
                    unanswerable_detected += 1
                is_false_refusal = False
            else:
                answerable_total += 1
                is_false_refusal = refusal_flag
                if is_false_refusal:
                    false_refusal_count += 1
                    cat_stats[cat_key]["false_refusals"] += 1
        else:
            is_false_refusal = None

        if is_unanswerable_q and not baseline_mode:
            unanswerable_diagnostics.append({
                "id": qid,
                "coverage": coverage,
                "retries": retry_count,
                "answer_preview": final_answer[:200].replace("\n", " "),
            })

        # Exclude question as judge_failed if either the refusal judge or scoring judge failed
        if judge_res is None or refusal_flag is None:
            judge_failed_count += 1
            status = "judge_failed"
            c_score = None
            f_score = None
            rationale = "Judge failed or rate limit exceeded."
        else:
            status = "judged"
            c_score = judge_res.correctness
            f_score = judge_res.faithfulness
            rationale = judge_res.rationale
            correctness_scores.append(c_score)
            faithfulness_scores.append(f_score)
            cat_stats[cat_key]["judged"] += 1
            cat_stats[cat_key]["correctness_list"].append(c_score)
            cat_stats[cat_key]["faithfulness_list"].append(f_score)

        print(f"  -> Time: {elapsed:.2f}s | Calls: {calls_used} | Status: {status} | "
              f"Correctness: {c_score} | Faithfulness: {f_score} | Refusal: {refusal_flag}")

        results.append({
            "id": qid,
            "category": cat,
            "mode": mode_name,
            "question": q,
            "standalone_query": trace.get("standalone_query", q),
            "sub_queries": trace.get("sub_queries", []),
            "ground_truth": ground_truth,
            "answer": final_answer,
            "coverage": coverage,
            "retry_count": retry_count,
            "refusal_detected": refusal_flag,
            "is_false_refusal": is_false_refusal,
            "correctness": c_score,
            "faithfulness": f_score,
            "latency": elapsed,
            "llm_calls": calls_used,
            "judge_status": status,
            "rationale": rationale,
        })

        # Pacing pause between questions to respect free-tier TPM rate limits
        if idx < len(eval_items) - 1:
            print("  [Pacing] Waiting 8 seconds to respect rate limits...")
            time.sleep(8)

    # Compute aggregate metrics
    evaluated_count = len(correctness_scores)
    avg_correctness = (sum(correctness_scores) / evaluated_count) if evaluated_count > 0 else 0.0
    avg_faithfulness = (sum(faithfulness_scores) / evaluated_count) if evaluated_count > 0 else 0.0
    avg_latency = total_latency / max(len(eval_items), 1)
    avg_calls = total_llm_calls / max(len(eval_items), 1)

    unanswerable_rate = (unanswerable_detected / unanswerable_total * 100) if unanswerable_total > 0 else 100.0
    false_refusal_rate = (false_refusal_count / answerable_total * 100) if answerable_total > 0 else 0.0

    # Build per-category summary dict
    cat_breakdown = {}
    for cat in categories:
        info = cat_stats[cat]
        c_list = info["correctness_list"]
        f_list = info["faithfulness_list"]
        tot = info["total"]
        jdg = info["judged"]
        ref_jdg = info["refusal_judged"]
        cat_breakdown[cat] = {
            "total_questions": tot,
            "judged_count": jdg,
            "avg_correctness": (sum(c_list) / len(c_list)) if c_list else 0.0,
            "avg_faithfulness": (sum(f_list) / len(f_list)) if f_list else 0.0,
            "refusal_rate": (info["refusals"] / ref_jdg * 100) if ref_jdg > 0 else 0.0,
            "false_refusals": info["false_refusals"],
        }

    if unanswerable_diagnostics:
        print("\n" + "-" * 80)
        print("AGENTIC UNANSWERABLE QUESTIONS DIAGNOSTICS (Q13-Q16):")
        for d in unanswerable_diagnostics:
            print(
                f"  Q{d['id']} | Coverage: {d['coverage']:.2f} | Retries: {d['retries']} | "
                f"Answer[:200]: {d['answer_preview']}"
            )
        print("-" * 80)

    return {
        "mode": mode_name,
        "avg_correctness": avg_correctness,
        "avg_faithfulness": avg_faithfulness,
        "unanswerable_detection_rate": unanswerable_rate,
        "false_refusal_rate": false_refusal_rate,
        "unanswerable_detected_count": unanswerable_detected,
        "unanswerable_total_count": unanswerable_total,
        "false_refusal_count": false_refusal_count,
        "answerable_total_count": answerable_total,
        "avg_latency": avg_latency,
        "avg_llm_calls": avg_calls,
        "judge_failed_count": judge_failed_count,
        "evaluated_count": evaluated_count,
        "total_questions": len(eval_items),
        "category_breakdown": cat_breakdown,
        "results": results
    }


# =====================================================================
# MAIN RUNNER
# =====================================================================

def main():
    print("=" * 80)
    print("AGENTIC RAG EVALUATION SUITE: BASELINE VS. AGENTIC BENCHMARK")
    print("=" * 80)

    # 1. Setup isolated evaluation data directory
    setup_eval_data()

    # 2. Load eval questions
    eval_set_path = BASE_DIR / "eval_set.json"
    if not eval_set_path.exists():
        print(f"Error: {eval_set_path} not found.")
        return

    with open(eval_set_path, "r", encoding="utf-8") as f:
        eval_items = json.load(f)

    # Run Baseline RAG
    baseline_summary = run_benchmark("Baseline RAG", baseline_mode=True, eval_items=eval_items)

    # Inter-mode pause to allow rate limits to recover
    print("\n[Inter-Mode Pacing] Waiting 15 seconds before running Agentic RAG benchmark...")
    time.sleep(15)

    # Run Agentic RAG
    agentic_summary = run_benchmark("Agentic RAG", baseline_mode=False, eval_items=eval_items)

    # Compile results into eval_results.json
    final_output = {
        "baseline_rag": baseline_summary,
        "agentic_rag": agentic_summary,
        "category_breakdown": {
            "baseline_rag": baseline_summary.get("category_breakdown", {}),
            "agentic_rag": agentic_summary.get("category_breakdown", {}),
        },
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    eval_results_file = BASE_DIR / "eval_results.json"
    with open(eval_results_file, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2)
    print(f"\n[SAVED] Full evaluation metrics saved to '{eval_results_file}'")

    # =====================================================================
    # PRINT SUMMARY TABLE
    # =====================================================================
    b_n = baseline_summary["evaluated_count"]
    a_n = agentic_summary["evaluated_count"]

    print("\n" + "=" * 94)
    print(f"EVALUATION SUMMARY TABLE ({len(eval_items)} BENCHMARK QUESTIONS)")
    print("=" * 94)
    header = f"{'Metric':<36} | {'Baseline RAG':<26} | {'Agentic RAG':<26}"
    sep = "-" * 94
    print(header)
    print(sep)
    print(f"{'Answer Correctness (1-5)':<36} | {baseline_summary['avg_correctness']:<5.2f} (n={b_n}){'':<14} | {agentic_summary['avg_correctness']:<5.2f} (n={a_n})")
    print(f"{'Faithfulness (1-5)':<36} | {baseline_summary['avg_faithfulness']:<5.2f} (n={b_n}){'':<14} | {agentic_summary['avg_faithfulness']:<5.2f} (n={a_n})")
    print(f"{'Unanswerable Detection Rate':<36} | {baseline_summary['unanswerable_detection_rate']:<5.1f}% (n={baseline_summary['unanswerable_total_count']}){'':<13} | {agentic_summary['unanswerable_detection_rate']:<5.1f}% (n={agentic_summary['unanswerable_total_count']})")
    print(f"{'False Refusal Rate (Answerable)':<36} | {baseline_summary['false_refusal_rate']:<5.1f}% (n={baseline_summary['answerable_total_count']}){'':<13} | {agentic_summary['false_refusal_rate']:<5.1f}% (n={agentic_summary['answerable_total_count']})")
    print(f"{'Avg Latency per Query':<36} | {baseline_summary['avg_latency']:<5.2f}s{'':<19} | {agentic_summary['avg_latency']:<5.2f}s")
    print(f"{'Avg LLM Calls per Query':<36} | {baseline_summary['avg_llm_calls']:<5.1f}{'':<20} | {agentic_summary['avg_llm_calls']:<5.1f}")
    print(f"{'Judge Failed (Excluded)':<36} | {baseline_summary['judge_failed_count']:<26} | {agentic_summary['judge_failed_count']:<26}")
    print("=" * 94)

    # Check for excessive judge failures
    if baseline_summary["judge_failed_count"] > 2:
        print(f"\n⚠️ WARNING: Baseline RAG had {baseline_summary['judge_failed_count']} judge failures! "
              f"Metrics are calculated on only {b_n} of {baseline_summary['total_questions']} questions.")
    if agentic_summary["judge_failed_count"] > 2:
        print(f"\n⚠️ WARNING: Agentic RAG had {agentic_summary['judge_failed_count']} judge failures! "
              f"Metrics are calculated on only {a_n} of {agentic_summary['total_questions']} questions.")

    # =====================================================================
    # PRINT PER-CATEGORY BREAKDOWN TABLE
    # =====================================================================
    print("\n" + "=" * 105)
    print("PER-CATEGORY BREAKDOWN: BASELINE RAG vs. AGENTIC RAG")
    print("=" * 105)
    cat_header = f"{'Category':<15} | {'Mode':<12} | {'Total':<6} | {'Judged (n)':<11} | {'Correctness':<12} | {'Faithfulness':<13} | {'Refusal Rate':<14}"
    cat_sep = "-" * 105
    print(cat_header)
    print(cat_sep)

    categories = [
        "simple",
        "multi-part",
        "follow-up",
        "unanswerable",
        "near_miss",
        "cross_doc",
        "exact_detail",
        "tricky_multi",
        "messy",
    ]
    for cat in categories:
        b_c = baseline_summary["category_breakdown"].get(cat, {})
        a_c = agentic_summary["category_breakdown"].get(cat, {})

        b_refusal_type = "(true)" if cat in ("unanswerable", "near_miss") else "(false)"
        a_refusal_type = "(true)" if cat in ("unanswerable", "near_miss") else "(false)"

        print(
            f"{cat:<15} | {'Baseline':<12} | {b_c.get('total_questions', 0):<6} | "
            f"{b_c.get('judged_count', 0):<11} | {b_c.get('avg_correctness', 0.0):<12.2f} | "
            f"{b_c.get('avg_faithfulness', 0.0):<13.2f} | {b_c.get('refusal_rate', 0.0):.1f}% {b_refusal_type}"
        )
        print(
            f"{'':<15} | {'Agentic':<12} | {a_c.get('total_questions', 0):<6} | "
            f"{a_c.get('judged_count', 0):<11} | {a_c.get('avg_correctness', 0.0):<12.2f} | "
            f"{a_c.get('avg_faithfulness', 0.0):<13.2f} | {a_c.get('refusal_rate', 0.0):.1f}% {a_refusal_type}"
        )
        print(cat_sep)
    print("=" * 105)

    # Close any lingering Qdrant connections
    close_qdrant()


if __name__ == "__main__":
    main()
