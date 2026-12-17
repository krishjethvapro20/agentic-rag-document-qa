"""Routing evaluation: runs only the planner (real LLM) and records where each question is sent.

Run from the project root:
  PYTHONPATH=. python eval/run_routing_eval.py [--golden FILE] [--out FILE]

The planner silently falls back to the "docs" route when its LLM call fails (for example on a rate limit).
That would look like a wrong route, so every failure is detected, retried, and recorded per item.
"""
import argparse
import json
import logging
import os
import time
from pathlib import Path

os.environ["DIRECT_ROUTE"] = "true"

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

from agentic_rag import nodes  # noqa: E402
from agentic_rag.llm_gateway import get_gateway  # noqa: E402

SLEEP_SECONDS = 4.0  # keeps us under the free-tier limits
MAX_ATTEMPTS = 3
RETRY_WAIT_SECONDS = 20
MAX_CONSECUTIVE_FAILURES = 3


class _FailureCatcher(logging.Handler):
    """Collects the warning that the planner logs when its LLM call fails."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        message = record.getMessage()
        if "Structured planner failed" in message:
            self.messages.append(message)


CATCHER = _FailureCatcher()
logging.getLogger("agentic_rag.nodes").addHandler(CATCHER)


def run_item(item):
    messages = []
    for role, text in item.get("prior", []):
        messages.append(HumanMessage(content=text) if role == "user" else AIMessage(content=text))
    messages.append(HumanMessage(content=item["question"]))
    out = nodes.planner_node({"messages": messages, "summary": ""})
    if out.get("guard_refusal"):
        return "guard_refused"
    return out.get("route", "docs")


def run_with_retry(item):
    route, failure = "docs", None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        CATCHER.messages.clear()
        get_gateway().reset_for_query()  # same per-question call budget reset that stream_answer does
        route = run_item(item)
        if not CATCHER.messages:
            return route, attempt, None
        failure = CATCHER.messages[-1][:200]
        if attempt < MAX_ATTEMPTS:
            time.sleep(RETRY_WAIT_SECONDS * attempt)
    return route, MAX_ATTEMPTS, failure


def ratio(rows):
    return round(sum(r["correct"] for r in rows) / len(rows), 3) if rows else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", default="eval/golden_routing.json")
    parser.add_argument("--out", default="eval/results/routing_eval.json")
    args = parser.parse_args()
    golden, out_path = Path(args.golden), Path(args.out)

    items = json.loads(golden.read_text(encoding="utf-8"))["items"]
    rows = []
    consecutive = 0
    for n, item in enumerate(items, 1):
        started = time.perf_counter()
        route, attempts, failure = run_with_retry(item)
        rows.append({
            "id": item["id"], "category": item["category"], "question": item["question"],
            "route": route, "accepted_routes": item["accepted_routes"],
            "correct": route in item["accepted_routes"],
            "planner_failed": failure is not None, "failure": failure, "attempts": attempts,
            "seconds": round(time.perf_counter() - started, 2),
        })
        flag = "  PLANNER FAILED: " + failure if failure else ""
        print(f"[{n}/{len(items)}] {item['id']} {item['category']:<8} -> {route} (attempts: {attempts}){flag}")
        consecutive = consecutive + 1 if failure else 0
        if consecutive >= MAX_CONSECUTIVE_FAILURES:
            raise SystemExit("Too many planner failures in a row (probably rate limited). Nothing was saved. Wait a few minutes and rerun.")
        time.sleep(SLEEP_SECONDS)

    def of(category):
        return [r for r in rows if r["category"] == category]

    docs, general, history, followup = of("docs"), of("general"), of("history"), of("followup")
    summary = {
        "golden_file": str(golden),
        "items": len(rows),
        "planner_failures": sum(1 for r in rows if r["planner_failed"]),
        "docs_to_nondoc": sum(1 for r in docs if r["route"] in ("general", "history")),
        "guard_refused_total": sum(1 for r in rows if r["route"] == "guard_refused"),
        "general_recall": ratio(general),
        "history_recall": ratio(history),
        "followup_to_general": sum(1 for r in followup if r["route"] == "general"),
        "docs_correct": sum(r["correct"] for r in docs),
        "docs_total": len(docs),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    print("\nSUMMARY:", json.dumps(summary))


if __name__ == "__main__":
    main()
