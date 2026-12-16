"""Routing evaluation: runs only the planner (real LLM) and records where each question is sent.

Run from the project root:  PYTHONPATH=. python eval/run_routing_eval.py
The questions were written before looking at any planner output, and the planner prompt was not tuned on them.
"""
import json
import os
import time
from pathlib import Path

os.environ["DIRECT_ROUTE"] = "true"

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

from agentic_rag import nodes  # noqa: E402

GOLDEN = Path("eval/golden_routing.json")
OUT = Path("eval/results/routing_eval.json")
SLEEP_SECONDS = 4.0  # keeps us under the free-tier token-per-minute limit


def run_item(item):
    messages = []
    for role, text in item.get("prior", []):
        messages.append(HumanMessage(content=text) if role == "user" else AIMessage(content=text))
    messages.append(HumanMessage(content=item["question"]))
    out = nodes.planner_node({"messages": messages, "summary": ""})
    if out.get("guard_refusal"):
        return "guard_refused"
    return out.get("route", "docs")


def main():
    items = json.loads(GOLDEN.read_text(encoding="utf-8"))["items"]
    rows = []
    for n, item in enumerate(items, 1):
        started = time.perf_counter()
        route = run_item(item)
        rows.append({
            "id": item["id"], "category": item["category"], "question": item["question"],
            "route": route, "accepted_routes": item["accepted_routes"],
            "correct": route in item["accepted_routes"],
            "seconds": round(time.perf_counter() - started, 2),
        })
        print(f"[{n}/{len(items)}] {item['id']} {item['category']:<8} -> {route}")
        time.sleep(SLEEP_SECONDS)

    def of(category):
        return [r for r in rows if r["category"] == category]

    docs, general, history, followup = of("docs"), of("general"), of("history"), of("followup")
    summary = {
        "items": len(rows),
        "docs_to_nondoc": sum(1 for r in docs if r["route"] in ("general", "history")),
        "guard_refused_total": sum(1 for r in rows if r["route"] == "guard_refused"),
        "general_recall": round(sum(r["correct"] for r in general) / len(general), 3),
        "history_recall": round(sum(r["correct"] for r in history) / len(history), 3),
        "followup_to_general": sum(1 for r in followup if r["route"] == "general"),
        "docs_correct": sum(r["correct"] for r in docs),
        "docs_total": len(docs),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    print("\nSUMMARY:", json.dumps(summary))


if __name__ == "__main__":
    main()
