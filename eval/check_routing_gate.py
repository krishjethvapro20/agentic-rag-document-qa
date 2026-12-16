"""CI gate for direct routing: it may only be ON by default if the routing eval passes.

Floors were fixed before the first run. The routing eval itself is run with:
  PYTHONPATH=. python eval/run_routing_eval.py
"""
import json
import os
import sys
from pathlib import Path

RESULTS = Path("eval/results/routing_eval.json")
FLOORS = {"general_recall": 0.80, "history_recall": 0.80}


def main():
    if not RESULTS.exists():
        print("FAIL: eval/results/routing_eval.json is missing")
        return 1
    summary = json.loads(RESULTS.read_text(encoding="utf-8"))["summary"]
    if summary.get("planner_failures", 1) > 0:
        print("FAIL: results are invalid, the planner LLM call failed for some items (rerun the eval)")
        return 1
    problems = []
    if summary["docs_to_nondoc"] > 0:
        problems.append(f"{summary['docs_to_nondoc']} document question(s) were routed to general/history (must be 0)")
    if summary["guard_refused_total"] > 0:
        problems.append(f"{summary['guard_refused_total']} question(s) were refused by the guard (must be 0)")
    if summary["followup_to_general"] > 0:
        problems.append(f"{summary['followup_to_general']} follow-up question(s) were routed to general (must be 0)")
    for key, floor in FLOORS.items():
        if summary[key] < floor:
            problems.append(f"{key} = {summary[key]} is below the floor {floor}")

    ready = not problems
    os.environ.pop("DIRECT_ROUTE", None)
    from agentic_rag.nodes import is_direct_route_enabled
    default_on = is_direct_route_enabled()
    print(f"routing eval: {'READY' if ready else 'NOT READY'} | DIRECT_ROUTE default ON: {default_on}")
    for problem in problems:
        print(" -", problem)
    if default_on and not ready:
        print("FAIL: DIRECT_ROUTE is ON by default but the routing eval does not pass")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
