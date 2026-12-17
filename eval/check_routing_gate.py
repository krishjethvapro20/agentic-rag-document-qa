"""CI gate for direct routing: it may only be ON by default if the routing evals pass.

Both the dev set and the frozen hold-out set must pass. Floors were fixed before the first run.
  PYTHONPATH=. python eval/run_routing_eval.py
  PYTHONPATH=. python eval/run_routing_eval.py --golden eval/golden_routing_holdout.json --out eval/results/routing_holdout_eval.json
"""
import json
import os
import sys
from pathlib import Path

RESULT_FILES = {
    "dev": Path("eval/results/routing_eval.json"),
    "holdout": Path("eval/results/routing_holdout_eval.json"),
}
FLOORS = {"general_recall": 0.80, "history_recall": 0.80}


def check(label, path):
    """Returns (summary, problems). summary is None when the results are missing or invalid."""
    if not path.exists():
        return None, [f"{label}: results file is missing ({path})"]
    summary = json.loads(path.read_text(encoding="utf-8"))["summary"]
    if summary.get("planner_failures", 1) > 0:
        return None, [f"{label}: results are invalid, the planner LLM call failed for some items (rerun the eval)"]
    problems = []
    if summary["docs_to_nondoc"] > 0:
        problems.append(f"{label}: {summary['docs_to_nondoc']} document question(s) were routed to general/history (must be 0)")
    if summary["guard_refused_total"] > 0:
        problems.append(f"{label}: {summary['guard_refused_total']} question(s) were refused by the guard (must be 0)")
    if summary["followup_to_general"] > 0:
        problems.append(f"{label}: {summary['followup_to_general']} follow-up question(s) were routed to general (must be 0)")
    for key, floor in FLOORS.items():
        if summary[key] is None or summary[key] < floor:
            problems.append(f"{label}: {key} = {summary[key]} is below the floor {floor}")
    return summary, problems


def main():
    all_problems = []
    for label, path in RESULT_FILES.items():
        summary, problems = check(label, path)
        if summary is None:
            print("FAIL:", problems[0])
            return 1
        print(f"{label}: general_recall={summary['general_recall']} history_recall={summary['history_recall']} "
              f"docs_to_nondoc={summary['docs_to_nondoc']} guard_refused={summary['guard_refused_total']}")
        all_problems += problems

    ready = not all_problems
    os.environ.pop("DIRECT_ROUTE", None)
    from agentic_rag.nodes import is_direct_route_enabled
    default_on = is_direct_route_enabled()
    print(f"routing eval: {'READY' if ready else 'NOT READY'} | DIRECT_ROUTE default ON: {default_on}")
    for problem in all_problems:
        print(" -", problem)
    if default_on and not ready:
        print("FAIL: DIRECT_ROUTE is ON by default but the routing evals do not pass")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
