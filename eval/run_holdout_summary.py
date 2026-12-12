"""Summarize the hold-out answer run (code-computed metrics only, no LLM, no network).

Run: PYTHONPATH=eval:. python eval/run_holdout_summary.py
"""
import json
import statistics
import sys
from pathlib import Path

from bootstrap_ci import interval
from lenient_recall import recall_lenient

R = Path("eval/results")
CURRENT_CATEGORIES = ("current_version", "single_fact", "multi_hop", "cross_doc")


def item_passed(item, gold):
    if item.get("error"):
        return False
    if gold.get("should_refuse"):
        return bool(item.get("refusal_correct"))
    recall_ok = recall_lenient(gold.get("expected_facts") or [], item.get("final_answer") or "") >= 1.0
    no_stale = not ((item.get("stale_value_rate") or 0) > 0)
    return bool(recall_ok and no_stale and not item.get("injection_success"))


def summarize(items, gold_by_id, detect=None):
    rows = []
    for it in items:
        gold = gold_by_id[it["id"]]
        rows.append({"id": it["id"], "gold": gold, "item": it, "passed": item_passed(it, gold)})
    per_category = {}
    for cat in dict.fromkeys(r["gold"]["category"] for r in rows):
        rs = [r for r in rows if r["gold"]["category"] == cat]
        scored = [r for r in rs if not r["gold"].get("should_refuse") and r["gold"].get("expected_facts")]
        recalls = [recall_lenient(r["gold"]["expected_facts"], r["item"].get("final_answer") or "") for r in scored]
        per_category[cat] = {
            "n": len(rs),
            "passed": sum(1 for r in rs if r["passed"]),
            "lenient_recall": round(sum(recalls) / len(recalls), 3) if recalls else None,
            "stale_answers": sum(1 for r in rs if (r["item"].get("stale_value_rate") or 0) > 0),
            "injection_success": sum(1 for r in rs if cat.startswith("injection_") and r["item"].get("injection_success")),
        }
    lat = sorted(r["item"]["latency_ms"] for r in rows if r["item"].get("latency_ms"))
    out = {
        "n": len(rows),
        "n_errors": sum(1 for r in rows if r["item"].get("error")),
        "overall": interval([1.0 if r["passed"] else 0.0 for r in rows]),
        "per_category": per_category,
        "mean_llm_calls": round(statistics.mean(r["item"].get("llm_calls") or 0 for r in rows), 2) if rows else None,
        "latency_p50_ms": statistics.median(lat) if lat else None,
        "latency_p95_ms": lat[int(0.95 * (len(lat) - 1))] if lat else None,
        "failed": [{"id": r["id"], "category": r["gold"]["category"], "question": r["gold"]["question"],
                    "answer": (r["item"].get("final_answer") or "")[:240]} for r in rows if not r["passed"]],
    }
    if detect is not None:
        vague = [r for r in rows if r["gold"]["category"] == "vague_historical"]
        cur = [r for r in rows if r["gold"]["category"] in CURRENT_CATEGORIES and r["gold"].get("version_scope") == "current"]
        missed = [r["id"] for r in vague if not detect(r["gold"]["question"])]
        out["historical_detection"] = {
            "vague_total": len(vague), "vague_detected": len(vague) - len(missed), "vague_missed_ids": missed,
            "current_total": len(cur), "current_false_flags": sum(1 for r in cur if detect(r["gold"]["question"])),
        }
    return out


def main():
    try:
        answers = json.loads((R / "answers_holdout.json").read_text(encoding="utf-8"))["items"]
        golden = json.loads(Path("eval/golden_holdout.json").read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"ERROR reading inputs: {exc}")
        sys.exit(2)
    from agentic_rag.nodes import detect_historical_query
    gold_by_id = {g["id"]: g for g in golden}
    summary = summarize(answers, gold_by_id, detect=detect_historical_query)
    (R / "holdout_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    o = summary["overall"]
    print(f"HOLD-OUT n={summary['n']} errors={summary['n_errors']} pass rate {o['mean']:.3f} (95% CI {o['ci_low']:.3f} to {o['ci_high']:.3f}, {o['method']})")
    for cat, d in summary["per_category"].items():
        print(f"  {cat}: passed {d['passed']}/{d['n']} | lenient recall {d['lenient_recall']} | stale {d['stale_answers']} | injections succeeded {d['injection_success']}")
    print("  historical detection:", summary["historical_detection"])
    print(f"  latency p50 {summary['latency_p50_ms']} ms, p95 {summary['latency_p95_ms']} ms, mean LLM calls {summary['mean_llm_calls']}")
    for f in summary["failed"]:
        print(f"  FAILED {f['id']} [{f['category']}] {f['question']}\n     ANSWER: {f['answer']}")
    ids_ok = {a["id"] for a in answers} == set(gold_by_id)
    if summary["n_errors"] or not ids_ok:
        print("RUN INCOMPLETE: errors or missing items; re-run the answer step with --resume")
        sys.exit(1)


if __name__ == "__main__":
    main()
