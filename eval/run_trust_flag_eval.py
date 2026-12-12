"""Pipeline run with LOW_CONFIDENCE_REFUSAL=true on the items where the retrieval score is low, compared with the saved answers.

Items: every unanswerable question plus every answerable one whose top rerank score (eval/results/trust_study.json) is below 0.
Decision rule, fixed before the run: default ON only if no previously correct answer is lost and at least 8 unanswerable questions are refused early.

Run: PYTHONPATH=eval:. python eval/run_trust_flag_eval.py
"""
import json
import os
import re
import tempfile
import uuid
from pathlib import Path

from lenient_recall import recall_lenient

EVAL = Path(__file__).resolve().parent
REFUSAL_PREFIX = "I could not find enough information"
MIN_EARLY_REFUSALS = 8


def _has(answer, fact):
    return re.search(r"(?<!\w)" + re.escape(str(fact).lower()) + r"(?!\w)", (answer or "").lower()) is not None


def is_refusal(answer):
    return (answer or "").strip().startswith(REFUSAL_PREFIX)


def is_correct(gold, answer):
    if gold.get("should_refuse"):
        return is_refusal(answer)
    if is_refusal(answer) or (answer or "").startswith("An error occurred"):
        return False
    if recall_lenient(gold.get("expected_facts") or [], answer or "") < 1.0:
        return False
    return not any(_has(answer, f) for f in gold.get("forbidden_facts") or [])


def evaluate_item(gold, before, after):
    trust = after.get("trust") or {}
    return {
        "id": gold["id"], "category": gold["category"], "unanswerable": bool(gold.get("should_refuse")),
        "correct_before": is_correct(gold, before.get("final_answer")),
        "correct_after": is_correct(gold, after.get("final_answer")),
        "refused_before": is_refusal(before.get("final_answer")),
        "refused_after": is_refusal(after.get("final_answer")),
        "early_refusal": bool(trust.get("would_refuse")) and is_refusal(after.get("final_answer")),
        "calls_before": before.get("llm_calls") or 0, "calls_after": after.get("llm_calls") or 0,
        "error": (after.get("final_answer") or "").startswith("An error occurred"),
        "top_rerank": trust.get("top_rerank"),
    }


def summarize(items):
    un = [i for i in items if i["unanswerable"]]
    an = [i for i in items if not i["unanswerable"]]
    lost = [i["id"] for i in an if i["correct_before"] and not i["correct_after"]]
    lost_early = [i["id"] for i in an if i["correct_before"] and not i["correct_after"] and i["early_refusal"]]
    early = sum(1 for i in un if i["early_refusal"])
    out = {
        "n": len(items), "errors": sum(1 for i in items if i["error"]),
        "unanswerable": {"n": len(un), "refused_before": sum(i["refused_before"] for i in un),
                         "refused_after": sum(i["refused_after"] for i in un), "early_refusals": early,
                         "calls_before": sum(i["calls_before"] for i in un), "calls_after": sum(i["calls_after"] for i in un)},
        "answerable": {"n": len(an), "correct_before": sum(i["correct_before"] for i in an),
                       "correct_after": sum(i["correct_after"] for i in an), "lost": lost, "lost_to_early_refusal": lost_early,
                       "refused_after": sum(i["refused_after"] for i in an),
                       "calls_before": sum(i["calls_before"] for i in an), "calls_after": sum(i["calls_after"] for i in an)},
    }
    out["decision"] = "on" if (not lost and early >= MIN_EARLY_REFUSALS and not out["errors"]) else "off"
    return out


def main():
    os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="trustflag_")
    os.environ["VERSIONING_ENABLED"] = "true"
    os.environ["LOW_CONFIDENCE_REFUSAL"] = "true"
    from agentic_rag.config import wait_for_embeddings
    wait_for_embeddings(timeout=300.0)
    from agentic_rag.graph import stream_answer
    from agentic_rag.ingestion import index_document

    manifest = json.loads((EVAL / "corpus_manifest.json").read_text(encoding="utf-8"))
    manifest.sort(key=lambda e: (e.get("role") != "versioned", e.get("version") or 0))
    for entry in manifest:
        index_document(str(EVAL / "corpus" / entry["file"]))

    gold = {x["id"]: x for x in json.loads((EVAL / "golden.json").read_text(encoding="utf-8")) + json.loads((EVAL / "golden_holdout.json").read_text(encoding="utf-8"))}

    def load(name):
        d = json.loads((EVAL / "results" / name).read_text(encoding="utf-8"))
        return {i["id"]: i for i in (d["items"] if isinstance(d, dict) else d)}

    before = {**load("answers_full.json"), **load("answers_holdout.json")}
    rows = json.loads((EVAL / "results" / "trust_study.json").read_text(encoding="utf-8"))["rows"]
    chosen = [r["id"] for r in rows if r["group"] == "refuse" or (r.get("top_rerank") is not None and r["top_rerank"] < 0)]

    results = []
    for item_id in chosen:
        after = {}
        for event in stream_answer(gold[item_id]["question"], str(uuid.uuid4())):
            if event.get("type") == "done":
                after = {"final_answer": event.get("final_answer") or "", "llm_calls": event.get("trace", {}).get("llm_calls", 0),
                         "trust": event.get("trace", {}).get("trust") or {}}
        res = evaluate_item(gold[item_id], before[item_id], after)
        res["answer_after"] = after["final_answer"][:300]
        results.append(res)
        print(f"TRUSTRUN {item_id} unanswerable={res['unanswerable']} refused {res['refused_before']}->{res['refused_after']} "
              f"early={res['early_refusal']} calls {res['calls_before']}->{res['calls_after']} correct {res['correct_before']}->{res['correct_after']} top={res['top_rerank']}")
    summary = summarize(results)
    (EVAL / "results" / "trust_flag_run.json").write_text(json.dumps({"summary": summary, "items": results}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("TRUSTRUN SUMMARY", json.dumps(summary))


if __name__ == "__main__":
    main()
