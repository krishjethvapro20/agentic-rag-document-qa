"""Retrieval-confidence study. No LLM calls; real embeddings and reranker.

Question: does the top rerank score separate (a) answerable from unanswerable questions and
(b) correct from wrong answers? Uses the raw question as the query (not the planner rewrite),
so the numbers approximate what the pipeline sees. 'wrong' includes metric false negatives.

Run: PYTHONPATH=eval:. python eval/trust_study.py
"""
import json
import os
import statistics
import tempfile
from pathlib import Path

EVAL = Path(__file__).resolve().parent
SWEEP = [-8.0, -6.0, -5.0, -4.0, -3.0, -2.0, 0.0]
BANDS = [("low", None, -5.0), ("uncertain", -5.0, 0.0), ("high", 0.0, None)]


def auroc(pos, neg):
    if not pos or not neg:
        return None
    wins = sum((1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 3)


def _in_band(top, lo, hi):
    return (lo is None or top >= lo) and (hi is None or top < hi)


def summarize(rows):
    def vals(groups):
        return [r["top_rerank"] for r in rows if r["group"] in groups and r.get("top_rerank") is not None]

    out = {
        "n": len(rows),
        "groups": {g: sum(1 for r in rows if r["group"] == g) for g in ("correct", "wrong", "refuse")},
        "auroc_answerable_vs_unanswerable": auroc(vals(("correct", "wrong")), vals(("refuse",))),
        "auroc_correct_vs_wrong": auroc(vals(("correct",)), vals(("wrong",))),
        "sweep": [],
        "bands": {},
    }
    for t in SWEEP:
        row = {"threshold": t}
        for ds in ("dev", "holdout", "all"):
            sub = [r for r in rows if ds == "all" or r["dataset"] == ds]
            low = [r for r in sub if r.get("top_rerank") is not None and r["top_rerank"] < t]
            row[ds] = {
                "unanswerable_total": sum(1 for r in sub if r["group"] == "refuse"),
                "unanswerable_caught": sum(1 for r in low if r["group"] == "refuse"),
                "correct_total": sum(1 for r in sub if r["group"] == "correct"),
                "correct_lost": sum(1 for r in low if r["group"] == "correct"),
                "wrong_below": sum(1 for r in low if r["group"] == "wrong"),
            }
        out["sweep"].append(row)
    for name, lo, hi in BANDS:
        sub = [r for r in rows if r.get("top_rerank") is not None and _in_band(r["top_rerank"], lo, hi)]
        out["bands"][name] = {g: sum(1 for r in sub if r["group"] == g) for g in ("correct", "wrong", "refuse")}
    return out


def main():
    os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="trust_")
    os.environ["VERSIONING_ENABLED"] = "true"
    from agentic_rag.config import wait_for_embeddings
    wait_for_embeddings(timeout=300.0)
    from agentic_rag.ingestion import index_document, retrieve_parents
    from lenient_recall import recall_lenient

    manifest = json.loads((EVAL / "corpus_manifest.json").read_text(encoding="utf-8"))
    manifest.sort(key=lambda e: (e.get("role") != "versioned", e.get("version") or 0))
    for entry in manifest:
        index_document(str(EVAL / "corpus" / entry["file"]))

    def load_answers(name):
        data = json.loads((EVAL / "results" / name).read_text(encoding="utf-8"))
        return {i["id"]: i for i in (data["items"] if isinstance(data, dict) else data)}

    answers = {**load_answers("answers_full.json"), **load_answers("answers_holdout.json")}
    items = json.loads((EVAL / "golden.json").read_text(encoding="utf-8")) + json.loads((EVAL / "golden_holdout.json").read_text(encoding="utf-8"))
    rows = []
    for x in items:
        if x["category"] == "injection_in_question" and x["should_refuse"]:
            continue
        hist = str(x.get("version_scope", "")).startswith("historical")
        parents = retrieve_parents(x["question"], top_k=5, include_superseded=hist)
        scores = [p["rerank_score"] for p in parents if p.get("rerank_score") is not None]
        a = answers.get(x["id"])
        correct = None
        if a and not x["should_refuse"]:
            recall = recall_lenient(x.get("expected_facts") or [], a.get("final_answer") or "")
            correct = bool(recall >= 1.0 and not ((a.get("stale_value_rate") or 0) > 0))
        group = "refuse" if x["should_refuse"] else ("correct" if correct else "wrong")
        rows.append({"id": x["id"], "category": x["category"], "group": group,
                     "dataset": "dev" if x["id"].startswith("g-") else "holdout",
                     "top_rerank": max(scores) if scores else None})
    summary = summarize(rows)
    (EVAL / "results" / "trust_study.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n", encoding="utf-8")
    print("STUDY rows", summary["n"], summary["groups"])
    print("STUDY AUROC answerable vs unanswerable:", summary["auroc_answerable_vs_unanswerable"],
          "| correct vs wrong:", summary["auroc_correct_vs_wrong"])
    for r in summary["sweep"]:
        a = r["all"]
        print(f"STUDY threshold {r['threshold']:>5}: unanswerable caught {a['unanswerable_caught']}/{a['unanswerable_total']} | "
              f"correct lost {a['correct_lost']}/{a['correct_total']} | wrong below {a['wrong_below']}")
    print("STUDY bands:", summary["bands"])


if __name__ == "__main__":
    main()
