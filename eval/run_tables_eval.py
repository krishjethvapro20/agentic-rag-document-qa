"""Table-question eval through the full pipeline (real Groq calls, temp store).

Run: PYTHONPATH=eval:. python eval/run_tables_eval.py --pdf-tables on --out eval/results/tables_on.json
Indexes the main eval corpus (distractors) plus the table corpus, then asks every question.
"""
import argparse
import json
import os
import re
import sys
import tempfile
import uuid
from pathlib import Path

from lenient_recall import recall_lenient

EVAL = Path(__file__).resolve().parent


def _has_value(answer, value):
    pattern = r"(?<![\w.])" + re.escape(str(value)) + r"(?!\w|\.\d)"
    return re.search(pattern, answer, re.IGNORECASE) is not None


def score_item(item, answer, sources_used):
    recall = recall_lenient(item.get("expected_facts") or [], answer or "")
    wrong_hits = [w for w in (item.get("wrong_values") or []) if _has_value(answer or "", w)]
    joined = " ".join(sources_used or [])
    source_ok = all(s["file"] in joined for s in item.get("expected_sources") or [])
    return {"recall": recall, "wrong_hits": wrong_hits, "source_ok": source_ok,
            "passed": bool(recall >= 1.0 and not wrong_hits)}


def summarize(results):
    by_format = {}
    for r in results:
        for s in r["expected_sources"]:
            by_format.setdefault(Path(s["file"]).suffix.lstrip("."), []).append(r["passed"])
    return {
        "n": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "source_ok": sum(1 for r in results if r["source_ok"]),
        "wrong_value_answers": sum(1 for r in results if r["wrong_hits"]),
        "by_format": {k: {"n": len(v), "passed": sum(v)} for k, v in by_format.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-tables", choices=["on", "off"], default="on")
    ap.add_argument("--only-pdf", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="tables_eval_")
    os.environ["VERSIONING_ENABLED"] = "true"
    os.environ["PDF_TABLES_ENABLED"] = "true" if args.pdf_tables == "on" else "false"
    from agentic_rag.config import wait_for_embeddings
    wait_for_embeddings(timeout=300.0)
    from agentic_rag.graph import stream_answer
    from agentic_rag.ingestion import index_document

    main_manifest = json.loads((EVAL / "corpus_manifest.json").read_text(encoding="utf-8"))
    main_manifest.sort(key=lambda e: (e.get("role") != "versioned", e.get("version") or 0))
    for entry in main_manifest:
        index_document(str(EVAL / "corpus" / entry["file"]))
    for entry in json.loads((EVAL / "corpus_tables_manifest.json").read_text(encoding="utf-8")):
        res = index_document(str(EVAL / "corpus_tables" / entry["file"]))
        print("indexed", entry["file"], res.get("status"))

    items = json.loads((EVAL / "golden_tables.json").read_text(encoding="utf-8"))
    if args.only_pdf:
        items = [i for i in items if any(s["file"] == "shipping_rates.pdf" for s in i["expected_sources"])]

    results = []
    for item in items:
        answer, sources, calls = "", [], 0
        for event in stream_answer(item["question"], str(uuid.uuid4())):
            if event.get("type") == "done":
                answer = event.get("final_answer") or ""
                trace = event.get("trace", {})
                sources, calls = trace.get("sources_used", []), trace.get("llm_calls", 0)
        scored = score_item(item, answer, sources)
        results.append({"id": item["id"], "question": item["question"], "answer": answer, "sources_used": sources,
                        "llm_calls": calls, "expected_facts": item["expected_facts"],
                        "expected_sources": item["expected_sources"], **scored})
        print(f"RESULT {item['id']} passed={scored['passed']} wrong={scored['wrong_hits']} sources_ok={scored['source_ok']}")

    out = {"pdf_tables": args.pdf_tables, "summary": summarize(results), "items": results}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("SUMMARY", json.dumps(out["summary"]))


if __name__ == "__main__":
    main()
