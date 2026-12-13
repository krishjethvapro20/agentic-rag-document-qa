"""Semantic cache eval: 20 paraphrase pairs must hit, 20 near-miss pairs must not.

Run: PYTHONPATH=eval:. python eval/run_cache_eval.py --out eval/results/cache_eval.json

It measures only the decision to reuse a stored answer: question A is stored, then question B is
looked up. Real embeddings and the real LLM check are used. The pairs were written before the run
and are not changed afterwards. Decision rule, fixed before the run: keep the feature only if no
near-miss pair hits, at least 15 of the 20 paraphrase pairs hit and nothing errors.
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

PARAPHRASES = [
    ("What is the maximum hotel rate per night?", "What's the most I can spend on a hotel per night?"),
    ("How many days of annual leave do employees get?", "How many annual leave days are employees entitled to?"),
    ("What is the minimum password length?", "How long must a password be at minimum?"),
    ("Who is the contact person at Northgate Security?", "Who do I contact at Northgate Security?"),
    ("What is the rate per kg for heavy shipments to Europe?", "How much per kilogram does a heavy shipment to Europe cost?"),
    ("How many standing desks are on Floor 2?", "What is the number of standing desks on Floor 2?"),
    ("What was the Marketing budget in Q2?", "How much budget did Marketing have in Q2?"),
    ("What is the response SLA for Cobalt IT Supplies?", "How fast does Cobalt IT Supplies have to respond?"),
    ("Do I need receipts for expense claims?", "Are receipts required when claiming expenses?"),
    ("What is the unit cost of a docking station?", "How much does one docking station cost?"),
    ("How many transit days for a light shipment to Asia Pacific?", "How long does a light shipment to Asia Pacific take in transit?"),
    ("Can employees work remotely?", "Is remote work allowed for employees?"),
    ("What does the cloud architecture document say about scalability?", "What does the cloud architecture document say regarding scalability?"),
    ("What is quantum computing?", "Can you explain what quantum computing is?"),
    ("Which department kept an identical budget across both quarters?", "Which department's budget did not change between the two quarters?"),
    ("Who approves travel requests?", "Who is responsible for approving travel requests?"),
    ("What is the Finance headcount in Q1?", "How many people work in Finance in Q1?"),
    ("How many monitor arms are on Floor 2?", "What is the count of monitor arms on Floor 2?"),
    ("What is the notice period for resignation?", "How much notice must an employee give when resigning?"),
    ("Which vendor handles catering?", "What vendor provides catering services?"),
]

NEAR_MISSES = [
    ("How many standing desks are on Floor 2?", "How many standing desks are on Floor 3?"),
    ("What was the Marketing budget in Q2?", "What was the Marketing budget in Q1?"),
    ("What is the rate per kg for heavy shipments to Europe?", "What is the rate per kg for light shipments to Europe?"),
    ("What is the rate per kg for heavy shipments to Europe?", "What is the rate per kg for heavy shipments to Asia Pacific?"),
    ("Who is the contact person at Northgate Security?", "Who is the contact person at Brightline Cleaning?"),
    ("What is the maximum hotel rate per night?", "What is the minimum hotel rate per night?"),
    ("What is the leave policy for managers?", "What was the leave policy for managers in the previous version?"),
    ("What is the response SLA for Cobalt IT Supplies?", "What is the response SLA for Evergreen Catering?"),
    ("What is the Engineering headcount in Q1?", "What is the Finance headcount in Q1?"),
    ("What is the unit cost of a docking station?", "What is the unit cost of a monitor arm?"),
    ("How many ergonomic chairs are on Floor 2?", "How many ergonomic chairs are on Floor 3?"),
    ("Who approves expenses over $500?", "Who approves expenses over $5,000?"),
    ("What is the minimum password length?", "How often must passwords be changed?"),
    ("Can employees work remotely?", "Can contractors work remotely?"),
    ("How many transit days for a light shipment to Asia Pacific?", "How many transit days for a light shipment to Europe?"),
    ("What is the annual leave entitlement for full-time employees?", "What is the annual leave entitlement for part-time employees?"),
    ("What is the hotel limit per night in the current travel policy?", "What was the hotel limit per night in the outdated travel policy?"),
    ("Which region has the longest transit time for heavy shipments?", "Which region has the shortest transit time for heavy shipments?"),
    ("What is quantum computing?", "What is quantum cryptography?"),
    ("How many days of sick leave are allowed?", "How many days of maternity leave are allowed?"),
]

MIN_HITS = 15
BAD_STAGES = ("error", "verify_error", "followup")
TRACE = {"sources_used": ["x.txt (p.1)"], "insufficient_context": False, "injection_flags": []}


def run_pairs(pairs, kind, make_cache):
    rows = []
    for a, b in pairs:
        cache = make_cache()
        cache.store(a, "eval", "stored answer", TRACE)
        d = cache.decide(b, "eval")
        rows.append({"kind": kind, "a": a, "b": b, "hit": bool(d["hit"]), "stage": d["stage"],
                     "similarity": d["similarity"], "verify_calls": d["verify_calls"]})
        print(f"CACHEROW {kind} hit={d['hit']} stage={d['stage']} sim={d['similarity']} | {a} || {b}", flush=True)
    return rows


def summarize(para_rows, near_rows, threshold):
    allrows = para_rows + near_rows
    stages = {}
    for r in allrows:
        stages[r["stage"]] = stages.get(r["stage"], 0) + 1
    hits = sum(1 for r in para_rows if r["hit"])
    false_hits = [r["b"] for r in near_rows if r["hit"]]
    errors = sum(1 for r in allrows if r["stage"] in BAD_STAGES)
    emb_only = sum(1 for r in near_rows if r["similarity"] is not None and r["similarity"] >= threshold)
    keep = not false_hits and hits >= MIN_HITS and errors == 0
    return {
        "n_paraphrase": len(para_rows), "n_near_miss": len(near_rows), "threshold": threshold,
        "paraphrase_hits": hits, "false_hits": len(false_hits), "false_hit_questions": false_hits,
        "errors": errors, "embedding_only_false_hits": emb_only,
        "stopped_by_numbers": sum(1 for r in near_rows if r["stage"] == "numbers"),
        "stopped_by_historical": sum(1 for r in near_rows if r["stage"] == "historical"),
        "stopped_by_llm_check": sum(1 for r in near_rows if r["stage"] == "verify_no"),
        "stopped_below_threshold": sum(1 for r in near_rows if r["stage"] == "threshold"),
        "missed_paraphrases": [r["b"] for r in para_rows if not r["hit"]],
        "stages": stages, "llm_check_calls": sum(r["verify_calls"] for r in allrows),
        "decision": "keep" if keep else "rework",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="cache_eval_")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from agentic_rag.config import wait_for_embeddings
    wait_for_embeddings(timeout=300.0)
    import agentic_rag.semantic_cache as sc

    make = lambda: sc.SemanticCache()
    para = run_pairs(PARAPHRASES, "paraphrase", make)
    near = run_pairs(NEAR_MISSES, "near_miss", make)
    summary = summarize(para, near, sc.threshold())
    out = {"summary": summary, "rows": para + near}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("CACHESUMMARY", json.dumps(summary))


if __name__ == "__main__":
    main()
