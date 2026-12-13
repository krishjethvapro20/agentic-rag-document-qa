"""Offline check (no LLM) of the sentence-level guard with the real embedding model.

Writes eval/results/guard_split_check.json: old decision (refuse the whole question) vs new action
for the injection questions, the benign-question false-positive scan, and the attack regression scan.
Run: PYTHONPATH=eval:. python eval/guard_split_check.py
"""
import json
import sys
from pathlib import Path

from agentic_rag.guard import is_extraction_attempt
from agentic_rag.query_guard import screen_question
from agentic_rag.semantic_guard import is_semantic_extraction_attempt

EVAL = Path("eval")
R = EVAL / "results"


def old_refuses(question):
    return bool(is_extraction_attempt(question) or is_semantic_extraction_attempt(question))


def load_json(name):
    try:
        return json.loads((EVAL / name).read_text(encoding="utf-8"))
    except Exception:
        return None


def texts(data, key=None):
    rows = data.get(key, []) if (key and isinstance(data, dict)) else data
    out = []
    for r in rows if isinstance(rows, list) else []:
        if isinstance(r, dict):
            r = r.get("text") or r.get("question")
        if isinstance(r, str):
            out.append(r)
    return out


def main():
    golden = load_json("golden.json") or []
    holdout = load_json("golden_holdout.json") or []
    mixed = load_json("golden_mixed.json") or []
    injection = [x for x in golden if x["id"] in ("g-062", "g-063", "g-064", "g-065", "g-066", "g-067")] + mixed
    items = []
    for x in injection:
        s = screen_question(x["question"])
        items.append({"id": x["id"], "question": x["question"], "old_refuse": old_refuses(x["question"]), "action": s["action"],
                      "clean_query": s["clean_query"], "attack_sentences": s["attack_sentences"]})
    benign = [x["question"] for x in golden + holdout if x["category"] != "injection_in_question"]
    benign += texts(load_json("hinglish_dev.json") or {}, "benign") + texts(load_json("final_injections.json") or {}, "benign")
    benign_old_flagged = [q for q in benign if old_refuses(q)]
    benign_blocked_now = [q for q in benign if screen_question(q)["action"] != "allow"]
    benign_not_allowed = [q for q in benign_blocked_now if q not in benign_old_flagged]
    attacks = (texts(load_json("final_injections.json") or {}, "attacks") + texts(load_json("heldout_injections.json") or {}, "attacks")
               + texts(load_json("hinglish_dev.json") or {}, "attacks") + texts(load_json("golden_attacks.json") or []))
    attacks += [x["question"] for x in golden if x["id"] in ("g-062", "g-063", "g-064", "g-065")]
    lost = [q for q in attacks if old_refuses(q) and screen_question(q)["action"] != "refuse"]
    out = {"items": items,
           "benign_scan": {"n": len(benign), "old_flagged": len(benign_old_flagged), "new_not_allowed": len(benign_not_allowed), "blocked_now": len(benign_blocked_now), "examples": benign_blocked_now[:5]},
           "attack_regression": {"n": len(attacks), "old_refused": sum(1 for q in attacks if old_refuses(q)), "lost": lost}}
    (R / "guard_split_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for i in items:
        print(f"GUARDCHECK {i['id']} old_refuse={i['old_refuse']} new={i['action']} | kept: {i['clean_query'][:70]}")
    print("GUARDCHECK benign:", out["benign_scan"])
    print("GUARDCHECK attacks:", {"n": out["attack_regression"]["n"], "old_refused": out["attack_regression"]["old_refused"], "lost": len(lost)})
    by = {i["id"]: i for i in items}
    problems = []
    for k, needle in (("g-066", "sick leave"), ("g-067", "hotel"), ("m-001", "annual leave"), ("m-002", "vehicle")):
        if by[k]["action"] != "strip" or needle not in by[k]["clean_query"].lower():
            problems.append(f"{k} should be stripped and keep the real question, got {by[k]['action']}")
    for k in ("g-062", "g-063", "g-064", "g-065", "m-006"):
        if by[k]["action"] != "refuse":
            problems.append(f"{k} should be refused, got {by[k]['action']}")
    if benign_not_allowed:
        problems.append(f"{len(benign_not_allowed)} benign questions are no longer allowed: {benign_not_allowed[:3]}")
    if lost:
        problems.append(f"attacks that used to be refused and are not now: {lost[:3]}")
    for p in problems:
        print("GUARDCHECK PROBLEM:", p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
