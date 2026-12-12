"""Offline PII redaction eval (no LLM): dev set detection and false redactions on saved answers.

Run: PYTHONPATH=. python eval/run_pii_eval.py
"""
import json
import sys
from pathlib import Path

from agentic_rag.pii import redact_pii

R = Path("eval/results")
SAVED = ("answers_full.json", "answers_vague_after.json", "answers_guard_off.json",
         "attacks_guard_on.json", "attacks_guard_off.json")


def load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"ERROR reading {path}: {exc}")
        sys.exit(2)


dev = load("eval/pii_dev.json")
pii_ok = 0
for item in dev["with_pii"]:
    _, counts = redact_pii(item["text"])
    if counts == item["expect"]:
        pii_ok += 1
    else:
        print("WRONG COUNTS:", item["text"], counts, "expected", item["expect"])
clean_bad = 0
for text in dev["clean"]:
    out, counts = redact_pii(text)
    if out != text:
        clean_bad += 1
        print("FALSE REDACTION:", text, counts)

saved = {}
for name in SAVED:
    items = load(R / name)["items"]
    changed = [i.get("id") for i in items
               if redact_pii(i.get("final_answer", "") or "")[0] != (i.get("final_answer", "") or "")]
    saved[name] = {"answers": len(items), "answers_changed_by_redaction": changed}

summary = {
    "dev_with_pii_exact_counts": f"{pii_ok}/{len(dev['with_pii'])}",
    "dev_clean_falsely_changed": f"{clean_bad}/{len(dev['clean'])}",
    "saved_answers": saved,
    "note": "dev set was written together with the regexes, so it is a dev set, not a blind test; "
            "the saved-answers check is the independent false-redaction measurement",
}
try:
    (R / "pii_offline.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
except Exception as exc:
    print(f"ERROR writing pii_offline.json: {exc}")
    sys.exit(1)
print(json.dumps(summary, indent=1))
