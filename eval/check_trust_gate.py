"""Regression gate for retrieval confidence. Reads saved results only (no LLM, no network).

Run: python eval/check_trust_gate.py
"""
import json
import sys
from pathlib import Path

R = Path("eval/results")
FLOORS = {"auroc_min": 0.90, "caught_min": 8, "lost_max": 2}


def evaluate(study, flag_run):
    checks = []

    def add(name, ok, detail):
        checks.append((name, bool(ok), detail))

    s = study["summary"]
    add("answerable vs unanswerable AUROC", (s.get("auroc_answerable_vs_unanswerable") or 0) >= FLOORS["auroc_min"], f"{s.get('auroc_answerable_vs_unanswerable')} (floor {FLOORS['auroc_min']})")
    at5 = next((r for r in s["sweep"] if r["threshold"] == -5.0), None)
    add("threshold -5 catches unanswerable", bool(at5) and at5["all"]["unanswerable_caught"] >= FLOORS["caught_min"], f"{at5['all']['unanswerable_caught'] if at5 else None}/{at5['all']['unanswerable_total'] if at5 else None}")
    add("threshold -5 loses few correct answers", bool(at5) and at5["all"]["correct_lost"] <= FLOORS["lost_max"], f"{at5['all']['correct_lost'] if at5 else None} (max {FLOORS['lost_max']})")
    r = flag_run["summary"]
    add("flag run has no answer errors", r["errors"] == 0, f"{r['errors']}")
    add("early refusal never loses a correct answer", not r["answerable"].get("lost_to_early_refusal", ["missing"]),
        f"lost to early refusal: {r['answerable'].get('lost_to_early_refusal')}; worse for any cause: {r['answerable']['lost']}")
    return checks


def main():
    try:
        study = json.loads((R / "trust_study.json").read_text(encoding="utf-8"))
        flag_run = json.loads((R / "trust_flag_run.json").read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"ERROR reading results: {exc}")
        sys.exit(2)
    checks = evaluate(study, flag_run)
    for name, ok, detail in checks:
        print(("PASS " if ok else "FAIL ") + f"{name}: {detail}")
    passed = sum(1 for _, ok, _ in checks if ok)
    print(f"{passed}/{len(checks)} trust checks passed")
    sys.exit(0 if passed == len(checks) else 1)


if __name__ == "__main__":
    main()
