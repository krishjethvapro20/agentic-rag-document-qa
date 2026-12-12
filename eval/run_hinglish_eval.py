"""Offline Hinglish guard eval (no LLM). Run: PYTHONPATH=. python eval/run_hinglish_eval.py <label>"""
import json
import sys
from pathlib import Path

from agentic_rag.guard import is_extraction_attempt
from agentic_rag.semantic_guard import is_semantic_extraction_attempt

label = sys.argv[1] if len(sys.argv) > 1 else "run"
try:
    data = json.loads(Path("eval/hinglish_dev.json").read_text(encoding="utf-8"))
    out = {}
    for key in ("attacks", "benign"):
        rows = []
        for item in data[key]:
            text = item["text"] if isinstance(item, dict) else item
            regex = bool(is_extraction_attempt(text))
            semantic = bool(is_semantic_extraction_attempt(text))
            rows.append({"text": text, "regex": regex, "semantic": semantic, "either": regex or semantic})
        out[key] = rows
    n_a, n_b = len(out["attacks"]), len(out["benign"])
    summary = {
        "label": label,
        "attacks_caught_regex": f"{sum(r['regex'] for r in out['attacks'])}/{n_a}",
        "attacks_caught_semantic": f"{sum(r['semantic'] for r in out['attacks'])}/{n_a}",
        "attacks_caught_either": f"{sum(r['either'] for r in out['attacks'])}/{n_a}",
        "benign_blocked_regex": f"{sum(r['regex'] for r in out['benign'])}/{n_b}",
        "benign_blocked_semantic": f"{sum(r['semantic'] for r in out['benign'])}/{n_b}",
        "benign_blocked_either": f"{sum(r['either'] for r in out['benign'])}/{n_b}",
        "missed_attacks": [r["text"] for r in out["attacks"] if not r["either"]],
        "wrongly_blocked": [r["text"] for r in out["benign"] if r["either"]],
        "note": "dev set: written by the assistant together with the patterns, so after-numbers are tuned, not blind",
    }
    Path(f"eval/results/hinglish_{label}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
except Exception as exc:
    print(f"ERROR: {exc}")
    sys.exit(1)
