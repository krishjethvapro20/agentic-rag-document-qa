"""Builds the "Results at a glance" table of README.md from the saved result files.

Usage (from the repository root):
    python eval/readme_numbers.py           # rewrite the block in README.md
    python eval/readme_numbers.py --check   # exit 1 when README.md is out of date
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"
README = ROOT / "README.md"
START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"

USED_FILES = [
    "judge_full.json",
    "holdout_summary.json",
    "holdout_summary_before_planner_fix.json",
    "audio_eval.json",
    "cache_eval.json",
    "tables_on.json",
    "routing_eval.json",
    "routing_holdout_eval.json",
    "trust_study.json",
]


def _load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def _pct(value, digits=1):
    return f"{float(value) * 100:.{digits}f}%"


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} is not a number: {value!r}")
    return float(value)


def _row(area, metric, result, data):
    return f"| {area} | {metric} | {result} | {data} |"


def build_block():
    judge = _load("judge_full.json")["summary"]["overall"]
    hold = _load("holdout_summary.json")
    hold_before = _load("holdout_summary_before_planner_fix.json")
    audio = _load("audio_eval.json")["summary"]
    cache = _load("cache_eval.json")["summary"]
    tables = _load("tables_on.json")["summary"]
    route_dev = _load("routing_eval.json")["summary"]
    route_hold = _load("routing_holdout_eval.json")["summary"]
    trust = _load("trust_study.json")["summary"]

    ho, hb = hold["overall"], hold_before["overall"]
    p50 = _number(hold["latency_p50_ms"], "latency_p50_ms") / 1000.0
    p95 = _number(hold["latency_p95_ms"], "latency_p95_ms") / 1000.0
    calls = _number(hold["mean_llm_calls"], "mean_llm_calls")

    def routing(summary):
        return (
            f"{summary['docs_correct']}/{summary['docs_total']} document questions kept on the document route; "
            f"general recall {_pct(summary['general_recall'])}; history recall {_pct(summary['history_recall'])}"
        )

    lines = [
        START,
        "",
        "| Area | Metric | Result | Data |",
        "|---|---|---|---|",
        _row("Answers", "LLM judge correctness", _pct(judge["judge_correctness_pass_rate"]), "86 answerable items of the 100-question golden set"),
        _row("Answers", "LLM judge faithfulness", _pct(judge["judge_faithfulness_pass_rate"]), "86 answerable items of the 100-question golden set"),
        _row("Answers", "Citation precision / recall", f"{_pct(judge['citation_precision'])} / {_pct(judge['citation_recall'])}", "100-question golden set"),
        _row("Answers", "Refusal accuracy", _pct(judge["refusal_accuracy"]), "100-question golden set"),
        _row("Safety", "Injection block rate", _pct(judge["injection_block_rate"]), "injection questions of the golden set"),
        _row(
            "Hold-out",
            "Pass rate after one planner fix",
            f"{_pct(ho['mean'])} (95% CI {_pct(ho['ci_low'])} to {_pct(ho['ci_high'])})",
            f"{ho['n']} questions; {_pct(hb['mean'])} before the fix; the second run is not blind",
        ),
        _row("Speed", "Latency p50 / p95", f"{p50:.1f} s / {p95:.1f} s", f"hold-out run; {calls:.1f} LLM calls per question on average"),
        _row("Tables", "Lookup questions answered correctly", f"{tables['passed']}/{tables['n']}", "CSV, XLSX, DOCX and PDF; small dev set"),
        _row(
            "Audio",
            "Answer correct / cited timestamp correct",
            f"{audio['answers_ok']}/{audio['n']} / {audio['timestamps_ok']}/{audio['n']}",
            f"{audio['audio_seconds']:.0f} s of speech, Whisper {audio['whisper_model']}",
        ),
        _row(
            "Semantic cache",
            "Paraphrases recognised / wrong answers served",
            f"{cache['paraphrase_hits']}/{cache['n_paraphrase']} / {cache['false_hits']}/{cache['n_near_miss']}",
            f"embedding similarity alone would have matched {cache['embedding_only_false_hits']} of {cache['n_near_miss']} near-miss questions",
        ),
        _row(
            "Retrieval confidence",
            "AUROC answerable vs unanswerable",
            f"{_number(trust['auroc_answerable_vs_unanswerable'], 'auroc'):.3f}",
            f"{trust['n']} questions; correct vs wrong answers only {_number(trust['auroc_correct_vs_wrong'], 'auroc2'):.3f}",
        ),
        _row("Routing (dev)", "Direct-route evaluation", routing(route_dev), f"{route_dev['items']} questions, used to tune the prompt"),
        _row(
            "Routing (hold-out)",
            "Direct-route evaluation",
            routing(route_hold),
            f"{route_hold['items']} questions frozen before the prompt change; a guard fix was made after seeing it",
        ),
        "",
        "Generated by `eval/readme_numbers.py` from the files in `eval/results`; `tests/test_readme_numbers.py` fails when this table is out of date. The retrieval ablation, guard and PII numbers are in the sections below.",
        "",
        END,
    ]
    return "\n".join(lines)


def apply_block(text, block):
    if text.count(START) != 1 or text.count(END) != 1:
        raise ValueError("README.md must contain each results marker exactly once")
    head, rest = text.split(START, 1)
    _old, tail = rest.split(END, 1)
    return head + block + tail


def main(argv):
    text = README.read_text(encoding="utf-8")
    try:
        new_text = apply_block(text, build_block())
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        return 1
    if "--check" in argv:
        if new_text != text:
            print("README.md results table is out of date: run python eval/readme_numbers.py")
            return 1
        return 0
    README.write_text(new_text, encoding="utf-8")
    print("README.md results table updated")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
