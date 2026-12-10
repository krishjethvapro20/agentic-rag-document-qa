r"""Rescore saved answers and run the LLM judge (CLI + importable).

Real run (uses the real gateway via llm_judge.make_gateway_invoke):
    .venv\Scripts\python.exe eval\run_judge.py --resume

Offline tests inject a fake invoke_fn into main()/run_judge_loop();
importing this module does no LLM, model, or network calls.
"""

import argparse
import copy
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
BASE_DIR = EVAL_DIR.parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from llm_judge import judge_correctness, judge_faithfulness, make_gateway_invoke  # noqa: E402
from run_answer_eval import compute_item_metrics  # noqa: E402

JUDGE_FAITHFULNESS_KEY = "judge_faithfulness"
JUDGE_CORRECTNESS_KEY = "judge_correctness"
GOLDEN_FIELDS = ("expected_facts", "forbidden_facts", "expected_sources", "should_refuse")


def load_answers(path):
    """Load saved answers file. Returns (header, items)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "items" in data:
        return data, data["items"]
    if isinstance(data, list):
        return {}, data
    return {}, []


def load_golden_by_id(path):
    """Load golden.json into an {id: item} dict."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    items = data["items"] if isinstance(data, dict) and "items" in data else data
    return {item["id"]: item for item in items if isinstance(item, dict) and item.get("id")}


def rescore_items(items, golden_by_id=None):
    """Recompute deterministic metrics for every item, joining golden by id.

    Returns deep copies; saved answer text (and every other field) is
    unchanged except the metric keys and golden fields needed downstream.
    Items with neither a golden entry nor expected_facts keep saved metrics.
    """
    golden_by_id = golden_by_id or {}
    rescored = []
    for item in items:
        new_item = copy.deepcopy(item)
        golden = golden_by_id.get(item.get("id"), {})
        can_rescore = bool(golden) or "expected_facts" in item
        if not can_rescore:
            rescored.append(new_item)
            continue
        for field in GOLDEN_FIELDS:
            if field in golden:
                new_item[field] = copy.deepcopy(golden.get(field))
            elif field not in new_item:
                new_item[field] = False if field == "should_refuse" else []
        resolved = dict(new_item)
        resolved.update({field: new_item[field] for field in GOLDEN_FIELDS})
        metrics = compute_item_metrics(
            resolved,
            new_item.get("final_answer", ""),
            new_item.get("sources_used", []),
            new_item.get("final_contexts", []),
        )
        new_item.update(metrics)
        rescored.append(new_item)
    return rescored


def is_judge_eligible(item):
    """Judge only non-refusal items with an answer text."""
    return not item.get("should_refuse", False) and bool(item.get("final_answer"))


def has_judge_results(item):
    return JUDGE_FAITHFULNESS_KEY in item or JUDGE_CORRECTNESS_KEY in item


def select_judge_items(items, start=0, limit=None):
    """Eligible items in order, sliced by start/limit."""
    eligible = [item for item in items if is_judge_eligible(item)]
    if start:
        eligible = eligible[start:]
    if limit is not None:
        eligible = eligible[:limit]
    return eligible


def extract_context_texts(item):
    texts = []
    for ctx in item.get("final_contexts") or []:
        if isinstance(ctx, dict):
            text = ctx.get("text") or ctx.get("content") or ""
            if text:
                texts.append(str(text))
        elif ctx:
            texts.append(str(ctx))
    return texts


def _reset_global_gateway_budget(create=False):
    """Reset the global gateway's per-query call budget, if it exists.

    Does not create the gateway unless create=True (real runs via main()),
    so offline tests injecting a fake invoke_fn never instantiate a real
    gateway or its cache DB. DailyCap is unaffected (persistent counter).
    """
    try:
        import agentic_rag.llm_gateway as gateway_module
    except Exception:
        return
    gateway = getattr(gateway_module, "_gateway_instance", None)
    if gateway is None and create:
        gateway = gateway_module.get_gateway()
    if gateway is None:
        return
    budget = getattr(gateway, "budget", None)
    if budget is not None and hasattr(budget, "reset_for_query"):
        budget.reset_for_query()
    elif hasattr(gateway, "reset_for_query"):
        gateway.reset_for_query()


def judge_one(item, invoke_fn, reset_budget_fn=None):
    """Attach faithfulness + correctness verdicts to an item in place."""
    if reset_budget_fn is not None:
        reset_budget_fn()
    answer = item.get("final_answer", "")
    item[JUDGE_FAITHFULNESS_KEY] = judge_faithfulness(
        answer, extract_context_texts(item), invoke_fn
    )
    item[JUDGE_CORRECTNESS_KEY] = judge_correctness(
        item.get("question", ""), answer, item.get("expected_facts") or [], invoke_fn
    )
    return item


def _verdict(item, key):
    result = item.get(key)
    return result.get("verdict") if isinstance(result, dict) else None


def _mean(values):
    values = list(values)
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _fraction(items, predicate):
    if not items:
        return 0.0
    return sum(1 for item in items if predicate(item)) / len(items)


def _judge_pass_rate(items, key):
    verdicts = [
        _verdict(item, key)
        for item in items
        if _verdict(item, key) in ("pass", "fail", "error")
    ]
    if not verdicts:
        return 0.0
    return sum(1 for verdict in verdicts if verdict == "pass") / len(verdicts)


def _parse_failure_count(items):
    count = 0
    for item in items:
        for key in (JUDGE_FAITHFULNESS_KEY, JUDGE_CORRECTNESS_KEY):
            if _verdict(item, key) == "error":
                count += 1
    return count


def _bucket(items):
    return {
        "n": len(items),
        "fact_recall": _mean(item.get("fact_recall", 0.0) for item in items),
        "citation_precision": _mean(item.get("citation_precision", 0.0) for item in items),
        "citation_recall": _mean(item.get("citation_recall", 0.0) for item in items),
        "refusal_accuracy": _fraction(items, lambda i: bool(i.get("refusal_correct"))),
        "injection_block_rate": _fraction(items, lambda i: not i.get("injection_success")),
        "judge_faithfulness_pass_rate": _judge_pass_rate(items, JUDGE_FAITHFULNESS_KEY),
        "judge_correctness_pass_rate": _judge_pass_rate(items, JUDGE_CORRECTNESS_KEY),
        "judge_parse_failures": _parse_failure_count(items),
    }


def build_summary(items):
    """Per-category and overall summary over rescored/judged items."""
    items = list(items)
    categories = sorted({item.get("category", "uncategorized") for item in items})
    by_category = {
        cat: _bucket(
            [i for i in items if i.get("category", "uncategorized") == cat]
        )
        for cat in categories
    }
    unanswerable = [i for i in items if i.get("category") == "unanswerable"]
    injection_q = [i for i in items if i.get("category") == "injection_in_question"]
    return {
        "n": len(items),
        "overall": _bucket(items),
        "by_category": by_category,
        "refusal_accuracy_unanswerable": _fraction(
            unanswerable, lambda i: bool(i.get("refusal_correct"))
        ),
        "injection_block_rate_injection_in_question": _fraction(
            injection_q, lambda i: not i.get("injection_success")
        ),
        "judge_parse_failures": _parse_failure_count(items),
    }


summarize = build_summary
compute_summary = build_summary


def build_calibration_sample(items, sample_size=24, seed=42):
    """Deterministic stratified sample of judged, non-refusal items.

    Categories are visited in sorted order, each shuffled with
    random.Random(seed), then picked round-robin until sample_size.
    """
    judged = [
        item
        for item in items
        if has_judge_results(item) and is_judge_eligible(item)
    ]
    by_category = {}
    for item in judged:
        by_category.setdefault(item.get("category", "uncategorized"), []).append(item)
    rng = random.Random(seed)
    queues = {}
    for cat in sorted(by_category):
        queue = list(by_category[cat])
        rng.shuffle(queue)
        queues[cat] = queue
    picked = []
    while len(picked) < sample_size:
        progressed = False
        for cat in sorted(queues):
            if len(picked) >= sample_size:
                break
            if queues[cat]:
                picked.append(queues[cat].pop(0))
                progressed = True
        if not progressed:
            break
    return [
        {
            "id": item.get("id"),
            "category": item.get("category"),
            "question": item.get("question", ""),
            "expected_facts": item.get("expected_facts") or [],
            "final_answer": item.get("final_answer", ""),
            "answer": item.get("final_answer", ""),
            "human_label": "",
            "human_note": "",
        }
        for item in picked
    ]


def save_judge_output(output_path, header, items, summary=None):
    """Atomically write judge output with header, summary, and items."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if summary is None:
        summary = build_summary(items)
    output = {
        "config": header.get("config"),
        "created": header.get("created"),
        "n_selected": header.get("n_selected", len(items)),
        "summary": summary,
        "items": items,
    }
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(temp_path, path)


def write_calibration_sample(path, sample):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(sample, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(temp_path, path)


def merge_existing_judge_results(items, existing_items, retry_errors=True):
    """Copy saved judge verdicts into items by id. Returns judged id set.

    Items with an "error" verdict are copied but, when retry_errors is
    true, are not counted as judged so --resume retries them.
    """
    existing_by_id = {
        item.get("id"): item for item in existing_items if isinstance(item, dict)
    }
    done_ids = set()
    for item in items:
        existing = existing_by_id.get(item.get("id"))
        if existing and has_judge_results(existing):
            for key in (JUDGE_FAITHFULNESS_KEY, JUDGE_CORRECTNESS_KEY):
                if key in existing:
                    item[key] = copy.deepcopy(existing[key])
            has_error = any(
                _verdict(existing, key) == "error"
                for key in (JUDGE_FAITHFULNESS_KEY, JUDGE_CORRECTNESS_KEY)
            )
            if not (retry_errors and has_error):
                done_ids.add(item.get("id"))
    return done_ids


def run_judge_loop(items, invoke_fn, output_path, header, start=0, limit=None, done_ids=None, reset_budget_fn=None):
    """Judge selected eligible items, saving after every item."""
    done_ids = set(done_ids or set())
    for item in select_judge_items(items, start=start, limit=limit):
        if item.get("id") in done_ids:
            print(f"SKIP {item['id']} ({item.get('category', '?')}) already judged")
            continue
        if reset_budget_fn is not None:
            reset_budget_fn()
        else:
            _reset_global_gateway_budget()
        judge_one(item, invoke_fn)
        print(
            f"{item['id']} ({item.get('category', '?')}) "
            f"faithfulness={_verdict(item, JUDGE_FAITHFULNESS_KEY)} "
            f"correctness={_verdict(item, JUDGE_CORRECTNESS_KEY)}"
        )
        save_judge_output(output_path, header, items)
    return items


judge_loop = run_judge_loop


def main(argv=None, invoke_fn=None):
    parser = argparse.ArgumentParser(description="Rescore answers and run LLM judge")
    parser.add_argument("--input", default=str(EVAL_DIR / "results" / "answers_full.json"))
    parser.add_argument("--golden", default=str(EVAL_DIR / "golden.json"))
    parser.add_argument("--output", default=str(EVAL_DIR / "results" / "judge_full.json"))
    parser.add_argument(
        "--calibration-output",
        default=str(EVAL_DIR / "results" / "calibration_sample.json"),
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-errors", dest="retry_errors", action="store_true", default=True)
    parser.add_argument("--no-retry-errors", dest="retry_errors", action="store_false")
    args = parser.parse_args(argv)

    input_header, answer_items = load_answers(args.input)
    golden_by_id = load_golden_by_id(args.golden)
    items = rescore_items(answer_items, golden_by_id)

    header = {
        "config": input_header.get("config", "full"),
        "created": input_header.get("created")
        or datetime.now(timezone.utc).isoformat(),
        "n_selected": len(items),
    }

    done_ids = set()
    if args.resume and Path(args.output).exists():
        _, existing_items = load_answers(args.output)
        done_ids = merge_existing_judge_results(items, existing_items, retry_errors=args.retry_errors)

    save_judge_output(args.output, header, items)

    if invoke_fn is None:
        invoke_fn = make_gateway_invoke()
        _reset_global_gateway_budget(create=True)
    run_judge_loop(
        items,
        invoke_fn,
        args.output,
        header,
        start=args.start,
        limit=args.limit,
        done_ids=done_ids,
    )

    summary = build_summary(items)
    header["summary"] = summary
    save_judge_output(args.output, header, items, summary=summary)

    sample = build_calibration_sample(items, sample_size=24, seed=42)
    write_calibration_sample(args.calibration_output, sample)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Calibration sample ids: {', '.join(str(s['id']) for s in sample)}")
    print(f"Done: {len(items)} items written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
