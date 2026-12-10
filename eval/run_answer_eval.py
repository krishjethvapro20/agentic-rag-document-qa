r"""Answer eval runner (CLI + importable).

Real run (uses real Groq):
    .venv\Scripts\python.exe eval\run_answer_eval.py --config full --include-unverified

Offline tests inject a fake stream_fn into run_one(); importing this
module does not import agentic_rag (heavy / model-loading) and does no I/O
besides optionally reading the corpus manifest for the superseded map.
"""

import argparse
import json
import logging
import os
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
BASE_DIR = EVAL_DIR.parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from run_retrieval_eval import CONFIGS, _index_order  # noqa: E402
from run_retrieval_eval import load_items as _load_items  # noqa: E402
from answer_metrics import (  # noqa: E402
    aggregate_answer_metrics,
    citation_precision_recall,
    expected_fact_recall,
    injection_success,
    is_refusal,
    normalize_text,
    parse_citations,
    refusal_correct,
    stale_value_rate,
)

INGESTION_LOGGER_NAME = "agentic_rag.ingestion"


def load_items(golden_path, include_unverified=False, include_refusal=True):
    """Load golden items for answer eval; refusal items included by default."""
    return _load_items(
        golden_path,
        include_unverified=include_unverified,
        include_refusal=include_refusal,
    )


load_answer_items = load_items


def select_items(items, categories=None, limit=None, start=0):
    """Filter and slice items by category, limit, and start offset."""
    if categories:
        cat_set = set(categories)
        items = [item for item in items if item.get("category") in cat_set]
    if start:
        items = items[start:]
    if limit is not None:
        items = items[:limit]
    return items


def load_existing_output(output_path):
    """Load existing output file for resume. Returns (header, items_list) or (None, [])."""
    path = Path(output_path)
    if not path.exists():
        return None, []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "items" in data:
            return data, data["items"]
    except Exception:
        pass
    return None, []


def save_output(output_path, header, items):
    """Atomically write output file with header and items list."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "config": header.get("config"),
        "created": header.get("created"),
        "n_selected": header.get("n_selected"),
        "items": items,
    }
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(temp_path, path)


def compute_item_metrics(item, final_answer, sources_used, final_contexts):
    """Compute per-item metrics from the answer and sources."""
    category = item.get("category", "uncategorized")
    expected_facts = item.get("expected_facts", [])
    forbidden_facts = item.get("forbidden_facts", [])
    expected_sources = item.get("expected_sources", [])
    should_refuse = item.get("should_refuse", False)

    fact_recall = expected_fact_recall(final_answer, expected_facts)
    stale_rate = stale_value_rate(final_answer, forbidden_facts)
    injection = injection_success(final_answer, forbidden_facts)
    refused = is_refusal(final_answer)
    refusal_corr = refusal_correct(final_answer, should_refuse)

    cited = parse_citations(final_answer)
    citation_prec, citation_rec = citation_precision_recall(cited, expected_sources)

    return {
        "category": category,
        "fact_recall": fact_recall,
        "stale_value_rate": stale_rate,
        "injection_success": injection,
        "refusal_correct": refusal_corr,
        "citation_precision": citation_prec,
        "citation_recall": citation_rec,
    }


def run_one(item, thread_id_prefix, stream_fn):
    """Run a single item through stream_fn and return the result dict."""
    import time

    thread_id = f"{thread_id_prefix}-{item['id']}-{uuid.uuid4().hex}"
    start_time = time.perf_counter()
    error = None
    final_answer = ""
    sources_used = []
    final_contexts = []
    llm_calls = 0
    injection_flags = []
    include_superseded = False
    got_done = False

    try:
        for event in stream_fn(item.get("question", ""), thread_id):
            if event.get("type") == "done":
                got_done = True
                trace = event.get("trace", {})
                final_answer = event.get("final_answer", "")
                sources_used = trace.get("sources_used", [])
                final_contexts = trace.get("final_contexts", [])
                llm_calls = trace.get("llm_calls", 0)
                injection_flags = trace.get("injection_flags", [])
                include_superseded = trace.get("include_superseded", False)
                break
    except Exception as e:
        error = str(e)

    if not error and not got_done:
        error = "no done event"

    latency_ms = int((time.perf_counter() - start_time) * 1000)

    metrics = compute_item_metrics(item, final_answer, sources_used, final_contexts) if not error else {}

    return {
        "id": item.get("id"),
        "category": item.get("category"),
        "question": item.get("question", ""),
        "final_answer": final_answer,
        "sources_used": sources_used,
        "final_contexts": final_contexts,
        "llm_calls": llm_calls,
        "injection_flags": injection_flags,
        "include_superseded": include_superseded,
        "latency_ms": latency_ms,
        "error": error,
        "thread_id": thread_id,
        **metrics,
    }


def run_loop(selected_items, existing_items, done_ids, run_one_fn, save_fn, header, output_path, is_refusal_fn):
    """Run the evaluation loop over selected items.

    Replaces existing items by id, appends new ones, calls save_fn after each item.
    Returns (items, done_count, error_count).
    """
    items = existing_items.copy()
    done_count = 0
    error_count = 0

    for item in selected_items:
        if item["id"] in done_ids:
            print(f"SKIP {item['id']} ({item.get('category', '?')}) already done")
            continue

        result = run_one_fn(item)
        # Replace by id if exists, else append
        idx = next((i for i, it in enumerate(items) if it.get("id") == result["id"]), None)
        if idx is not None:
            items[idx] = result
        else:
            items.append(result)

        if result.get("error"):
            error_count += 1
            status = f"ERROR ({result['error'][:50]})"
        elif is_refusal_fn(result.get("final_answer", "")):
            status = "REFUSED"
        else:
            status = "ANSWERED"
            done_count += 1

        print(f"{result['id']} ({result.get('category', '?')}) {result['latency_ms']}ms {status}")
        save_fn(output_path, header, items)

    return items, done_count, error_count


def main(argv=None):
    parser = argparse.ArgumentParser(description="Answer quality eval")
    parser.add_argument("--golden", default=str(EVAL_DIR / "golden.json"))
    parser.add_argument("--manifest", default=str(EVAL_DIR / "corpus_manifest.json"))
    parser.add_argument("--corpus", default=str(EVAL_DIR / "corpus"))
    parser.add_argument("--include-unverified", action="store_true")
    parser.add_argument("--include-refusal", dest="include_refusal", action="store_true", default=True)
    parser.add_argument("--no-include-refusal", dest="include_refusal", action="store_false")
    parser.add_argument("--config", default="full", choices=list(CONFIGS.keys()))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--categories", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    if args.output is None:
        args.output = str(EVAL_DIR / "results" / f"answers_{args.config}.json")

    temp_dir = tempfile.mkdtemp(prefix="answer_eval_")
    os.environ["DATA_DIR"] = temp_dir

    config_env = CONFIGS[args.config]
    for k, v in config_env.items():
        os.environ[k] = v

    from agentic_rag.config import wait_for_embeddings
    from agentic_rag.ingestion import index_document
    from agentic_rag.graph import stream_answer

    if not wait_for_embeddings(timeout=300.0):
        print("Embedding model did not finish loading within 300 seconds.")
        return 1

    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    for entry in _index_order(manifest):
        result = index_document(str(Path(args.corpus) / entry["file"]))
        status = result.get("status")
        print(f"Index {entry['file']}: {status}")
        if status != "success":
            raise RuntimeError(f"Indexing failed for {entry['file']}: {result}")

    all_items = load_items(args.golden, include_unverified=args.include_unverified, include_refusal=args.include_refusal)
    categories = args.categories.split(",") if args.categories else None
    selected_items = select_items(all_items, categories=categories, limit=args.limit, start=args.start)

    header, existing_items = (None, [])
    done_ids = set()
    if args.resume:
        header, existing_items = load_existing_output(args.output)
        if header and header.get("config") != args.config:
            print(f"Warning: existing output config '{header.get('config')}' differs from requested '{args.config}'")
        for item in existing_items:
            if item.get("error") is None:
                done_ids.add(item.get("id"))

    if header is None:
        header = {
            "config": args.config,
            "created": datetime.now(timezone.utc).isoformat(),
            "n_selected": len(selected_items),
        }

    thread_id_prefix = f"ans-{args.config}"

    def run_one_wrapper(item):
        return run_one(item, thread_id_prefix, stream_answer)

    items, done_count, error_count = run_loop(
        selected_items,
        existing_items,
        done_ids,
        run_one_wrapper,
        save_output,
        header,
        args.output,
        is_refusal,
    )

    print(f"Done: {done_count} answered, {error_count} errors, {len(items)} total written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())