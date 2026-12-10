"""Retrieval ablation eval runner (CLI + importable).

Real run (not used by offline tests):
    .venv\\Scripts\\python.exe eval\\run_retrieval_eval.py --include-unverified

Offline tests inject a fake retrieve_fn into run_config(); importing this
module does not import agentic_rag (heavy / model-loading) and does no I/O
besides optionally reading the corpus manifest for the superseded map.
"""

import argparse
import json
import logging
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

EVAL_DIR = Path(__file__).resolve().parent
BASE_DIR = EVAL_DIR.parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from retrieval_metrics import aggregate  # noqa: E402
from retrieval_metrics import build_superseded_map  # noqa: E402
from retrieval_metrics import hit_at_k, mrr, ndcg_at_k, recall_at_k  # noqa: E402
from retrieval_metrics import stale_leak as stale_leak_at_k  # noqa: E402

CONFIGS = {
    "naive": {
        "HYBRID_ENABLED": "false",
        "RERANK_ENABLED": "false",
        "VERSIONING_ENABLED": "false",
    },
    "versioning": {
        "HYBRID_ENABLED": "false",
        "RERANK_ENABLED": "false",
        "VERSIONING_ENABLED": "true",
    },
    "hybrid": {
        "HYBRID_ENABLED": "true",
        "RERANK_ENABLED": "false",
        "VERSIONING_ENABLED": "true",
    },
    "full": {
        "HYBRID_ENABLED": "true",
        "RERANK_ENABLED": "true",
        "VERSIONING_ENABLED": "true",
    },
}

METRICS = ["hit@1", "hit@3", "hit@5", "recall@5", "mrr", "ndcg@5", "stale_leak@5"]
STALE_CATEGORIES = {"current_version", "cross_doc", "multi_hop", "single_fact"}

_BM25_RE = re.compile(r"bm25=(\d+)")
INGESTION_LOGGER_NAME = "agentic_rag.ingestion"


def _load_unversioned_files(manifest_path):
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    except Exception:
        return set()
    return {
        entry["file"]
        for entry in manifest
        if isinstance(entry, dict)
        and entry.get("file")
        and entry.get("role") != "versioned"
    }


def _normalize_ranked(ranked, unversioned_files):
    return [
        (file, None if file in unversioned_files else version)
        for file, version in ranked
    ]


class _Bm25CountingHandler(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.INFO)
        self.nonzero = 0
        self.total = 0

    def emit(self, record):
        try:
            message = record.getMessage()
        except Exception:
            return
        match = _BM25_RE.search(message)
        if match:
            self.total += 1
            if int(match.group(1)) > 0:
                self.nonzero += 1


def load_items(golden_path, include_unverified=False, include_refusal=False):
    """Load golden items: skip should_refuse unless include_refusal; skip unverified unless flagged."""
    with open(golden_path, "r", encoding="utf-8") as f:
        golden = json.load(f)
    items = []
    for item in golden:
        if item.get("should_refuse") and not include_refusal:
            continue
        if not include_unverified and item.get("verified") is not True:
            continue
        items.append(item)
    return items


def _to_ranked(results):
    ranked = []
    for result in results or []:
        if isinstance(result, dict):
            source = result.get("source") or result.get("file")
            version = result.get("version")
        elif isinstance(result, (tuple, list)) and len(result) >= 2:
            source, version = result[0], result[1]
        else:
            continue
        if source is not None:
            ranked.append((source, version))
    return ranked


def _aggregate_metrics(per_item):
    aggregated = {}
    for metric in METRICS:
        values = [entry[metric] for entry in per_item if entry.get(metric) is not None]
        aggregated[metric] = aggregate(values)
    return aggregated


def _summarize(per_item):
    categories = {}
    for entry in per_item:
        categories.setdefault(entry["category"], []).append(entry)
    per_category = {
        category: {"n": len(entries), "metrics": _aggregate_metrics(entries)}
        for category, entries in categories.items()
    }
    return {
        "n": len(per_item),
        "metrics": _aggregate_metrics(per_item),
        "per_category": per_category,
    }


def run_config(
    items,
    retrieve_fn,
    config_name="fake",
    superseded_map=None,
    manifest_path=None,
    top_k=5,
    bm25_handler=None,
    clear_cache_fn=None,
    unversioned_files=None,
):
    """Run one config over items with an injectable retrieve_fn.

    retrieve_fn is called as retrieve_fn(query, top_k=top_k,
    include_superseded=bool) and must return parent dicts (with
    "source"/"version" keys) or (file, version) tuples.
    """
    if clear_cache_fn is not None:
        clear_cache_fn()
    manifest = Path(manifest_path) if manifest_path else EVAL_DIR / "corpus_manifest.json"
    if superseded_map is None:
        try:
            superseded_map = build_superseded_map(manifest)
        except Exception:
            superseded_map = {}
    if unversioned_files is None:
        unversioned_files = _load_unversioned_files(manifest)
    else:
        unversioned_files = set(unversioned_files)

    handler = bm25_handler if bm25_handler is not None else _Bm25CountingHandler()
    start_nonzero = handler.nonzero
    start_total = handler.total
    logger = logging.getLogger(INGESTION_LOGGER_NAME)
    previous_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    per_item = []
    try:
        for item in items:
            version_scope = str(item.get("version_scope", "current"))
            include_superseded = version_scope.startswith("historical")
            results = retrieve_fn(
                item.get("question", ""),
                top_k=top_k,
                include_superseded=include_superseded,
            )
            ranked = _normalize_ranked(_to_ranked(results), unversioned_files)
            relevant = {
                (source.get("file"), source.get("version"))
                for source in (item.get("expected_sources") or [])
                if isinstance(source, dict)
            }
            stale_eligible = (
                version_scope == "current"
                and item.get("category") in STALE_CATEGORIES
            )
            per_item.append(
                {
                    "id": item.get("id"),
                    "category": item.get("category"),
                    "version_scope": version_scope,
                    "question": item.get("question", ""),
                    "include_superseded": include_superseded,
                    "relevant": [[file, version] for file, version in sorted(relevant, key=lambda x: (str(x[0]), str(x[1])))],
                    "ranked": [[file, version] for file, version in ranked],
                    "hit@1": hit_at_k(ranked, relevant, 1),
                    "hit@3": hit_at_k(ranked, relevant, 3),
                    "hit@5": hit_at_k(ranked, relevant, 5),
                    "recall@5": recall_at_k(ranked, relevant, 5),
                    "mrr": mrr(ranked, relevant),
                    "ndcg@5": ndcg_at_k(ranked, relevant, 5),
                    "stale_leak@5": (
                        stale_leak_at_k(ranked, superseded_map, 5)
                        if stale_eligible
                        else None
                    ),
                }
            )
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)

    summary = _summarize(per_item)
    return {
        "config": config_name,
        "n": summary["n"],
        "overall": summary["metrics"],
        "per_category": summary["per_category"],
        "bm25_nonzero_queries": handler.nonzero - start_nonzero,
        "bm25_log_lines": handler.total - start_total,
        "total_queries": len(per_item),
        "items": per_item,
    }


def build_output(configs, include_unverified=False, top_k=5, n_items=None):
    if n_items is None:
        n_items = 0
        for config in configs.values():
            n_items = config.get("total_queries", len(config.get("items", [])))
            break
    return {
        "meta": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "n_items": n_items,
            "include_unverified": bool(include_unverified),
            "top_k": top_k,
        },
        "configs": configs,
    }


def write_results(output_path, configs, include_unverified=False, top_k=5, n_items=None):
    output = build_output(
        configs, include_unverified=include_unverified, top_k=top_k, n_items=n_items
    )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return output


def _index_order(manifest):
    versioned = [e for e in manifest if e.get("role") == "versioned"]
    others = [e for e in manifest if e.get("role") != "versioned"]
    versioned.sort(key=lambda e: (e.get("version") if e.get("version") is not None else 0))
    return versioned + others


def _print_table(configs):
    columns = ["hit@1", "hit@5", "recall@5", "mrr", "ndcg@5", "stale_leak@5", "bm25_nonzero", "bm25_log_lines"]
    header = f"{'config':<12}" + "".join(f"{col:>14}" for col in columns)
    print(header)
    print("-" * len(header))
    for name, config in configs.items():
        overall = config.get("overall", {})
        row = f"{name:<12}"
        for col in columns:
            if col == "bm25_nonzero":
                value = str(config.get("bm25_nonzero_queries", 0))
            elif col == "bm25_log_lines":
                value = str(config.get("bm25_log_lines", 0))
            else:
                value = f"{overall.get(col, {}).get('mean', 0.0):.4f}"
            row += f"{value:>14}"
        print(row)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Retrieval ablation eval")
    parser.add_argument("--include-unverified", action="store_true")
    parser.add_argument("--golden", default=str(EVAL_DIR / "golden.json"))
    parser.add_argument("--manifest", default=str(EVAL_DIR / "corpus_manifest.json"))
    parser.add_argument("--corpus", default=str(EVAL_DIR / "corpus"))
    parser.add_argument(
        "--output", default=str(EVAL_DIR / "results" / "retrieval_ablation.json")
    )
    args = parser.parse_args(argv)

    temp_dir = tempfile.mkdtemp(prefix="retrieval_eval_")
    os.environ["DATA_DIR"] = temp_dir
    os.environ["VERSIONING_ENABLED"] = "true"

    from agentic_rag.config import wait_for_embeddings
    from agentic_rag.hybrid import clear_bm25_cache
    from agentic_rag.ingestion import index_document, retrieve_parents

    if not wait_for_embeddings(timeout=300.0):
        print("Embedding model did not finish loading within 300 seconds.")
        return 1

    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    for entry in _index_order(manifest):
        result = index_document(str(Path(args.corpus) / entry["file"]))
        print(f"Index {entry['file']}: {result.get('status')}")

    items = load_items(args.golden, include_unverified=args.include_unverified)
    superseded_map = build_superseded_map(args.manifest)

    configs = {}
    for config_name, env in CONFIGS.items():
        with patch.dict(os.environ, env):
            configs[config_name] = run_config(
                items,
                retrieve_parents,
                config_name=config_name,
                superseded_map=superseded_map,
                top_k=5,
                clear_cache_fn=clear_bm25_cache,
            )

    write_results(
        args.output,
        configs,
        include_unverified=args.include_unverified,
        top_k=5,
        n_items=len(items),
    )
    print(f"Wrote {args.output} ({len(items)} items)")
    _print_table(configs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
