"""Container entry point for the public demo.

Indexes the evaluation corpus (the same files, in the same order as the evaluation) when the data directory is
empty, then starts the Gradio app on all interfaces. DEMO_MODE defaults to true, so uploads, "Mark Superseded"
and "Delete" are disabled.

    python deploy/start.py               # index if needed, then serve
    python deploy/start.py --index-only  # index and exit (used to test without any LLM call)
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
os.environ.setdefault("DEMO_MODE", "true")


def index_corpus() -> None:
    from agentic_rag.config import wait_for_embeddings
    from agentic_rag.ingestion import index_document
    from agentic_rag.stores import get_indexed_docs
    from run_answer_eval import _index_order

    existing = get_indexed_docs()
    have = {str(d.get("source")) for d in existing}
    manifest = json.loads((ROOT / "eval" / "corpus_manifest.json").read_text(encoding="utf-8"))
    files = [ROOT / "eval" / "corpus" / e["file"] for e in _index_order(manifest)]
    tables_dir = ROOT / "eval" / "corpus_tables"
    if tables_dir.is_dir():
        files += sorted(p for p in tables_dir.iterdir() if p.suffix.lower() in (".csv", ".xlsx", ".docx", ".pdf"))
    todo = [p for p in files if p.name not in have]
    if not todo:
        print(f"[deploy] corpus already indexed: {len(existing)} documents")
        return
    if existing:
        print(f"[deploy] partial corpus found ({len(existing)} of {len(files)}); indexing the missing {len(todo)} files")
    if not wait_for_embeddings(timeout=600.0):
        raise SystemExit("[deploy] the embedding model did not finish loading")
    for path in todo:
        result = index_document(str(path))
        print(f"[deploy] index {path.name}: {result.get('status')}")
        if result.get("status") != "success":
            raise SystemExit(f"[deploy] indexing failed for {path.name}: {result}")
    print(f"[deploy] indexed {len(get_indexed_docs())} documents")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-only", action="store_true")
    args = parser.parse_args()
    index_corpus()
    if args.index_only:
        return 0

    from agentic_rag.app import CUSTOM_CSS, create_demo
    from agentic_rag.ui_theme import THEME

    port = int(os.getenv("PORT", "7860"))
    demo = create_demo()
    demo.queue().launch(server_name="0.0.0.0", server_port=port, share=False, css=CUSTOM_CSS, theme=THEME)
    return 0


if __name__ == "__main__":
    sys.exit(main())
