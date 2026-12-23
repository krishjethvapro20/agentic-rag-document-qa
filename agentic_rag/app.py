"""
Gradio 6 Interactive Web Application
=====================================
Clean, professional UI featuring:
- Header with title and subtitle
- Left sidebar: file upload (documents, tables, audio), index button, live indexed registry, and New Chat
- Main area: streaming chat, 3 example buttons, and collapsible "How I answered" trace
- Native Gradio Accordion trace display below the chatbot for guaranteed rendering across all browsers
- Real-time status indicators driven by the pipeline stream
- Background non-blocking embedding model preloader
"""

import os
import uuid
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any, Generator
import gradio as gr

from agentic_rag.config import (
    is_embeddings_ready,
    wait_for_embeddings,
    preload_embeddings_in_background,
    LLM_PROVIDER,
)
from agentic_rag.ingestion import index_document
from agentic_rag.stores import get_indexed_docs, ensure_versioning_ready, mark_doc_status, delete_document, sync_qdrant_doc_payload_for_doc
from agentic_rag.graph import stream_answer
from agentic_rag.ui_theme import THEME, UI_CSS

logger = logging.getLogger("agentic_rag.app")

CUSTOM_CSS = """
footer { display: none !important; }
#footer { display: none !important; }
.trace-details {
    margin-top: 10px;
    border: 1px solid #e5e7eb;
    border-radius: 6px;
    padding: 8px 12px;
    background-color: #f9fafb;
}
.trace-details summary {
    cursor: pointer;
    font-weight: 600;
    font-size: 0.85rem;
    color: #4b5563;
}
.trace-content {
    margin-top: 8px;
    font-size: 0.82rem;
    line-height: 1.5;
    color: #374151;
}
.trace-item {
    margin-bottom: 4px;
}
"""

CUSTOM_CSS = CUSTOM_CSS + UI_CSS

EXAMPLE_QUESTIONS = [
    "What is Shor's algorithm and which encryption system does it threaten?",
    "Compare supervised learning and reinforcement learning in terms of training inputs, feedback, and objectives.",
    "What are the common regularization techniques used to prevent overfitting in supervised learning?",
]


def format_indexed_docs_markdown() -> str:
    """Formats the list of currently indexed documents into a clean Markdown table."""
    try:
        docs = get_indexed_docs()
        if not docs:
            return "*No documents indexed yet. Upload a document or audio file to begin.*"

        lines = ["| Document | Family | Version | Status | Pages | Chunks |", "|---|---|---|---|---|---|"]
        for d in docs:
            page_range = f"{d['min_page']}-{d['max_page']}" if d['min_page'] != d['max_page'] else str(d['min_page'])
            lines.append(f"| `{d['source']}` | {d['doc_family']} | {d['version']} | <span class='badge {d['status']}'>{d['status']}</span> | {page_range} | {d['parent_count']} |")
        return "\n".join(lines)
    except Exception as e:
        logger.error(f"Error formatting indexed documents: {e}", exc_info=True)
        return "*Error loading indexed documents.*"


def _demo_mode() -> bool:
    return os.environ.get("DEMO_MODE", "false").lower() in ("1", "true", "yes")


def _dropdown_choices():
    return [(f"{d['source']} (v{d['version']} - {d['status']})", d['doc_id']) for d in get_indexed_docs()]


def handle_mark_superseded(doc_id: str):
    if _demo_mode():
        return "DEMO_MODE: actions disabled.", get_indexed_docs(), gr.update(choices=_dropdown_choices(), value=None)
    docs = get_indexed_docs()
    target = next((d for d in docs if d['doc_id'] == doc_id), None)
    if target is None:
        return "Document not found.", get_indexed_docs(), gr.update(choices=_dropdown_choices(), value=None)
    family = target['doc_family']
    current_of_family = [d for d in docs if d['doc_family'] == family and d['status'] == 'current']
    if len(current_of_family) <= 1 and target['status'] == 'current':
        return "Blocked: this is the only current document of its family.", get_indexed_docs(), gr.update(choices=_dropdown_choices(), value=None)
    mark_doc_status(doc_id, 'superseded')
    try:
        from agentic_rag.stores import get_qdrant_client
        sync_qdrant_doc_payload_for_doc(get_qdrant_client(), doc_id)
    except Exception as e:
        logger.error(f"Qdrant sync error: {e}", exc_info=True)
        return f"Marked superseded (Qdrant sync error: {e}).", get_indexed_docs(), gr.update(choices=_dropdown_choices(), value=None)
    return "Marked superseded.", get_indexed_docs(), gr.update(choices=_dropdown_choices(), value=None)


def handle_delete_document(doc_id: str):
    if _demo_mode():
        return "DEMO_MODE: actions disabled.", get_indexed_docs(), gr.update(choices=_dropdown_choices(), value=None)
    res = delete_document(doc_id)
    if res.get("status") == "error":
        return "Delete failed: the vector index could not be updated, so nothing was removed. Please try again.", get_indexed_docs(), gr.update(choices=_dropdown_choices(), value=None)
    promoted = res.get('promoted')
    if promoted:
        msg = f"Deleted. Promoted v{promoted['version']} to current."
    else:
        msg = "Deleted."
    return msg, get_indexed_docs(), gr.update(choices=_dropdown_choices(), value=None)


def handle_file_upload(files: List[Any]) -> Tuple[str, str]:
    """Indexes multiple uploaded files into Qdrant and SQLite with status report."""
    if _demo_mode():
        return "DEMO_MODE: uploads disabled.", format_indexed_docs_markdown()
    if not files:
        return "No files selected. Please upload document or audio files.", format_indexed_docs_markdown()

    success_count = 0
    already_indexed = 0
    errors = []
    status_parts = []

    for file_obj in files:
        if isinstance(file_obj, str):
            file_path = file_obj
        elif hasattr(file_obj, "path"):
            file_path = file_obj.path
        elif hasattr(file_obj, "name"):
            file_path = file_obj.name
        else:
            file_path = str(file_obj)

        filename = Path(file_path).name
        try:
            res = index_document(file_path)
            status = res.get("status")
            if status == "already_indexed":
                already_indexed += 1
            elif status == "rejected":
                errors.append(f"`{filename}`: {res.get('error', 'rejected')}")
            elif status == "success":
                success_count += 1
                notice = res.get("notice")
                if notice:
                    status_parts.append(f"`{filename}`: {notice}")
            else:
                errors.append(f"`{filename}`: unexpected status '{status}'")
        except Exception as e:
            logger.error(f"Error indexing {filename}: {e}", exc_info=True)
            errors.append(f"`{filename}`: {str(e)}")

    if success_count > 0:
        status_parts.append(f"Indexed **{success_count}** new document(s).")
    if already_indexed > 0:
        status_parts.append(f"**{already_indexed}** document(s) were already indexed.")
    if errors:
        status_parts.append("Errors:\n" + "\n".join(f"- {err}" for err in errors))

    return "\n\n".join(status_parts), format_indexed_docs_markdown()


def format_trace_markdown(trace: Dict[str, Any]) -> str:
    """Formats the 'How I answered' section as clean Markdown for both accordion and message embedding."""
    if not trace:
        return "*(No trace data available for this query.)*"

    orig = trace.get("original_question", "")
    standalone = trace.get("standalone_query", "")
    sub_queries = trace.get("sub_queries", [])
    coverage = trace.get("coverage", 0.0)
    sq_results = trace.get("sub_query_results", [])
    retries = trace.get("retry_count", 0)
    sources = trace.get("sources_used", [])
    llm_calls = trace.get("llm_calls", 0)
    insufficient = trace.get("insufficient_context", False)

    lines = ["### Query Trace & Pipeline Metrics\n"]

    # Standalone rewritten query (only show if changed from original)
    if standalone and standalone.strip() != orig.strip():
        lines.append(f"- **Rewritten Query:** {standalone}")

    # Sub-queries
    if sub_queries:
        if len(sub_queries) == 1:
            lines.append(f"- **Search Query:** `{sub_queries[0]}`")
        else:
            lines.append(f"- **Decomposed Sub-queries ({len(sub_queries)}):**")
            for sq in sub_queries:
                lines.append(f"  - `{sq}`")

    # Direct routes (general / history) skip retrieval, so coverage does not apply
    route = trace.get("route", "docs")
    if route in ("general", "history"):
        lines.append(f"- **Route:** `{route}` (no documents searched)")
        lines.append(f"- **Logical LLM Calls:** `{llm_calls}`")
        return "\n".join(lines)

    # Coverage & Retries
    retry_label = f"Yes ({retries} self-correction attempt)" if retries > 0 else "No (first pass passed)"
    if sq_results:
        suff_count = sum(1 for r in sq_results if r.get("sufficient"))
        cov_detail = f"{suff_count}/{len(sq_results)} sub-queries sufficient"
        lines.append(f"- **Coverage:** `{coverage:.0%}` ({cov_detail})")
    else:
        lines.append(f"- **Coverage:** `{coverage:.0%}`")
    lines.append(f"- **Self-Correction Retry:** {retry_label}")
    lines.append(f"- **Logical LLM Calls:** `{llm_calls}`")
    lines.append(f"- **Context Sufficient:** `{not insufficient}`")
    trust = trace.get("trust") or {}
    if trust.get("level") and trust.get("level") != "unknown":
        lines.append(f"- **Retrieval confidence:** `{trust['level']}` (top rerank score {trust.get('top_rerank')})")

    # Sources Used
    if sources:
        sources_str = ", ".join(f"`{s}`" for s in sources)
        lines.append(f"- **Sources Cited:** {sources_str}")
    else:
        lines.append("- **Sources Cited:** None")

    injection_flags = trace.get("injection_flags", [])
    if injection_flags:
        lines.append(f"Injection guard: {len(injection_flags)} item(s) flagged")

    return "\n".join(lines)


def format_trace_details_html(trace: Dict[str, Any]) -> str:
    """Formats a collapsible HTML details card to append under the assistant's chat bubble."""
    md_content = format_trace_markdown(trace)
    import re as _re
    md_content = _re.sub(r"(\*\*Retrieval confidence:\*\* )`(high|uncertain|low)`",
                         r"\1<span class='chip-conf \2'>\2</span>", md_content)
    return (
        f"<details class='trace-details'>\n"
        f"<summary>How I answered (Trace & Sources)</summary>\n\n"
        f"{md_content}\n"
        f"</details>"
    )


def handle_user_message(
    user_message: str,
    history: List[Dict[str, str]],
    thread_id: Any
) -> Generator[Tuple[List[Dict[str, str]], str, str, str], None, None]:
    """
    Handles question submission: streams answer tokens, updates live status,
    and returns trace metrics upon completion.
    Yields: (history, input_reset, status_text, trace_markdown)
    """
    user_message = user_message.strip()
    default_trace_md = "*(Trace will appear here once query processing begins.)*"

    if not user_message:
        yield history or [], "", "Ready", default_trace_md
        return

    # Check if documents are indexed
    try:
        indexed = get_indexed_docs()
    except Exception as e:
        logger.error(f"Error checking indexed documents: {e}", exc_info=True)
        indexed = []

    if not indexed:
        history = list(history) if history else []
        history.append({"role": "user", "content": user_message})
        history.append({
            "role": "assistant",
            "content": "**No documents indexed yet.** Please upload a document or audio file using the sidebar before asking questions."
        })
        yield history, "", "No documents indexed", "No documents indexed yet."
        return

    # Defensive resolution of thread_id
    if callable(thread_id):
        thread_id = thread_id()
    if not thread_id:
        thread_id = str(uuid.uuid4())

    history = list(history) if history else []
    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": "Thinking..."})

    model_status = "Ready" if is_embeddings_ready() else "Loading models..."
    yield history, "", f"{model_status} | Thinking...", default_trace_md

    if not is_embeddings_ready():
        yield history, "", "Loading embedding model...", default_trace_md
        if not wait_for_embeddings(timeout=30.0):
            history[-1]["content"] = (
                "**Model is loading.** The local embedding model is still initializing. "
                "Please wait a few seconds and submit your question again."
            )
            yield history, "", "Model is loading...", default_trace_md
            return

    try:
        assistant_reply = ""
        current_trace = {}

        for event in stream_answer(user_message, thread_id):
            etype = event.get("type")

            if etype == "status":
                status_text = event.get("content", "Processing...")
                yield history, "", status_text, default_trace_md

            elif etype == "token":
                assistant_reply += event.get("content", "")
                history[-1]["content"] = assistant_reply
                yield history, "", "Writing answer...", default_trace_md

            elif etype == "done":
                final_ans = event.get("final_answer", "") or assistant_reply
                current_trace = event.get("trace", {})
                current_trace["original_question"] = user_message

                # Build trace outputs
                trace_md = format_trace_markdown(current_trace)
                trace_html = format_trace_details_html(current_trace)

                # Append collapsible details under chat message, and update native accordion
                history[-1]["content"] = f"{final_ans}\n\n{trace_html}"
                yield history, "", "Ready", trace_md

    except Exception as e:
        logger.error(f"Error handling message: {e}", exc_info=True)
        err_msg = str(e)
        if "429" in err_msg or "rate limit" in err_msg.lower():
            friendly_err = "**Rate limit reached**: The free-tier LLM provider is rate-limiting requests. Please wait 10 seconds and try again."
        elif "api_key" in err_msg.lower() or "unauthorized" in err_msg.lower():
            friendly_err = "**Authentication Error**: Please verify your API key in the `.env` file."
        else:
            friendly_err = f"**Request Error**: {err_msg}"
        history[-1]["content"] = friendly_err
        yield history, "", "Error", f"Error: {err_msg}"


def reset_chat_session() -> Tuple[List[Dict[str, str]], str, str, str, str]:
    """Starts a new chat session with an isolated thread_id."""
    new_thread = str(uuid.uuid4())
    logger.info(f"Reset chat session to: {new_thread}")
    default_trace = "*(New chat session started. Ask a question to view query trace and metrics.)*"
    return [], "", "Ready", new_thread, default_trace


def create_demo() -> gr.Blocks:
    """Builds and returns the Gradio Blocks UI compatible with Gradio 6."""
    # Ensure versioning (init_db + migrate) runs once so existing docs show in the table
    ensure_versioning_ready()
    # Preload embedding model in a background thread after all module imports complete
    preload_embeddings_in_background()

    # Gradio 6: css is passed to launch(), not gr.Blocks()
    with gr.Blocks(title="Agentic RAG Document Q&A", fill_width=True) as demo:
        session_thread_id = gr.State(lambda: str(uuid.uuid4()))

        # Header
        with gr.Row(equal_height=False, elem_id="top-bar"):
            with gr.Column(scale=8, min_width=300):
                gr.Markdown(
                    "# Agentic RAG Document Q&A\n"
                    "*Autonomous multi-step document reasoning with LangGraph, Qdrant, CRAG, and memory compression.*"
                )
            with gr.Column(scale=2, min_width=160):
                status_badge = gr.Markdown("**Status:** Ready", elem_id="status-badge")
            with gr.Column(scale=1, min_width=130):
                new_chat_btn = gr.Button("New Chat", variant="secondary", size="sm", elem_id="new-chat")
        if _demo_mode():
            gr.Markdown("**DEMO_MODE: actions disabled.**")

        with gr.Row():
            # ================= LEFT: DOCUMENT HUB =================
            with gr.Column(scale=4, min_width=340):
                with gr.Group():
                    gr.Markdown("### Upload and Index")
                    file_input = gr.File(
                        label="Upload Documents or Audio",
                        file_count="multiple",
                        file_types=[".pdf", ".txt", ".csv", ".xlsx", ".docx", ".mp3", ".wav", ".m4a", ".flac", ".ogg"],
                        height=180,
                    )
                    index_btn = gr.Button("Index Documents", variant="primary")
                    index_status = gr.Markdown("Ready to ingest documents.")

                with gr.Group():
                    gr.Markdown("### Manage Indexed Documents")
                    indexed_table = gr.Markdown(value=format_indexed_docs_markdown)
                    doc_dropdown = gr.Dropdown(
                        choices=_dropdown_choices(),
                        label="Select Document",
                    )
                    with gr.Row():
                        mark_superseded_btn = gr.Button("Mark Superseded", interactive=not _demo_mode())
                        delete_doc_btn = gr.Button("Delete Document", variant="stop", interactive=not _demo_mode())
                    doc_status_box = gr.Markdown("")

            # ================= RIGHT: CHAT =================
            with gr.Column(scale=8, min_width=520):
                gr.Markdown("### Example Questions")
                with gr.Row():
                    ex1_btn = gr.Button(EXAMPLE_QUESTIONS[0], size="sm")
                    ex2_btn = gr.Button(EXAMPLE_QUESTIONS[1], size="sm")
                    ex3_btn = gr.Button(EXAMPLE_QUESTIONS[2], size="sm")

                chatbot = gr.Chatbot(
                    label="Assistant",
                    placeholder="**Ask about your documents**\n\nUpload files on the left, then ask a question. Answers cite the file, version and page.",
                    height=560,
                    buttons=["copy"],
                    sanitize_html=False,
                )

                with gr.Row():
                    user_input = gr.Textbox(
                        placeholder="Ask a question about the uploaded documents...",
                        show_label=False,
                        scale=6,
                        container=False,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)

                with gr.Accordion("How I answered (Latest Query Trace & Sources)", open=False, elem_id="latest-trace"):
                    trace_display = gr.Markdown(
                        "*(No trace yet. Ask a question to view query decomposition, coverage, retries, and citations.)*"
                    )

        # Event Wire-ups
        def _on_index(files):
            status, table = handle_file_upload(files)
            return status, table, gr.update(choices=_dropdown_choices(), value=None)

        def _on_mark_superseded(doc_id):
            msg, table, choices = handle_mark_superseded(doc_id)
            return msg, format_indexed_docs_markdown(), choices

        def _on_delete(doc_id):
            msg, table, choices = handle_delete_document(doc_id)
            return msg, format_indexed_docs_markdown(), choices

        index_btn.click(
            fn=_on_index,
            inputs=[file_input],
            outputs=[index_status, indexed_table, doc_dropdown]
        )

        msg_inputs = [user_input, chatbot, session_thread_id]
        msg_outputs = [chatbot, user_input, status_badge, trace_display]

        send_btn.click(
            fn=handle_user_message,
            inputs=msg_inputs,
            outputs=msg_outputs
        )
        user_input.submit(
            fn=handle_user_message,
            inputs=msg_inputs,
            outputs=msg_outputs
        )

        new_chat_btn.click(
            fn=reset_chat_session,
            outputs=[chatbot, user_input, status_badge, session_thread_id, trace_display]
        )

        mark_superseded_btn.click(
            fn=_on_mark_superseded,
            inputs=[doc_dropdown],
            outputs=[doc_status_box, indexed_table, doc_dropdown]
        )
        delete_doc_btn.click(
            fn=_on_delete,
            inputs=[doc_dropdown],
            outputs=[doc_status_box, indexed_table, doc_dropdown]
        )
        ex1_btn.click(fn=lambda: EXAMPLE_QUESTIONS[0], outputs=[user_input])
        ex2_btn.click(fn=lambda: EXAMPLE_QUESTIONS[1], outputs=[user_input])
        ex3_btn.click(fn=lambda: EXAMPLE_QUESTIONS[2], outputs=[user_input])

    return demo
