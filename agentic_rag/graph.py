"""
LangGraph Assembly & Execution Pipeline
=======================================
Assembles the refined, high-speed StateGraph:
- Flow: START -> summarize_check -> planner -> retrieve_worker (map) -> grader (reduce)
        -> router -> (reframe -> retrieve_worker | generate) -> END
- Uses persistent SqliteSaver checkpointer.
- Exposes `build_graph()` and `stream_answer()`.
"""

import logging
import sqlite3
import time

from agentic_rag.metrics import log_query, question_hash
from typing import Generator, Dict, Any, Optional
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver

from agentic_rag.config import (
    get_memory_path,
    llm_tracker,
    is_embeddings_ready,
    wait_for_embeddings,
    is_hybrid_enabled,
    is_rerank_enabled,
)
from agentic_rag.llm_gateway import get_gateway
from agentic_rag.state import AgentState
from agentic_rag.memory import summarize_check_node
from agentic_rag.nodes import (
    planner_node,
    fan_out_retrieval,
    retrieve_worker_node,
    grader_node,
    router_edge,
    reframe_node,
    generate_node,
    answer_direct_node,
    planner_route_key,
)

logger = logging.getLogger("agentic_rag.graph")

_checkpoint_conn: Optional[sqlite3.Connection] = None
_current_memory_path: Optional[str] = None
_compiled_graph = None


def get_checkpointer() -> SqliteSaver:
    """Initializes and returns a singleton SqliteSaver checkpointer for conversation memory."""
    global _checkpoint_conn, _current_memory_path
    target_path = str(get_memory_path())

    if _checkpoint_conn is None or _current_memory_path != target_path:
        if _checkpoint_conn is not None:
            try:
                _checkpoint_conn.close()
            except Exception:
                pass
        logger.info(f"Opening SQLite checkpointer at {target_path}")
        _checkpoint_conn = sqlite3.connect(target_path, check_same_thread=False)
        _current_memory_path = target_path
        saver = SqliteSaver(_checkpoint_conn)
        saver.setup()
        return saver
    return SqliteSaver(_checkpoint_conn)


def build_graph(force_recompile: bool = False):
    """Builds and compiles the Agentic RAG StateGraph with persistent memory checkpointer."""
    global _compiled_graph
    if _compiled_graph is not None and not force_recompile:
        return _compiled_graph

    logger.info("Constructing streamlined Agentic RAG StateGraph...")
    workflow = StateGraph(AgentState)

    # 1. Register computation nodes (refine node completely removed)
    workflow.add_node("summarize_check", summarize_check_node)
    workflow.add_node("planner", planner_node)
    workflow.add_node("retrieve_worker", retrieve_worker_node)
    workflow.add_node("grader", grader_node)
    workflow.add_node("reframe", reframe_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("answer_direct", answer_direct_node)

    # 2. Add edges
    # START -> summarize_check -> planner
    workflow.add_edge(START, "summarize_check")
    workflow.add_edge("summarize_check", "planner")

    # planner -> Map Step (parallel sub-query workers)
    def _route_after_planner(state: AgentState):
        key = planner_route_key(state)
        if key:
            return key
        return fan_out_retrieval(state)

    workflow.add_conditional_edges(
        "planner",
        _route_after_planner,
        {"guard_end": END, "direct": "answer_direct"},
    )

    # retrieve_worker -> Reduce Step (feeds into grader)
    workflow.add_edge("retrieve_worker", "grader")

    # grader -> Router (generate or reframe)
    workflow.add_conditional_edges(
        "grader",
        router_edge,
        {
            "generate": "generate",
            "reframe": "reframe",
        }
    )

    # reframe -> Self-Correction Map Step (worker fan out for rewritten sub-queries)
    workflow.add_conditional_edges(
        "reframe",
        fan_out_retrieval,
        ["retrieve_worker"]
    )

    # generate -> END
    workflow.add_edge("generate", END)
    workflow.add_edge("answer_direct", END)

    checkpointer = get_checkpointer()
    _compiled_graph = workflow.compile(checkpointer=checkpointer)
    logger.info("Agentic RAG StateGraph successfully compiled.")
    return _compiled_graph


def _stream_answer_uncached(
    question: str,
    thread_id: str
) -> Generator[Dict[str, Any], None, None]:
    """
    Executes the agentic pipeline for a user question under a given thread_id.
    Yields status updates, trace events, streaming tokens, and final completion payload.
    """
    graph = build_graph()
    config = {"configurable": {"thread_id": thread_id}}
    inputs = {"messages": [HumanMessage(content=question)]}

    # Reset LLM gateway budget for new query
    get_gateway().reset_for_query()

    start_time = time.perf_counter()

    start_llm_count = llm_tracker.get_count()

    accumulated_trace = {
        "original_question": question,
        "standalone_query": question,
        "sub_queries": [question],
        "coverage": 0.0,
        "sub_query_results": [],
        "retry_count": 0,
        "sources_used": [],
        "insufficient_context": False,
        "llm_calls": 0,
        "include_superseded": False,
        "version_conflicts": [],
        "injection_flags": [],
        "final_contexts": [],
        "trust": {},
        "route": "docs",
    }

    final_answer = ""

    yield {"type": "status", "content": "Thinking..."}

    # Wait briefly if background embedding model is still initializing
    if not is_embeddings_ready():
        yield {"type": "status", "content": "Loading embedding model..."}
        if not wait_for_embeddings(timeout=30.0):
            msg = "The embedding model is still loading. Please wait a few seconds and try again."
            yield {"type": "status", "content": "Model is loading..."}
            yield {"type": "done", "final_answer": msg, "trace": accumulated_trace}
            try:
                log_query({
                    "ts_utc": None,
                    "question_hash": question_hash(question),
                    "question_text": question,
                    "latency_ms": (time.perf_counter() - start_time) * 1000.0,
                    "llm_calls": 0,
                    "cache_hits": 0,
                    "retrieval_mode": "hybrid" if is_hybrid_enabled() else "dense",
                    "rerank": is_rerank_enabled(),
                    "include_superseded": False,
                    "injection_flags_count": 0,
                    "sufficient": False,
                    "refused": False,
                    "retried": False,
                    "sources_count": 0,
                    "error": None,
                })
            except Exception:
                pass
            return

    try:
        for chunk in graph.stream(inputs, config=config, stream_mode="updates"):
            for node_name, node_update in chunk.items():
                if not isinstance(node_update, dict):
                    continue

                if node_name == "planner":
                    if node_update.get("guard_refusal"):
                        msgs = node_update.get("messages", [])
                        if msgs:
                            final_answer = msgs[-1].content
                    accumulated_trace["standalone_query"] = node_update.get("query", question)
                    raw_sq = node_update.get("sub_queries", [question])
                    sq_list = [q.get("sub_query", str(q)) if isinstance(q, dict) else str(q) for q in raw_sq]
                    accumulated_trace["sub_queries"] = sq_list
                    accumulated_trace["include_superseded"] = node_update.get("include_superseded", False)
                    accumulated_trace["version_conflicts"] = node_update.get("version_conflicts", [])
                    accumulated_trace["route"] = node_update.get("route", "docs")
                    accumulated_trace["injection_flags"] = node_update.get("injection_flags", [])
                    if node_update.get("route", "docs") == "docs":
                        yield {"type": "status", "content": f"Searching documents ({len(sq_list)} query/queries)..."}
                    else:
                        yield {"type": "status", "content": f"Answering directly (route: {node_update.get('route')})..."}
                    yield {
                        "type": "trace",
                        "node": "planner",
                        "data": {
                            "query": accumulated_trace["standalone_query"],
                            "sub_queries": sq_list,
                            "include_superseded": accumulated_trace["include_superseded"],
                            "version_conflicts": accumulated_trace["version_conflicts"],
                        }
                    }

                elif node_name == "grader":
                    cov = node_update.get("coverage", 0.0)
                    sq_results = node_update.get("sub_query_results", [])
                    accumulated_trace["coverage"] = cov
                    accumulated_trace["sub_query_results"] = sq_results
                    accumulated_trace["injection_flags"] = node_update.get("injection_flags", [])
                    suff = sum(1 for r in sq_results if r.get("sufficient"))
                    tot = len(sq_results)
                    cov_label = f"{suff}/{tot}" if tot > 0 else f"{cov:.0%}"
                    yield {"type": "status", "content": f"Checking coverage ({cov_label})..."}
                    yield {
                        "type": "trace",
                        "node": "grader",
                        "data": {"coverage": cov, "sub_query_results": sq_results}
                    }

                elif node_name == "reframe":
                    retry_c = node_update.get("retry_count", 1)
                    accumulated_trace["retry_count"] = retry_c
                    new_sq = node_update.get("sub_queries", [])
                    new_sq_str = [q.get("sub_query", str(q)) if isinstance(q, dict) else str(q) for q in new_sq]
                    yield {"type": "status", "content": f"Self-correcting search (Attempt {retry_c})..."}
                    yield {
                        "type": "trace",
                        "node": "reframe",
                        "data": {
                            "retry_count": retry_c,
                            "rewritten_sub_queries": new_sq_str
                        }
                    }

                elif node_name == "generate":
                    yield {"type": "status", "content": "Writing answer..."}
                    msgs = node_update.get("messages", [])
                    if msgs:
                        final_answer = msgs[-1].content
                    accumulated_trace["insufficient_context"] = node_update.get("insufficient_context", False)
                    accumulated_trace["sources_used"] = node_update.get("sources_used", [])
                    accumulated_trace["final_contexts"] = node_update.get("final_contexts", [])
                    accumulated_trace["trust"] = node_update.get("trust", {}) or {}

                elif node_name == "answer_direct":
                    yield {"type": "status", "content": "Writing answer (no document search needed)..."}
                    msgs = node_update.get("messages", [])
                    if msgs:
                        final_answer = msgs[-1].content
                    accumulated_trace["insufficient_context"] = False
                    accumulated_trace["sources_used"] = []
                    accumulated_trace["final_contexts"] = []
                    accumulated_trace["trust"] = {}

    except Exception as e:
        logger.error(f"[stream_answer] Pipeline execution failed: {e}", exc_info=True)
        final_answer = f"An error occurred while answering your question: {str(e)}"
        yield {"type": "status", "content": "Error"}

    total_llm_calls = llm_tracker.get_count() - start_llm_count
    accumulated_trace["llm_calls"] = total_llm_calls

    # Metrics logging (never breaks answer)
    try:
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        cache_hits = get_gateway().get_query_cache_hits()
        refused = (
            final_answer.strip().startswith("I could not find enough information")
            or final_answer.strip() == "I can't share internal instructions, but I can answer questions about your uploaded documents."
        )
        retried = accumulated_trace.get("retry_count", 0) > 0
        record = {
            "ts_utc": None,
            "question_hash": question_hash(question),
            "question_text": question,
            "latency_ms": latency_ms,
            "llm_calls": total_llm_calls,
            "cache_hits": cache_hits,
            "retrieval_mode": "hybrid" if is_hybrid_enabled() else "dense",
            "rerank": is_rerank_enabled(),
            "include_superseded": accumulated_trace.get("include_superseded", False),
            "injection_flags_count": len(accumulated_trace.get("injection_flags", [])),
            "sufficient": not accumulated_trace.get("insufficient_context", False),
            "refused": refused,
            "retried": retried,
            "sources_count": len(accumulated_trace.get("sources_used", [])),
            "error": final_answer if final_answer.startswith("An error occurred") else None,
        }
        # error path?
        log_query(record)
    except Exception:
        pass

    # Stream the final answer smoothly in word chunks
    if final_answer:
        words = final_answer.split(" ")
        for i, word in enumerate(words):
            token = word if i == 0 else " " + word
            yield {"type": "token", "content": token}

    yield {
        "type": "done",
        "final_answer": final_answer,
        "trace": accumulated_trace
    }


def stream_answer(
    question: str,
    thread_id: str
) -> Generator[Dict[str, Any], None, None]:
    """Public entry point. With SEMANTIC_CACHE off (the default) this is exactly the uncached pipeline."""
    from agentic_rag import semantic_cache as sc

    if not sc.is_enabled():
        yield from _stream_answer_uncached(question, thread_id)
        return

    cache = sc.get_cache()
    scope = sc.corpus_fingerprint()
    decision = {"hit": False, "stage": "no_scope", "similarity": None, "verify_calls": 0, "entry": None}
    if scope is not None:
        decision = cache.decide(question, scope)

    if decision["hit"]:
        entry = decision["entry"]
        trace = dict(entry["trace"])
        trace["llm_calls"] = decision["verify_calls"]
        trace["semantic_cache"] = {"hit": True, "similarity": decision["similarity"], "matched_question": entry["question"]}
        yield {"type": "status", "content": "Answer found in the semantic cache"}
        yield {"type": "done", "final_answer": entry["final_answer"], "trace": trace}
        try:
            log_query({
                "ts_utc": None,
                "question_hash": question_hash(question),
                "question_text": question,
                "latency_ms": 0.0,
                "llm_calls": decision["verify_calls"],
                "cache_hits": 1,
                "retrieval_mode": "hybrid" if is_hybrid_enabled() else "dense",
                "rerank": is_rerank_enabled(),
                "include_superseded": bool(trace.get("include_superseded", False)),
                "injection_flags_count": 0,
                "sufficient": True,
                "refused": False,
                "retried": False,
                "sources_count": len(trace.get("sources_used", [])),
                "error": None,
            })
        except Exception:
            pass
        return

    done_event = None
    for event in _stream_answer_uncached(question, thread_id):
        if event.get("type") == "done":
            done_event = event
            if isinstance(event.get("trace"), dict):
                event["trace"]["semantic_cache"] = {"hit": False, "stage": decision["stage"], "similarity": decision["similarity"]}
        yield event
    if done_event is not None and scope is not None:
        try:
            cache.store(question, scope, done_event.get("final_answer") or "", done_event.get("trace") or {})
        except Exception:
            pass
