"""
Graph State & Structured Output Schemas
========================================
Defines the shared AgentState TypedDict and Pydantic structured output models
for batched query planning, batched grading, and batched reframing.
"""

import operator
from typing import Annotated, List, Dict, Any, Optional
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langgraph.graph.message import add_messages


# =====================================================================
# PYDANTIC STRUCTURED OUTPUT SCHEMAS
# =====================================================================

class PlannerOutput(BaseModel):
    """Structured output for the Planner Node (Query Rewriting & Targeted Decomposition)."""
    standalone_query: str = Field(
        description="A clear, self-contained question resolving all pronouns and context from conversation history."
    )
    sub_queries: List[str] = Field(
        description="1 to 3 targeted search queries. DEFAULT: return exactly 1 sub-query. "
                    "Only decompose into 2 or 3 distinct sub-queries if the question is explicitly "
                    "multi-part or directly compares distinct concepts (e.g. 'Compare A and B')."
    )


class RoutedPlannerOutput(PlannerOutput):
    """Planner output with a routing decision (used only when DIRECT_ROUTE is on)."""
    route: str = Field(
        default="docs",
        description="One of: docs, history, general. Use docs whenever unsure.",
    )


class SubQueryGrade(BaseModel):
    """Relevance evaluation for a single sub-query against its retrieved chunks."""
    sub_query_id: str = Field(
        description="The unique identifier of the sub-query being graded (e.g. 'sq_0')."
    )
    relevant_chunk_ids: List[str] = Field(
        default_factory=list,
        description="List of parent chunk IDs that contain factual information relevant to this sub-query."
    )
    sufficient: bool = Field(
        description="True if at least one retrieved chunk contains useful facts to answer this sub-query, False otherwise."
    )
    missing_info: str = Field(
        default="None",
        description="Short description (max 1 concise sentence) of the missing facts if not sufficient; 'None' if sufficient."
    )


class BatchGradeOutput(BaseModel):
    """Batched output evaluating all sub-queries simultaneously in a single LLM call."""
    grades: List[SubQueryGrade] = Field(
        description="List of grades for every sub-query evaluated."
    )


class ReframedQuery(BaseModel):
    """Reformulated query for a failed sub-query."""
    sub_query_id: str = Field(
        description="The sub_query_id corresponding to the failed query."
    )
    reformulated_query: str = Field(
        description="A simpler, focused keyword search query designed to target the missing facts."
    )


class BatchReframeOutput(BaseModel):
    """Batched output rewriting all failed sub-queries simultaneously in a single LLM call."""
    reframed_queries: List[ReframedQuery] = Field(
        description="List of reformulated search queries for all failed sub-queries."
    )


def merge_retrieval_results(current: Optional[List[Dict[str, Any]]], update: Any) -> List[Dict[str, Any]]:
    """Merges parallel retrieval worker outputs while allowing clean state resets between turns."""
    if update is None or (isinstance(update, list) and len(update) == 0):
        return []
    if current is None:
        current = []
    if isinstance(update, list):
        return current + update
    return current + [update]


# =====================================================================
# LANGGRAPH SHARED AGENT STATE
# =====================================================================

class AgentState(TypedDict):
    """Shared state passed between nodes in the Agentic RAG graph."""
    # Conversation message history managed with LangGraph add_messages reducer
    messages: Annotated[list, add_messages]

    # Running summary of older turns for context compression
    summary: str

    # Standalone rewritten user query
    query: str

    # Decomposed sub-queries (1 to MAX_SUB_QUERIES)
    sub_queries: List[Any]

    # Map-Reduce Reducer: parallel retrieval workers append search outputs here; resets on []
    retrieval_results: Annotated[List[Dict[str, Any]], merge_retrieval_results]

    # Failed sub-queries requiring self-correction: [{"sub_query_id": str, "sub_query": str, "missing_info": str}]
    failed_sub_queries: List[Dict[str, Any]]

    # Explicit per-sub-query sufficiency results: [{"sub_query_id": str, "sub_query": str, "sufficient": bool, "missing_info": str}]
    sub_query_results: List[Dict[str, Any]]

    # Coverage across all sub-queries (sufficient sub-queries / total, 0.0 to 1.0)
    coverage: float

    # Self-correction loop retry count (max 1 retry)
    retry_count: int

    # Flag indicating whether uploaded documents lack needed facts
    insufficient_context: bool

    # Total LLM calls executed during the turn
    llm_call_count: int

    # Source citations collected from retrieved chunks
    sources_used: List[str]

    # Whether to include superseded document versions in retrieval (historical queries)
    include_superseded: bool

    # Version conflicts detected during conflict resolution
    version_conflicts: List[str]

    # Injection guard flags accumulated during the turn
    injection_flags: List[str]

    # Guard refusal set by planner when the query is an extraction attempt
    guard_refusal: bool

    # Routing decision from the planner: docs (default), history or general
    route: str

    # Contexts the generator actually saw (after conflict resolution), for faithfulness judging
    final_contexts: List[Dict[str, Any]]

    # Retrieval confidence from the reranker score: {top_rerank, level, would_refuse, ...}
    trust: Dict[str, Any]
