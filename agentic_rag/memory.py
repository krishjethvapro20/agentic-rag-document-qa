"""
Conversation Memory & Context Compression Module
=================================================
Tracks token usage across multi-turn messages using `tiktoken` (cl100k_base).
When conversation history exceeds `SUMMARY_TRIGGER_TOKENS`, it compresses older turns
into a consolidated running summary and purges old messages via `RemoveMessage`.
"""

import logging
from typing import List, Dict, Any
import tiktoken
from langchain_core.messages import BaseMessage, RemoveMessage, HumanMessage

from agentic_rag.config import (
    SUMMARY_TRIGGER_TOKENS,
    KEEP_LAST_MESSAGES,
    get_llm,
    llm_retry,
    llm_tracker,
)
from agentic_rag.state import AgentState

logger = logging.getLogger("agentic_rag.memory")

# Initialize cl100k_base tokenizer
_tokenizer = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Returns the exact number of cl100k_base tokens in a string."""
    if not text:
        return 0
    try:
        return len(_tokenizer.encode(text))
    except Exception:
        return len(text.split())


def count_messages_tokens(messages: List[BaseMessage]) -> int:
    """Computes total token count across a list of LangChain messages."""
    total = 0
    for msg in messages:
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        total += count_tokens(content) + 4
    return total


def summarize_check_node(state: AgentState) -> Dict[str, Any]:
    """
    Monitors token volume of conversation history.
    If threshold is breached, compresses older turns into a running summary.
    """
    messages = state.get("messages", [])
    current_summary = state.get("summary", "") or ""

    try:
        total_tokens = count_messages_tokens(messages)
        logger.info(
            f"[summarize_check_node] Messages: {len(messages)} | Tokens: {total_tokens} "
            f"| Threshold: {SUMMARY_TRIGGER_TOKENS}"
        )

        if total_tokens <= SUMMARY_TRIGGER_TOKENS:
            return {"summary": current_summary}

        keep_last = KEEP_LAST_MESSAGES
        if len(messages) <= keep_last:
            # A few very long messages can fill the window on their own: keep only the newest one.
            keep_last = 1
        if len(messages) <= keep_last:
            return {"summary": current_summary}
        # If the kept messages alone are still over the limit, drop the oldest of them too.
        while keep_last > 1 and count_messages_tokens(messages[-keep_last:]) > SUMMARY_TRIGGER_TOKENS:
            keep_last -= 1

        messages_to_summarize = messages[:-keep_last]
        logger.info(
            f"[summarize_check_node] Triggering compression: summarizing {len(messages_to_summarize)} "
            f"older messages, keeping last {keep_last}."
        )

        dialogue_lines = []
        for msg in messages_to_summarize:
            role = "User" if msg.type == "human" else "Assistant"
            dialogue_lines.append(f"{role}: {msg.content}")
        dialogue_str = "\n".join(dialogue_lines)

        summary_prompt = (
            "You are a conversation summarizer for a Document Q&A assistant.\n"
            "Compress older conversation turns into a clear, concise summary in 2 to 4 sentences.\n"
            "Retain key user questions, entities mentioned, document topics, and important conclusions.\n\n"
            f"EXISTING SUMMARY:\n{current_summary if current_summary else 'None'}\n\n"
            f"NEW CONVERSATION TURNS TO INCORPORATE:\n{dialogue_str}\n\n"
            "OUTPUT: Provide an updated, consolidated summary in 2 to 4 sentences."
        )

        from agentic_rag.llm_gateway import gateway_invoke

        # Goes through the gateway: daily cap, per-query budget, cache, retries and provider fallback
        response = gateway_invoke(
            messages=[HumanMessage(content=summary_prompt)],
            model_type="fast",
            temperature=0.0,
            max_tokens=300,
            node_name="summarize_check_node",
        )
        new_summary = response.content.strip()

        remove_operations = [
            RemoveMessage(id=m.id) for m in messages_to_summarize if hasattr(m, "id") and m.id
        ]

        logger.info(
            f"[summarize_check_node] Compression complete: new summary length={len(new_summary)} chars, "
            f"pruned {len(remove_operations)} messages."
        )

        return {
            "summary": new_summary,
            "messages": remove_operations
        }
    except Exception as e:
        logger.error(f"[summarize_check_node] Error during context compression: {e}", exc_info=True)
        return {"summary": current_summary}
