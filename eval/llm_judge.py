"""Offline LLM judge for answer evaluation (Phase 5c-2).

Pure logic: prompt building, JSON parsing, and invoke_fn wrapping.
No network calls here. The judge uses a DIFFERENT model than the answer
generator (generator uses model_type="main" -> gpt-oss-120b; the judge
uses model_type="fast" -> gpt-oss-20b) via make_gateway_invoke.
"""

import json
import logging
import re
from typing import Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

try:  # Real gateway for production runs.
    from agentic_rag.llm_gateway import gateway_invoke  # type: ignore[attr-defined]
except Exception:  # pragma: no cover - gateway unavailable offline
    gateway_invoke = None  # type: ignore[assignment]


JUDGE_PROMPT_FAITHFULNESS = (
    "You are a strict faithfulness judge. Answer with ONLY valid JSON, no extra text.\n"
    "TASK: Given retrieved context and a candidate answer, decide whether every "
    "claim in the answer is supported by the context. Do not use outside knowledge.\n\n"
    "CONTEXT:\n{contexts}\n\n"
    "ANSWER:\n{answer}\n\n"
    "OUTPUT FORMAT (strict JSON only):\n"
    '{{\"verdict\": \"pass\" or \"fail\", \"reason\": \"one short sentence\"}}\n'
)


JUDGE_PROMPT_CORRECTNESS = (
    "You are a strict correctness judge. Answer with ONLY valid JSON, no extra text.\n"
    "TASK: Given a question, the expected facts, and a candidate answer, decide "
    "whether the answer states all expected facts and states no contradicting value.\n\n"
    "QUESTION:\n{question}\n\n"
    "EXPECTED FACTS:\n{expected_facts}\n\n"
    "ANSWER:\n{answer}\n\n"
    "OUTPUT FORMAT (strict JSON only):\n"
    '{{\"verdict\": \"pass\" or \"fail\", \"reason\": \"one short sentence\"}}\n'
)


def _format_contexts(contexts: List[str]) -> str:
    if not contexts:
        return "(no context provided)"
    parts = []
    for i, c in enumerate(contexts, start=1):
        parts.append(f"[{i}] {c}")
    return "\n".join(parts)


def _format_expected_facts(expected_facts: List[str]) -> str:
    if not expected_facts:
        return "(none)"
    lines = "\n".join(f"- {f}" for f in expected_facts)
    return lines


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_JSON_OBJECT_RE = re.compile(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", re.DOTALL)


def parse_judge_output(text: str) -> Dict[str, str]:
    """Robustly parse judge output into {'verdict': ..., 'reason': ...}.

    Handles code fences, extra surrounding text, and garbage. Never raises.
    Returns verdict 'error' with the raw text kept in 'reason' when unparseable.
    """
    if not text or not isinstance(text, str):
        return {"verdict": "error", "reason": "empty or invalid judge output"}

    raw = text.strip()

    # Try fenced JSON block first.
    m = _JSON_FENCE_RE.search(raw)
    if m:
        candidate = m.group(1)
        parsed = _try_parse(candidate)
        if parsed is not None:
            return parsed

    # Try the whole stripped text.
    parsed = _try_parse(raw)
    if parsed is not None:
        return parsed

    # Fall back to the first JSON-like object found in the text.
    for m in _JSON_OBJECT_RE.finditer(raw):
        parsed = _try_parse(m.group(0))
        if parsed is not None:
            return parsed

    return {"verdict": "error", "reason": f"unparseable judge output: {raw}"}


def _try_parse(candidate: str) -> Optional[Dict[str, str]]:
    try:
        data = json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    verdict = data.get("verdict", "error")
    if verdict not in ("pass", "fail", "skip", "error"):
        verdict = "error"
    reason = str(data.get("reason", "") or "")
    return {"verdict": verdict, "reason": reason}


def _invoke_or_error(invoke_fn: Callable[[str], str], prompt: str) -> Dict[str, str]:
    try:
        output = invoke_fn(prompt)
    except Exception as exc:
        reason = f"{type(exc).__name__}: {str(exc)[:120]}"
        logger.warning("llm judge invoke failed: %s", reason)
        return {"verdict": "error", "reason": reason}
    return parse_judge_output(output)


def judge_faithfulness(
    answer: str,
    contexts: List[str],
    invoke_fn: Callable[[str], str],
) -> Dict[str, str]:
    """Judge whether every claim in the answer is supported by the context."""
    prompt = JUDGE_PROMPT_FAITHFULNESS.format(
        contexts=_format_contexts(contexts),
        answer=answer,
    )
    return _invoke_or_error(invoke_fn, prompt)


def judge_correctness(
    question: str,
    answer: str,
    expected_facts: List[str],
    invoke_fn: Callable[[str], str],
) -> Dict[str, str]:
    """Judge correctness against expected facts.

    Returns verdict 'skip' (without calling invoke_fn) when expected_facts is
    empty, because refusal items are decided by code later.
    """
    if not expected_facts:
        return {"verdict": "skip", "reason": "no expected facts (refusal item); decided by code"}
    prompt = JUDGE_PROMPT_CORRECTNESS.format(
        question=question,
        expected_facts=_format_expected_facts(expected_facts),
        answer=answer,
    )
    return _invoke_or_error(invoke_fn, prompt)


def make_gateway_invoke(node_name: str = "llm_judge") -> Callable[[str], str]:
    """Factory wrapping gateway_invoke for real runs.

    Uses model_type='fast' (gpt-oss-20b), a different model than the answer
    generator which uses model_type='main' (gpt-oss-120b).
    """

    def _invoke(prompt: str) -> str:
        if gateway_invoke is None:
            raise RuntimeError("agentic_rag.llm_gateway.gateway_invoke is unavailable")
        response = gateway_invoke(
            messages=[{"role": "human", "content": prompt}],
            model_type="fast",
            temperature=0.0,
            max_tokens=200,
            node_name=node_name,
        )
        return getattr(response, "content", str(response))

    return _invoke
