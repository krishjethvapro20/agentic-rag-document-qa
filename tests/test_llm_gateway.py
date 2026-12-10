"""Offline tests for the LLM gateway stability layer (Phase 1).

Uses FakeLLM and custom fake providers only. No network calls are made.
Covers: cache hit with 0 provider calls, budget breach, and 429 fallback.
"""

import os
import tempfile
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage

from agentic_rag.llm_gateway import (
    AllProvidersExhausted,
    LLMGateway,
    LLMCache,
    CallBudget,
    BudgetExceeded,
    LLMProvider,
    FakeLLM,
    llm_tracker,
)
from agentic_rag.state import PlannerOutput


class _FakeRateLimitError(Exception):
    """Simulates a provider HTTP 429 with a retry-after header."""

    def __init__(self, message="rate limited", retry_after="0"):
        super().__init__(message)
        self.status_code = 429
        self.response = _FakeResponse(429, {"retry-after": retry_after})


class _FakeResponse:
    def __init__(self, status_code, headers):
        self.status_code = status_code
        self.headers = headers


class _FailingProvider(LLMProvider):
    """Provider that always raises HTTP 429."""

    def __init__(self, name="groq"):
        self._name = name
        self.calls = 0

    @property
    def name(self):
        return self._name

    def invoke(self, messages, model, temperature, max_tokens, structured_output=None):
        self.calls += 1
        raise _FakeRateLimitError()

    def supports_structured_output(self):
        return True


class _AnsweringProvider(LLMProvider):
    """Provider that answers successfully."""

    def __init__(self, name="gemini"):
        self._name = name
        self.calls = 0

    @property
    def name(self):
        return self._name

    def invoke(self, messages, model, temperature, max_tokens, structured_output=None):
        self.calls += 1
        return AIMessage(content=f"Answer from {self._name}")

    def supports_structured_output(self):
        return True


def _make_gateway(tmpdir, max_calls=8, fake_llm=None):
    cache = LLMCache(os.path.join(tmpdir, "llm_cache.sqlite"))
    budget = CallBudget(max_calls=max_calls, max_provider_attempts=6)
    return LLMGateway(cache=cache, budget=budget, fake_llm=fake_llm)


class TestGatewayCacheHit(unittest.TestCase):
    """(a) Second identical call is a cache hit with 0 provider calls."""

    def setUp(self):
        os.environ["BASELINE_MODE"] = "false"
        os.environ["LLM_CACHE"] = "true"
        os.environ["LLM_CACHE_BYPASS"] = "false"
        os.environ["LLM_FALLBACK"] = "fake"
        self.tmpdir = tempfile.mkdtemp()
        self.fake = FakeLLM()
        self.gateway = _make_gateway(self.tmpdir, fake_llm=self.fake)
        self.messages = [{"role": "human", "content": "What is the capital of France?"}]
        llm_tracker.reset()

    def test_second_identical_call_is_cache_hit_with_zero_provider_calls(self):
        # First call: cache miss -> provider invoked once.
        r1 = self.gateway.invoke(
            self.messages, model_type="fast", structured_output=PlannerOutput, node_name="planner"
        )
        self.assertIsInstance(r1, PlannerOutput)
        calls_after_first = len(self.fake.get_call_log())
        self.assertEqual(calls_after_first, 1)

        # Second identical call: cache hit -> no new provider calls.
        r2 = self.gateway.invoke(
            self.messages, model_type="fast", structured_output=PlannerOutput, node_name="planner"
        )
        self.assertEqual(len(self.fake.get_call_log()), calls_after_first, "Provider must not be re-invoked on cache hit")
        self.assertIsInstance(r2, PlannerOutput)

        # One call per gateway invocation, cache hit reported separately.
        stats = self.gateway.get_stats()
        self.assertEqual(stats["logical_calls"], 2)
        self.assertEqual(stats["cache_hits"], 1)


class TestGatewayBudget(unittest.TestCase):
    """(b) BudgetExceeded raised after MAX_CALLS_PER_QUERY; generate_node degrades gracefully."""

    def setUp(self):
        os.environ["BASELINE_MODE"] = "false"
        os.environ["LLM_CACHE_BYPASS"] = "true"  # keep budget test independent of cache
        self.tmpdir = tempfile.mkdtemp()
        llm_tracker.reset()

    def test_budget_exceeded_raised_after_max_calls(self):
        gateway = _make_gateway(self.tmpdir, max_calls=2)
        fake = FakeLLM()
        gateway._providers["fake"] = fake
        gateway.fake_llm = fake
        messages = [{"role": "human", "content": "x"}]

        gateway.invoke(messages, structured_output=PlannerOutput, node_name="n1")
        gateway.invoke(messages, structured_output=PlannerOutput, node_name="n2")
        with self.assertRaises(BudgetExceeded):
            gateway.invoke(messages, structured_output=PlannerOutput, node_name="n3")

    def test_generate_node_graceful_message_when_budget_exceeded(self):
        from agentic_rag.nodes import generate_node

        def boom(*args, **kwargs):
            raise BudgetExceeded("Exceeded MAX_CALLS_PER_QUERY=2")

        state = {
            "query": "What is X?",
            "sub_query_results": [{"sub_query_id": "sq_0", "sub_query": "What is X?", "sufficient": True}],
            "retrieval_results": [
                {
                    "sub_query_id": "sq_0",
                    "sub_query": "What is X?",
                    "attempt": 0,
                    "parents": [
                        {
                            "parent_id": "p1",
                            "source": "doc.pdf",
                            "page": 1,
                            "text": "some facts about X",
                            "is_relevant": True,
                        }
                    ],
                }
            ],
        }

        with patch("agentic_rag.nodes.gateway_invoke", side_effect=boom):
            out = generate_node(state)

        ans = out["messages"][0].content
        self.assertIsInstance(ans, str)
        self.assertGreater(len(ans), 0, "generate_node must return a graceful message, not crash")
        self.assertNotIn("Traceback", ans)


class TestGateway429Fallback(unittest.TestCase):
    """(c) First provider raises 429, second provider answers, log names the answerer."""

    def setUp(self):
        os.environ["BASELINE_MODE"] = "false"
        os.environ["LLM_CACHE_BYPASS"] = "true"
        os.environ["LLM_FALLBACK"] = "groq,gemini"
        self.tmpdir = tempfile.mkdtemp()
        llm_tracker.reset()

    def test_429_first_provider_second_provider_answers(self):
        groq = _FailingProvider("groq")
        gemini = _AnsweringProvider("gemini")
        gateway = _make_gateway(self.tmpdir)
        gateway._providers["groq"] = groq
        gateway._providers["gemini"] = gemini

        messages = [{"role": "human", "content": "Explain quantum entanglement."}]
        with self.assertLogs("agentic_rag.llm_gateway", level="INFO") as logs:
            response = gateway.invoke(messages, node_name="test_node")

        self.assertIsInstance(response, AIMessage)
        self.assertEqual(response.content, "Answer from gemini")
        self.assertEqual(gemini.calls, 1, "Second provider must answer once")
        self.assertEqual(groq.calls, 3, "First provider must be retried up to 3 times on 429")

        joined = "\n".join(logs.output)
        self.assertIn("provider=gemini answered", joined, "Log must name the provider that answered")
        self.assertIn("provider=groq error", joined, "Log must record the first provider's 429")


class TestProviderAttemptsPerLogicalCall(unittest.TestCase):
    """Provider-attempt budget resets per logical call, not cumulative."""

    def setUp(self):
        os.environ["BASELINE_MODE"] = "false"
        os.environ["LLM_CACHE_BYPASS"] = "true"
        os.environ["LLM_FALLBACK"] = "groq,gemini"
        self.tmpdir = tempfile.mkdtemp()
        llm_tracker.reset()

    def _gateway_with(self, groq, gemini):
        gateway = _make_gateway(self.tmpdir, max_calls=20)
        gateway._providers["groq"] = groq
        gateway._providers["gemini"] = gemini
        return gateway

    def test_ten_sequential_successful_calls_all_succeed(self):
        groq = _AnsweringProvider("groq")
        gemini = _AnsweringProvider("gemini")
        gateway = self._gateway_with(groq, gemini)
        for i in range(10):
            response = gateway.invoke(
                [{"role": "human", "content": f"unique-{i}"}], node_name="llm_judge"
            )
            self.assertEqual(response.content, "Answer from groq")
        self.assertEqual(groq.calls, 10)
        self.assertEqual(gemini.calls, 0)

    def test_failed_call_does_not_poison_next_call(self):
        groq = _FailingProvider("groq")
        gemini = _FailingProvider("gemini")
        gateway = self._gateway_with(groq, gemini)
        with self.assertRaises(AllProvidersExhausted):
            gateway.invoke([{"role": "human", "content": "unique-fail"}], node_name="llm_judge")
        self.assertEqual(groq.calls, 3)
        self.assertEqual(gemini.calls, 3)

        gateway._providers["groq"] = _AnsweringProvider("groq")
        response = gateway.invoke(
            [{"role": "human", "content": "unique-next"}], node_name="llm_judge"
        )
        self.assertEqual(response.content, "Answer from groq")

    def test_call_at_attempt_limit_still_falls_back(self):
        groq = _AnsweringProvider("groq")
        gateway = self._gateway_with(groq, _AnsweringProvider("gemini"))
        for i in range(6):
            gateway.invoke(
                [{"role": "human", "content": f"prime-{i}"}], node_name="llm_judge"
            )

        failing = _FailingProvider("groq")
        answering = _AnsweringProvider("gemini")
        gateway._providers["groq"] = failing
        gateway._providers["gemini"] = answering
        response = gateway.invoke(
            [{"role": "human", "content": "unique-fallback"}], node_name="llm_judge"
        )
        self.assertEqual(response.content, "Answer from gemini")
        self.assertEqual(failing.calls, 3)
        self.assertEqual(answering.calls, 1)


if __name__ == "__main__":
    unittest.main()
