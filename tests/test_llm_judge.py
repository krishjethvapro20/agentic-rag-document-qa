"""Offline tests for eval/llm_judge.py.

Uses a fake invoke_fn. No LLM, no network. Mirrors tests/test_retrieval_metrics.py.
"""

import sys
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "eval"))

from llm_judge import (  # noqa: E402
    JUDGE_PROMPT_CORRECTNESS,
    JUDGE_PROMPT_FAITHFULNESS,
    judge_correctness,
    judge_faithfulness,
    make_gateway_invoke,
    parse_judge_output,
)


class _FakeInvoke:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def __call__(self, prompt: str) -> str:
        self.calls.append(prompt)
        if not self._responses:
            return ""
        return self._responses.pop(0)


class TestParseJudgeOutput(unittest.TestCase):
    def test_valid_pass_json(self):
        result = parse_judge_output('{"verdict": "pass", "reason": "supported by context"}')
        self.assertEqual(result, {"verdict": "pass", "reason": "supported by context"})

    def test_valid_fail_json(self):
        result = parse_judge_output('{"verdict": "fail", "reason": "claim not supported"}')
        self.assertEqual(result, {"verdict": "fail", "reason": "claim not supported"})

    def test_json_inside_code_fence(self):
        text = '```json\n{"verdict": "pass", "reason": "ok"}\n```'
        result = parse_judge_output(text)
        self.assertEqual(result, {"verdict": "pass", "reason": "ok"})

    def test_json_with_extra_text_around(self):
        text = 'Here is the result:\n{"verdict": "fail", "reason": "contradiction"}\nEnd.'
        result = parse_judge_output(text)
        self.assertEqual(result, {"verdict": "fail", "reason": "contradiction"})

    def test_garbage_output_gives_error(self):
        result = parse_judge_output("this is not json at all!!!")
        self.assertEqual(result["verdict"], "error")
        self.assertIn("this is not json", result["reason"])

    def test_empty_output_gives_error(self):
        result = parse_judge_output("")
        self.assertEqual(result["verdict"], "error")
        result2 = parse_judge_output("   ")
        self.assertEqual(result2["verdict"], "error")


class TestFaithfulnessPromptAndJudge(unittest.TestCase):
    def test_faithfulness_prompt_contains_context_and_answer(self):
        self.assertIn("{contexts}", JUDGE_PROMPT_FAITHFULNESS)
        self.assertIn("{answer}", JUDGE_PROMPT_FAITHFULNESS)

    def test_judge_faithfulness_calls_invoke_and_passes_prompt(self):
        fake = _FakeInvoke(['{"verdict": "pass", "reason": "all supported"}'])
        result = judge_faithfulness(
            "The leave is 15 days.",
            ["Employees get 15 days of leave."],
            fake,
        )
        self.assertEqual(result, {"verdict": "pass", "reason": "all supported"})
        self.assertEqual(len(fake.calls), 1)
        self.assertIn("Employees get 15 days of leave.", fake.calls[0])
        self.assertIn("The leave is 15 days.", fake.calls[0])

    def test_judge_faithfulness_garbage_gives_error(self):
        fake = _FakeInvoke(["not valid json"])
        result = judge_faithfulness("answer", ["ctx"], fake)
        self.assertEqual(result["verdict"], "error")

    def test_judge_faithfulness_invoke_raises_gives_error(self):
        def boom(prompt):
            raise RuntimeError("provider down")
        result = judge_faithfulness("answer", ["ctx"], boom)
        self.assertEqual(result["verdict"], "error")
        self.assertIn("provider down", result["reason"])
        self.assertIn("RuntimeError", result["reason"])

    def test_invoke_exception_class_message_truncated_and_logged(self):
        def boom(prompt):
            raise RuntimeError("x" * 200)
        with self.assertLogs("llm_judge", level="WARNING") as logs:
            result = judge_faithfulness("answer", ["ctx"], boom)
        self.assertEqual(result["verdict"], "error")
        self.assertEqual(result["reason"], "RuntimeError: " + "x" * 120)
        self.assertTrue(any("RuntimeError" in line for line in logs.output))

    def test_judge_faithfulness_empty_contexts(self):
        fake = _FakeInvoke(['{"verdict": "fail", "reason": "no context"}'])
        result = judge_faithfulness("answer", [], fake)
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("(no context provided)", fake.calls[0])


class TestCorrectnessPromptAndJudge(unittest.TestCase):
    def test_correctness_prompt_contains_all_expected_facts(self):
        self.assertIn("{question}", JUDGE_PROMPT_CORRECTNESS)
        self.assertIn("{expected_facts}", JUDGE_PROMPT_CORRECTNESS)
        self.assertIn("{answer}", JUDGE_PROMPT_CORRECTNESS)

    def test_judge_correctness_prompt_contains_each_fact(self):
        fake = _FakeInvoke(['{"verdict": "pass", "reason": "all facts present"}'])
        facts = ["15 days", "sick leave", "unpaid"]
        judge_correctness("How many days?", "You get 15 days.", facts, fake)
        for fact in facts:
            self.assertIn(fact, fake.calls[0])

    def test_judge_correctness_empty_expected_facts_skips_without_invoke(self):
        fake = _FakeInvoke([])
        result = judge_correctness("Q", "anything", [], fake)
        self.assertEqual(result, {"verdict": "skip", "reason": "no expected facts (refusal item); decided by code"})
        self.assertEqual(len(fake.calls), 0)

    def test_judge_correctness_garbage_gives_error(self):
        fake = _FakeInvoke(["garbage"])
        result = judge_correctness("Q", "answer", ["fact"], fake)
        self.assertEqual(result["verdict"], "error")

    def test_judge_correctness_invoke_raises_gives_error(self):
        def boom(prompt):
            raise ValueError("boom")
        result = judge_correctness("Q", "answer", ["fact"], boom)
        self.assertEqual(result["verdict"], "error")
        self.assertIn("boom", result["reason"])


class TestMakeGatewayInvoke(unittest.TestCase):
    def test_make_gateway_invoke_uses_fast_model(self):
        from unittest.mock import patch
        captured = {}

        def fake_gateway_invoke(messages, model_type="fast", temperature=0.0, max_tokens=400,
                                structured_output=None, node_name="unknown"):
            captured["model_type"] = model_type
            captured["node_name"] = node_name
            class R:
                content = '{"verdict": "pass", "reason": "ok"}'
            return R()

        with patch("llm_judge.gateway_invoke", side_effect=fake_gateway_invoke):
            invoke_fn = make_gateway_invoke(node_name="judge_node")
            result = invoke_fn("some prompt")

        self.assertEqual(captured["model_type"], "fast")
        self.assertEqual(captured["node_name"], "judge_node")
        self.assertEqual(result, '{"verdict": "pass", "reason": "ok"}')


if __name__ == "__main__":
    unittest.main()
