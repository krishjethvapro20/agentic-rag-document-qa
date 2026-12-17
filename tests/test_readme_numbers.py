import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import readme_numbers  # noqa: E402


def test_readme_table_matches_the_saved_results():
    text = readme_numbers.README.read_text(encoding="utf-8")
    assert readme_numbers.apply_block(text, readme_numbers.build_block()) == text


def test_table_has_the_main_rows():
    block = readme_numbers.build_block()
    for key in ("LLM judge correctness", "Hold-out", "Latency p50 / p95", "Routing (dev)", "Routing (hold-out)"):
        assert key in block


def test_block_is_wrapped_in_the_markers():
    block = readme_numbers.build_block()
    assert block.startswith(readme_numbers.START)
    assert block.endswith(readme_numbers.END)
