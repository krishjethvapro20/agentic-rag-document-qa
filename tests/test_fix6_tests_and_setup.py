"""Test for Fix 6: Tests, scripts, .env.example, Python version, and consistent venv name."""

import re
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


class TestSetupAndTestsConsistency(unittest.TestCase):
    def test_scripts_presence(self):
        self.assertTrue((BASE_DIR / "reset_data.py").is_file(), "reset_data.py must stay")
        self.assertFalse((BASE_DIR / "run_all_tests.py").exists(), "run_all_tests.py must be removed")

    def test_env_example_has_groq_models(self):
        env_example = (BASE_DIR / ".env.example").read_text(encoding="utf-8")
        self.assertIn("GROQ_FAST_MODEL=", env_example)
        self.assertIn("GROQ_MAIN_MODEL=", env_example)

    def test_readme_python_version_and_consistent_venv_name(self):
        readme = (BASE_DIR / "README.md").read_text(encoding="utf-8")
        self.assertIn("Python 3.13", readme)
        self.assertIn("python -m venv .venv", readme)
        self.assertIn(r".\.venv\Scripts\Activate.ps1", readme)
        self.assertNotIn("python -m venv venv\n", readme)
        self.assertNotIn(r".\venv\Scripts\Activate.ps1", readme)

    def test_smoke_test_scenarios_match_readme(self):
        readme = (BASE_DIR / "docs" / "architecture.md").read_text(encoding="utf-8")
        smoke = (BASE_DIR / "tests" / "test_full_flow.py").read_text(encoding="utf-8")

        # Both README and test_full_flow.py should explicitly list the 4 scenarios
        for doc in (readme, smoke):
            self.assertIn("Simple Question", doc)
            self.assertIn("Multi-Part Question", doc)
            self.assertIn("Follow-Up Question", doc)
            self.assertIn("Unanswerable Question", doc)

        # Ensure sys.path works from repo root and scenario headers are 4
        scenario_numbers = re.findall(r'["\'](\d+)\.\s+(?:Simple|Multi-Part|Follow-Up|Unanswerable)', smoke)
        self.assertEqual(scenario_numbers, ["1", "2", "3", "4"])


if __name__ == "__main__":
    unittest.main()
