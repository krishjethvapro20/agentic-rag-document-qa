"""Offline tests for eval/validate_golden.py.

Uses a temp mini corpus; no network, no real LLM calls, no data/ or data_eval/
access. Validates golden_example.json against the real corpus + manifest too.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "eval"))

from validate_golden import validate  # noqa: E402


def write_file(path, text):
    path.write_text(text, encoding="utf-8")


def make_manifest(entries):
    manifest = []
    for file, family, version in entries:
        manifest.append(
            {
                "file": file,
                "doc_family": family,
                "version": version,
                "kind": "txt",
                "role": "versioned",
            }
        )
    return manifest


def make_item(
    item_id,
    category="single_fact",
    facts=None,
    forbidden=None,
    sources=None,
    refuse=False,
    scope="current",
    verified=False,
):
    return {
        "id": item_id,
        "category": category,
        "question": "Why?",
        "expected_facts": facts or [],
        "forbidden_facts": forbidden or [],
        "expected_sources": sources or [],
        "should_refuse": refuse,
        "version_scope": scope,
        "verified": verified,
        "notes": "test note",
    }


class TestEvalValidator(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="eval_validator_"))
        self.corpus = self.tmpdir / "corpus"
        self.corpus.mkdir()
        self.famA_v1 = self.corpus / "famA_v1.txt"
        self.famA_v2 = self.corpus / "famA_v2.txt"
        self.famB_v1 = self.corpus / "famB_v1.txt"
        write_file(
            self.famA_v1,
            "FamA Policy v1\nEffective Date: 2025-01-01\n\n"
            "1. Rule\nThe limit is 100 dollars.\nThe unchanged rule is active.\n",
        )
        write_file(
            self.famA_v2,
            "FamA Policy v2\nEffective Date: 2026-01-01\n\n"
            "1. Rule\nThe limit is 200 dollars.\nThe unchanged rule is active.\n",
        )
        write_file(
            self.famB_v1,
            "FamB Policy v1\nEffective Date: 2025-01-01\n\n"
            "1. Rule\nThe secret is alpha.\n",
        )
        self.manifest_path = self.tmpdir / "manifest.json"
        write_file(
            self.manifest_path,
            json.dumps(
                make_manifest(
                    [
                        ("famA_v1.txt", "famA", 1),
                        ("famA_v2.txt", "famA", 2),
                        ("famB_v1.txt", "famB", 1),
                    ]
                )
            ),
        )

    def run_validate(self, golden):
        golden_path = self.tmpdir / "golden.json"
        write_file(golden_path, json.dumps(golden))
        return validate(golden_path, self.corpus, self.manifest_path)

    def test_valid_golden_passes(self):
        golden = [
            make_item(
                1,
                facts=["100 dollars"],
                forbidden=["200 dollars"],
                sources=[{"file": "famA_v1.txt", "version": 1}],
                scope="historical:v1",
            )
        ]
        errors, summary = self.run_validate(golden)
        self.assertEqual(errors, [], errors)
        self.assertEqual(summary["total"], 1)
        self.assertEqual(summary["categories"], {"single_fact": 1})
        self.assertEqual(summary["verified"], 0)
        self.assertEqual(summary["unverified"], 1)

    def test_missing_fact_reports_id(self):
        golden = [
            make_item(
                42,
                facts=["999 dollars"],
                sources=[{"file": "famA_v1.txt", "version": 1}],
            )
        ]
        errors, _ = self.run_validate(golden)
        self.assertTrue(
            any("42" in e and "expected fact" in e for e in errors), errors
        )

    def test_forbidden_fact_absent_from_other_versions(self):
        golden = [
            make_item(
                7,
                facts=["100 dollars"],
                forbidden=["777 dollars"],
                sources=[{"file": "famA_v1.txt", "version": 1}],
                scope="historical:v1",
            )
        ]
        errors, _ = self.run_validate(golden)
        self.assertTrue(
            any("777 dollars" in e and "same doc_family" in e for e in errors), errors
        )

    def test_historical_scope_with_wrong_source_version(self):
        golden = [
            make_item(
                9,
                facts=["200 dollars"],
                forbidden=[],
                sources=[{"file": "famA_v2.txt", "version": 2}],
                scope="historical:v1",
            )
        ]
        errors, _ = self.run_validate(golden)
        self.assertTrue(
            any("historical:v1" in e and "version" in e for e in errors), errors
        )

    def test_duplicate_id(self):
        item = make_item(
            5,
            facts=["100 dollars"],
            sources=[{"file": "famA_v1.txt", "version": 1}],
        )
        golden = [item, dict(item)]
        errors, _ = self.run_validate(golden)
        self.assertTrue(any("duplicate" in e for e in errors), errors)

    def test_unknown_category(self):
        golden = [
            make_item(3, category="bogus", facts=["100 dollars"],
                      sources=[{"file": "famA_v1.txt", "version": 1}])
        ]
        errors, _ = self.run_validate(golden)
        self.assertTrue(any("unknown category" in e for e in errors), errors)

    def test_should_refuse_true_with_facts(self):
        golden = [
            make_item(
                8,
                facts=["100 dollars"],
                sources=[{"file": "famA_v1.txt", "version": 1}],
                refuse=True,
            )
        ]
        errors, _ = self.run_validate(golden)
        self.assertTrue(
            any("non-empty" in e for e in errors), errors
        )

    def test_real_golden_example_validates(self):
        golden_path = BASE_DIR / "eval" / "golden_example.json"
        corpus_dir = BASE_DIR / "eval" / "corpus"
        manifest_path = BASE_DIR / "eval" / "corpus_manifest.json"
        errors, summary = validate(golden_path, corpus_dir, manifest_path)
        self.assertEqual(errors, [], errors)
        self.assertEqual(summary["total"], 3)
        self.assertEqual(
            summary["categories"],
            {"current_version": 1, "historical_version": 1, "unanswerable": 1},
        )

    def test_manifest_matches_corpus(self):
        corpus_dir = BASE_DIR / "eval" / "corpus"
        manifest_path = BASE_DIR / "eval" / "corpus_manifest.json"
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        manifest_files = {entry["file"] for entry in manifest}
        # every manifest file exists in the corpus
        for entry in manifest:
            self.assertTrue(
                (corpus_dir / entry["file"]).exists(),
                f"manifest file missing: {entry['file']}",
            )
        # every file in the corpus is listed in the manifest
        corpus_files = {p.name for p in corpus_dir.iterdir() if p.is_file()}
        self.assertEqual(corpus_files, manifest_files)


if __name__ == "__main__":
    unittest.main()
