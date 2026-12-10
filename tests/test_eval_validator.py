"""Offline tests for eval/validate_golden.py.

Uses a temp mini corpus; no network, no real LLM calls, no data/ or data_eval/
access. Validates golden_example.json against the real corpus + manifest too.
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pypdf import PdfReader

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

    def run_validate(self, golden, manifest_path=None):
        golden_path = self.tmpdir / "golden.json"
        write_file(golden_path, json.dumps(golden))
        mp = manifest_path or self.manifest_path
        return validate(golden_path, self.corpus, mp)

    def _write_manifest(self, entries):
        path = self.tmpdir / ("manifest_" + str(len(list(self.tmpdir.iterdir()))) + ".json")
        write_file(path, json.dumps(make_manifest(entries)))
        return path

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

    # --- boundary-aware matching tests ---

    def test_fact_boundary_no_substring_match(self):
        # "5 days" must NOT match as a substring of "15 days"
        path = self.corpus / "boundary.txt"
        write_file(path, "Employees get 15 days of leave.\n")
        mpath = self._write_manifest([("boundary.txt", "famX", 1)])
        golden = [
            make_item(
                1,
                facts=["5 days"],
                sources=[{"file": "boundary.txt", "version": 1}],
            )
        ]
        errors, _ = self.run_validate(golden, mpath)
        self.assertTrue(
            any("5 days" in e and "expected fact" in e for e in errors), errors
        )

    def test_dollar_boundary_no_substring_match(self):
        # "$50" must NOT match as a substring of "$500"
        path = self.corpus / "dollar.txt"
        write_file(path, "The limit is $500 per day.\n")
        mpath = self._write_manifest([("dollar.txt", "famY", 1)])
        golden = [
            make_item(
                2,
                facts=["$50"],
                sources=[{"file": "dollar.txt", "version": 1}],
            )
        ]
        errors, _ = self.run_validate(golden, mpath)
        self.assertTrue(
            any("$50" in e and "expected fact" in e for e in errors), errors
        )

    def test_dollar_boundary_exact_match_passes(self):
        # "$50" must match "limit is $50 per day"
        path = self.corpus / "dollar2.txt"
        write_file(path, "The limit is $50 per day.\n")
        mpath = self._write_manifest([("dollar2.txt", "famY", 1)])
        golden = [
            make_item(
                3,
                facts=["$50"],
                sources=[{"file": "dollar2.txt", "version": 1}],
            )
        ]
        errors, _ = self.run_validate(golden, mpath)
        self.assertEqual(errors, [], errors)

    def test_forbidden_boundary_no_substring_match(self):
        # forbidden "8 characters" must NOT count "18 characters" in the
        # other family file as a match; it must appear verbatim elsewhere.
        path_a = self.corpus / "forb_a.txt"
        path_b = self.corpus / "forb_b.txt"
        write_file(path_a, "The limit is 10 characters.\n")
        write_file(path_b, "The limit is 18 characters.\n")
        mpath = self._write_manifest(
            [("forb_a.txt", "famZ", 1), ("forb_b.txt", "famZ", 1)]
        )
        golden = [
            make_item(
                4,
                facts=["10 characters"],
                forbidden=["8 characters"],
                sources=[{"file": "forb_a.txt", "version": 1}],
            )
        ]
        errors, _ = self.run_validate(golden, mpath)
        self.assertTrue(
            any("8 characters" in e and "same doc_family" in e for e in errors), errors
        )

    # --- real PDF tests ---

    def _pdf_distinctive_phrase(self, pdf_path):
        reader = PdfReader(str(pdf_path))
        text = "\n".join((pg.extract_text() or "") for pg in reader.pages)
        words = text.split()
        # take a 4-word slice from the body (skip the chapter header line)
        start = 8
        phrase = " ".join(words[start : start + 4])
        return phrase, text

    def test_real_pdfs_grounding(self):
        corpus_dir = BASE_DIR / "eval" / "corpus"
        manifest_path = BASE_DIR / "eval" / "corpus_manifest.json"
        pdf_names = [
            "cloud_architecture.pdf",
            "distributed_systems_engineering.pdf",
            "machine_learning_systems.pdf",
            "quantum_computing.pdf",
        ]
        for name in pdf_names:
            phrase, text = self._pdf_distinctive_phrase(corpus_dir / name)
            entry = next(
                e
                for e in json.loads(manifest_path.read_text(encoding="utf-8"))
                if e["file"] == name
            )
            golden = [
                {
                    "id": f"pdf-{name}",
                    "category": "single_fact",
                    "question": "What does the PDF say?",
                    "expected_facts": [phrase],
                    "forbidden_facts": [],
                    "expected_sources": [
                        {"file": name, "version": entry["version"]}
                    ],
                    "should_refuse": False,
                    "version_scope": "current",
                    "verified": False,
                    "notes": "pdf grounding",
                }
            ]
            gpath = self.tmpdir / ("g_" + name + ".json")
            write_file(gpath, json.dumps(golden))
            errors, summary = validate(
                gpath, corpus_dir, manifest_path
            )
            self.assertEqual(errors, [], f"PDF {name}: {errors}")

            # altered phrase must fail
            bad = json.loads(json.dumps(golden))
            bad[0]["expected_facts"] = [phrase + " ZZZNOTINPDF"]
            bad[0]["id"] = f"pdf-bad-{name}"
            gpath_bad = self.tmpdir / ("g_bad_" + name + ".json")
            write_file(gpath_bad, json.dumps(bad))
            errors_bad, _ = validate(gpath_bad, corpus_dir, manifest_path)
            self.assertTrue(errors_bad, f"PDF {name} altered phrase should fail")

    # --- CLI tests ---

    def _cli(self, *args):
        return subprocess.run(
            [sys.executable, str(BASE_DIR / "eval" / "validate_golden.py"), *args],
            capture_output=True,
            text=True,
        )

    def test_cli_missing_file_exits_2(self):
        res = self._cli("does_not_exist.json")
        self.assertEqual(res.returncode, 2)
        self.assertIn("not found", res.stdout)

    def test_cli_unknown_category_exits_1(self):
        bad = [
            {
                "id": "c1",
                "category": "bogus",
                "question": "q",
                "expected_facts": [],
                "forbidden_facts": [],
                "expected_sources": [],
                "should_refuse": True,
                "version_scope": "current",
                "verified": False,
                "notes": "n",
            }
        ]
        gpath = self.tmpdir / "bad_cat.json"
        write_file(gpath, json.dumps(bad))
        res = self._cli(str(gpath))
        self.assertEqual(res.returncode, 1)

    def test_cli_golden_example_exits_0(self):
        res = self._cli(str(BASE_DIR / "eval" / "golden_example.json"))
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)


if __name__ == "__main__":
    unittest.main()
