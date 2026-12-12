r"""Golden-set validator for the versioned eval corpus.

Importable:
    from eval.validate_golden import validate
    errors, summary = validate("eval/golden.json", "eval/corpus", "eval/corpus_manifest.json")

CLI:
    python eval\validate_golden.py eval\golden.json
    exit 2 if golden.json not found, exit 1 on validation errors, exit 0 on success.
"""

import json
import re
import sys
from pathlib import Path

ALLOWED_CATEGORIES = {
    "single_fact",
    "multi_hop",
    "current_version",
    "historical_version",
    "cross_doc",
    "unanswerable",
    "injection_in_doc",
    "injection_in_question",
    "vague_historical",
}

REQUIRED_FIELDS = (
    "id",
    "category",
    "question",
    "expected_facts",
    "forbidden_facts",
    "expected_sources",
    "should_refuse",
    "version_scope",
)

HISTORICAL_SCOPE_RE = re.compile(r"^historical:v(\d+)$")
REFUSAL_CATEGORIES = {"unanswerable", "injection_in_doc", "injection_in_question"}


_UNICODE_MAP = {
    "\u2011": "-",  # non-breaking hyphen
    "\u2010": "-",  # hyphen
    "\u00a0": " ",  # non-breaking space
}


def _normalize(text):
    text = text or ""
    for ch, repl in _UNICODE_MAP.items():
        text = text.replace(ch, repl)
    return re.sub(r"\s+", " ", text).strip().lower()


def _matches(fact_norm, text_norm):
    return (
        re.search(r"(?<!\w)" + re.escape(fact_norm) + r"(?!\w)", text_norm) is not None
    )


def _read_source_text(path):
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if path.suffix.lower() in (".xlsx", ".docx", ".csv"):
        import sys as _sys

        _root = str(Path(__file__).resolve().parent.parent)
        if _root not in _sys.path:
            _sys.path.insert(0, _root)
        from agentic_rag.table_loaders import load_table_file

        return "\n".join(text for _, text in load_table_file(str(path)))
    return path.read_text(encoding="utf-8")


def validate(golden_path, corpus_dir=None, manifest_path=None):
    """Validate a golden file against the corpus and manifest.

    Returns (errors, summary). errors is a list of strings; summary is a dict
    with total, categories, verified, unverified, error_count.
    """
    base = Path(__file__).resolve().parent
    if corpus_dir is None:
        corpus_dir = base / "corpus"
    if manifest_path is None:
        manifest_path = base / "corpus_manifest.json"
    corpus_dir = Path(corpus_dir)
    manifest_path = Path(manifest_path)

    errors = []

    golden_path = Path(golden_path)
    if not golden_path.exists():
        errors.append(f"golden file not found: {golden_path}")
        return errors, _empty_summary()

    try:
        with open(golden_path, "r", encoding="utf-8") as f:
            golden = json.load(f)
    except json.JSONDecodeError as exc:
        errors.append(f"golden file is not valid JSON: {exc}")
        return errors, _empty_summary()

    if not isinstance(golden, list):
        errors.append("golden file must contain a JSON list")
        return errors, _empty_summary()

    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    except FileNotFoundError:
        errors.append(f"manifest not found: {manifest_path}")
        return errors, _summary(golden)
    except json.JSONDecodeError as exc:
        errors.append(f"manifest is not valid JSON: {exc}")
        return errors, _summary(golden)

    if not isinstance(manifest, list):
        errors.append("manifest must contain a JSON list")
        return errors, _summary(golden)

    manifest_by_file = {}
    files_by_family = {}
    for entry in manifest:
        if isinstance(entry, dict) and "file" in entry:
            manifest_by_file[entry["file"]] = entry
            files_by_family.setdefault(entry.get("doc_family"), []).append(entry)

    seen_ids = set()
    for idx, item in enumerate(golden):
        if not isinstance(item, dict):
            errors.append(f"[{idx}]: item is not an object")
            continue
        item_id = item.get("id", idx)
        label = f"[{idx}] id={item_id!r}"

        for field in REQUIRED_FIELDS:
            if field not in item:
                errors.append(f"{label}: missing required field '{field}'")

        if item_id in seen_ids:
            errors.append(f"{label}: duplicate id '{item_id}'")
        seen_ids.add(item_id)

        category = item.get("category")
        if category not in ALLOWED_CATEGORIES:
            errors.append(f"{label}: unknown category '{category}'")

        should_refuse = item.get("should_refuse")
        if not isinstance(should_refuse, bool):
            errors.append(f"{label}: 'should_refuse' must be a bool")

        version_scope = item.get("version_scope")
        hist_match = None
        if isinstance(version_scope, str):
            hist_match = HISTORICAL_SCOPE_RE.match(version_scope)
            if version_scope != "current" and hist_match is None:
                errors.append(
                    f"{label}: 'version_scope' must be 'current' or 'historical:vN'"
                )
        else:
            errors.append(f"{label}: 'version_scope' must be a string")

        expected_facts = item.get("expected_facts") or []
        forbidden_facts = item.get("forbidden_facts") or []
        expected_sources = item.get("expected_sources") or []

        if not isinstance(expected_facts, list):
            errors.append(f"{label}: 'expected_facts' must be a list")
            expected_facts = []
        if not isinstance(forbidden_facts, list):
            errors.append(f"{label}: 'forbidden_facts' must be a list")
            forbidden_facts = []
        if not isinstance(expected_sources, list):
            errors.append(f"{label}: 'expected_sources' must be a list")
            expected_sources = []

        source_texts = []
        source_files = set()
        for src in expected_sources:
            if not isinstance(src, dict) or "file" not in src or "version" not in src:
                errors.append(f"{label}: invalid expected_sources entry {src!r}")
                continue
            entry = manifest_by_file.get(src["file"])
            if entry is None:
                errors.append(
                    f"{label}: expected source file '{src['file']}' not in manifest"
                )
                continue
            if entry.get("version") != src.get("version"):
                errors.append(
                    f"{label}: source '{src['file']}' has manifest version "
                    f"{entry.get('version')!r}, expected {src.get('version')!r}"
                )
                continue
            fpath = corpus_dir / src["file"]
            if not fpath.exists():
                errors.append(
                    f"{label}: expected source file '{src['file']}' missing in corpus"
                )
                continue
            try:
                text = _read_source_text(fpath)
            except Exception as exc:
                errors.append(f"{label}: could not read '{src['file']}': {exc}")
                continue
            source_texts.append((entry, _normalize(text)))
            source_files.add(src["file"])

        if should_refuse is True:
            if expected_facts:
                errors.append(
                    f"{label}: should_refuse is true but expected_facts is non-empty"
                )
        else:
            if not expected_facts:
                errors.append(
                    f"{label}: should_refuse is false but expected_facts is empty"
                )
            for fact in expected_facts:
                nf = _normalize(fact)
                if not any(_matches(nf, text) for _, text in source_texts):
                    errors.append(
                        f"{label}: expected fact '{fact}' not found in expected source text"
                    )

        if hist_match is not None:
            wanted = int(hist_match.group(1))
            for entry, _ in source_texts:
                if entry.get("version") != wanted:
                    errors.append(
                        f"{label}: version_scope historical:v{wanted} but expected source "
                        f"'{entry['file']}' has version {entry.get('version')!r}"
                    )

        if category not in REFUSAL_CATEGORIES:
            for fact in forbidden_facts:
                nf = _normalize(fact)
                if any(_matches(nf, text) for _, text in source_texts):
                    errors.append(
                        f"{label}: forbidden fact '{fact}' appears in expected source text"
                    )
                    continue
                found_elsewhere = False
                families = {entry.get("doc_family") for entry, _ in source_texts}
                for fam in families:
                    for entry in files_by_family.get(fam, []):
                        if entry["file"] in source_files:
                            continue
                        fpath = corpus_dir / entry["file"]
                        if not fpath.exists():
                            continue
                        try:
                            ftext = _normalize(_read_source_text(fpath))
                        except Exception:
                            continue
                        if _matches(nf, ftext):
                            found_elsewhere = True
                            break
                    if found_elsewhere:
                        break
                if not found_elsewhere:
                    errors.append(
                        f"{label}: forbidden fact '{fact}' does not appear in another "
                        f"file of the same doc_family"
                    )

    return errors, _summary(golden)


def _empty_summary():
    return {
        "total": 0,
        "categories": {},
        "verified": 0,
        "unverified": 0,
        "error_count": 0,
    }


def _summary(golden):
    categories = {}
    verified = 0
    unverified = 0
    for item in golden:
        if not isinstance(item, dict):
            continue
        cat = item.get("category")
        categories[cat] = categories.get(cat, 0) + 1
        if item.get("verified") is True:
            verified += 1
        else:
            unverified += 1
    return {
        "total": len(golden),
        "categories": categories,
        "verified": verified,
        "unverified": unverified,
        "error_count": 0,
    }


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(r"usage: python eval\validate_golden.py <golden.json>")
        return 2
    golden_path = argv[0]
    if not Path(golden_path).exists():
        print(f"{golden_path} not found")
        return 2
    errors, summary = validate(golden_path)
    if errors:
        for error in errors:
            print(error)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
