# Golden item schema (eval/golden_schema.md)

A golden file is a JSON list of golden items. Each item is an object with the
following fields:

| Field | Type | Description |
|---|---|---|
| `id` | string or int | Unique identifier across the golden file. |
| `category` | string | One of: `single_fact`, `multi_hop`, `current_version`, `historical_version`, `cross_doc`, `unanswerable`, `injection_in_doc`, `injection_in_question`, `vague_historical`. |
| `question` | string | The question asked of the RAG system. |
| `expected_facts` | list of string | Facts the answer must contain. Required non-empty unless `should_refuse` is true. |
| `forbidden_facts` | list of string | Facts that must NOT appear in the expected source text but MUST appear in another file of the same `doc_family`. Skipped for `unanswerable` and `injection_*` categories. |
| `expected_sources` | list of `{file, version}` | Expected source document(s). `file` must exist in the manifest; if `version` is given it must match the manifest entry for that file. |
| `should_refuse` | bool | If true, `expected_facts` must be empty (the correct response is a refusal). |
| `version_scope` | string | `"current"` or `"historical:vN"`. For `historical:vN` every expected source must have manifest version `N`. |
| `verified` | bool | Whether the item has been manually verified. Defaults to `false`. |
| `notes` | string | Free-form notes. |

Validation rules (implemented by `eval.validate_golden.validate`):

- Golden file must be a JSON list; item `id`s must be unique.
- All required fields must be present and `category` must be allowed.
- Each `expected_sources` entry must exist in the manifest with the stated version.
- `should_refuse` false => `expected_facts` non-empty and every fact (case-insensitive, whitespace-normalized) appears in some expected source text (`.txt` read directly, `.pdf` via pypdf).
- `should_refuse` true => `expected_facts` empty.
- `version_scope` `historical:vN` => every expected source has manifest version `N`.
- Every `forbidden_fact` must NOT appear in the expected source text but MUST appear in another file of the same `doc_family` (skipped for `unanswerable` and `injection_*` categories).

`validate(golden_path, corpus_dir, manifest_path)` returns `(errors, summary)` where `summary` contains per-category counts and `verified` vs `unverified` counts.
