> **Historical snapshot.** This is the original design plan for document versioning, kept as a design record. The code is the source of truth; some details may have changed.

# Document Versioning Plan for Agentic RAG

> **Goal:** Make the Agentic RAG system version-aware so that outdated document versions never silently produce answers, while keeping historical versions auditable and retrievable when explicitly requested.

---

## 1. Today's Behavior (Current Codebase)

1. **Document Identification (`agentic_rag/ingestion.py` & `agentic_rag/stores.py`):**
   - `compute_doc_id(file_bytes)` computes a SHA-256 hash of the raw file bytes (`doc_id`).
   - `is_doc_indexed(doc_id)` checks SQLite `parents` (`SELECT 1 FROM parents WHERE doc_id = ? LIMIT 1`).
   - Only 5 columns exist in `parents`: `parent_id`, `doc_id`, `source` (filename), `page`, `text`.
   - Qdrant `child_chunks` points store payload fields: `child_id`, `parent_id`, `doc_id`, `source`, `page`, `text`.
2. **Uploading a Changed File with the Same Name (or a New Version Filename):**
   - Because `doc_id` is a content hash, any byte-level change produces a **brand-new `doc_id`**.
   - `index_document()` sees the new `doc_id` is not in `parents`, indexes all new parent/child chunks alongside the old ones, and **never marks old versions as outdated**.
   - Both `v1` and `v2` coexist with equal priority in Qdrant; `retrieve_parents()` searches without any status filter and can silently return stale facts.
3. **Delete / Replace in the UI (`agentic_rag/app.py`):**
   - **Not possible.** The UI only supports uploading/indexing (`handle_file_upload`) and resetting the chat (`reset_chat_session`). `stores.py` has no `delete_document()` or status-update functions.

---

## 2. Proposed Simple Design (Amended)

### A. Normalized SQLite `documents` Table & Qdrant Payload Mirror
- **SQLite:** Create a normalized `documents` table as the **only** SQLite table storing version metadata. **Do NOT add columns to `parents`**; join `parents` and `documents` on `doc_id`:
  - `doc_id` (`TEXT PRIMARY KEY`): Existing SHA-256 hash of file bytes.
  - `source` (`TEXT NOT NULL`): Original filename.
  - `doc_family` (`TEXT NOT NULL`): Normalized filename stem without version/date tokens (e.g. `leave_policy`).
  - `version` (`INTEGER NOT NULL`): Monotonic version number (`1`, `2`, `3`, ...).
  - `effective_date` (`TEXT` nullable): Optional `YYYY-MM-DD` date parsed from filename.
  - `status` (`TEXT NOT NULL`): `"current"` or `"superseded"`.
  - `uploaded_at` (`TEXT NOT NULL`): ISO-8601 UTC timestamp.
  - **Uniqueness constraint:** `UNIQUE(doc_family, version)` in SQLite.
- **Qdrant Payload:** Mirror `doc_family`, `version`, and `status` onto every Qdrant child chunk payload so Qdrant filters natively at search time. Tests must verify SQLite `documents` and Qdrant payloads stay in sync.

### B. Detecting `doc_family`, `version`, and `effective_date` from Filename
`parse_version_metadata(filename: str, existing_max_version: int = 0)` in `agentic_rag/ingestion.py`:
1. Strip extension and normalize separators/casing for `doc_family` (e.g. lowercase, collapse spaces/hyphens/underscores).
2. Extract optional `effective_date` (`YYYY-MM-DD` or `YYYY_MM_DD`) from the stem for metadata only. **Date-only filenames are NOT auto-superseded.**
3. Extract explicit version tokens using word/separator-bounded regexes so unrelated words (`review_notes.pdf`, `preview.pdf`) are **never** parsed as versions:
   - Explicit tokens: `v<N>`, `rev<N>`, `version[_ -]?<N>` (e.g., `leave_policy_v1.txt` -> `v1`, `handbook_2026-01-15_v3.pdf` -> `v3`, `spec_rev3.txt` -> `v3`, `guide_version_4.pdf` -> `v4`).
   - Strip the matched version token (and date token) when forming `doc_family`.
4. **Upload-order fallback:** If no explicit version token is present:
   - Re-uploading the exact same filename with different content (or an untokened file matching an existing `doc_family` with no explicit `vN`) assigns `version = existing_max_version + 1` (`1` if brand new).
   - Auto-superseding happens **only** for an explicit `vN` token in the same `doc_family`, or a re-upload of the **exact same filename** with different content. Date-only filenames with different dates (e.g. `report_2025-01-01.pdf` vs `report_2026-01-01.pdf`) keep distinct families or do not auto-supersede.

### C. Ingestion Behavior, Uniqueness & Out-of-Order Uploads
In `index_document(file_path)` (when `VERSIONING_ENABLED=true`):
1. Compute `doc_id`. If `is_doc_indexed(doc_id)` is `True`, skip as today.
2. Parse `doc_family`, `version`, `effective_date`.
3. **Unique `(doc_family, version)` guard:** If `(doc_family, version)` already exists in `documents` with a different `doc_id`, **reject the upload** with a clear error message asking the user to rename the file (e.g. bump version) or delete the existing version first.
4. **Higher version is always `"current"`:**
   - If `version > existing_max_version` (or `existing_max_version == 0`): mark older versions in that `doc_family` as `status = "superseded"` in both SQLite and Qdrant (`never` delete them), and insert the new document with `status = "current"`.
   - **Out-of-order upload:** If a lower `version` is uploaded after a higher version is already `"current"`, store the newly uploaded lower version with `status = "superseded"` and return a UI notice explaining that a newer version is already current.

### D. Retrieval & Historical Queries (Regex Only)
1. **`VERSIONING_ENABLED` env flag (default `true`):** When `false`, disable status filtering, auto-superseding, and the conflict resolver so the "before" evaluation baseline can be reproduced cleanly.
2. **Default filtering:** When `VERSIONING_ENABLED=true`, `retrieve_parents(query, top_k=CHILD_TOP_K, include_superseded=False)` filters Qdrant with `status == "current"`.
3. **Historical query detection (regex only, no planner field):** Use word-boundary regexes (e.g. `\b(v\d+|version\s+\d+|previous\s+version|older\s+version|superseded|outdated|prior\s+policy)\b`) so words like `"threshold"` never trigger a false match. When matched, set `include_superseded = True` so older versions can be retrieved.

### E. Conflict Check & Citation Normalization (`nodes.py`)
1. **Version conflict resolver:** Runs **only** when `VERSIONING_ENABLED=true` and `include_superseded` is `False` (must NOT run on historical queries). If retrieved chunks from the same `doc_family` span multiple versions, keep only the highest version and append a brief disclosure note in the answer.
2. **Citation verification & normalization (`verify_citations`):**
   - Accept both `[filename, p.X]` and `[filename, vX, p.Y]` from the model.
   - Normalize every valid citation to the canonical form `[filename, vX, p.Y]` using the retrieved document's metadata (so citations never depend on the model remembering to write `vX`).

### F. UI Updates (`agentic_rag/app.py`)
1. **Indexed Documents Table:** Join `parents` and `documents` to show `Document | Family | Version | Status | Pages | Chunks`.
2. **Document Management Controls (Sidebar):**
   - Dropdown listing indexed documents (`"{source} (v{version} - {status})"`).
   - **"Mark Superseded"** button: **blocked** with a clear message if the selected document is the *only* `"current"` document of its `doc_family`. Otherwise marks it `"superseded"` in SQLite + Qdrant.
   - **"Delete Document"** button: deletes from Qdrant and SQLite. If the deleted document was `"current"`, automatically promotes the highest remaining version of that `doc_family` to `"current"` in both SQLite and Qdrant.
   - Show a short notice if an out-of-order upload was stored as `"superseded"`.

### G. Idempotent Migration of Existing Data (e.g. `skybasket_handbook.pdf`)
In `init_db()` / `migrate_version_metadata()`:
1. Create `documents` table (`UNIQUE(doc_family, version)`) without altering `parents` columns.
2. Backfill any `doc_id` present in `parents` that is missing from `documents` as `version = 1`, `status = "current"` (e.g. `skybasket_handbook.pdf` -> `doc_family="skybasket_handbook"`, `version=1`, `status="current"`).
3. **Repair Qdrant payloads:** Scroll Qdrant points and repair any point whose `doc_family`, `version`, or `status` is missing or out of sync with SQLite `documents`. Must be completely idempotent.

---

## 3. Exact Files and Functions That Would Change

| File | Functions / Symbols to Add or Modify |
|---|---|
| `agentic_rag/config.py` | `is_versioning_enabled()` (`VERSIONING_ENABLED`, default `true`). |
| `agentic_rag/state.py` | `AgentState` (`include_superseded: bool`, `version_conflicts: List[str]`). |
| `agentic_rag/stores.py` | `init_db()`, `migrate_version_metadata()`, `sync_qdrant_doc_payload()`, `store_document_metadata()`, `get_max_version_for_family()`, `get_doc_by_family_version()`, `mark_family_superseded()`, `mark_doc_status()`, `delete_document()`, `get_indexed_docs()`, `get_parents_by_ids()`. |
| `agentic_rag/ingestion.py` | `parse_version_metadata()`, `chunk_document()`, `index_document()`, `retrieve_parents()`. |
| `agentic_rag/nodes.py` | `detect_historical_query()`, `planner_node()`, `fan_out_retrieval()`, `retrieve_worker_node()`, `resolve_version_conflicts()`, `verify_citations()`, `generate_node()`. |
| `agentic_rag/graph.py` | `stream_answer()` (trace `include_superseded`, `version_conflicts`). |
| `agentic_rag/app.py` | `format_indexed_docs_markdown()`, `handle_file_upload()`, `handle_mark_superseded()`, `handle_delete_document()`, `create_demo()`. |
| `eval.py` | `compute_stale_answer_rate()`, `compute_citation_version_correctness()`, versioned eval runner. |

---

## 4. Ordered Implementation Steps (Independently Committable & Offline-Testable)

1. **Step 1 — Filename Version Parser (`agentic_rag/ingestion.py`)**
   - *Change:* Implement `parse_version_metadata(filename, existing_max_version=0)`.
   - *Offline Test:* Test `leave_policy_v1.txt`, `leave_policy_v2.txt`, `handbook_2026-01-15_v3.pdf`, `rev3`, `version_4`, upload-order fallback with no token, and non-version words like `review_notes.pdf` and `preview.pdf`.
2. **Step 2 — SQLite `documents` Table, Idempotent Migration & Qdrant Sync (`agentic_rag/stores.py`)**
   - *Change:* Add normalized `documents` table (`UNIQUE(doc_family, version)`), `migrate_version_metadata()`, Qdrant payload repair/sync, status helpers, and `delete_document()` with automatic promotion of highest remaining version.
   - *Offline Test:* Pre-populated temp SQLite + Qdrant store (including `skybasket_handbook.pdf` and missing/mismatched Qdrant payloads) -> verify idempotent migration to `version=1, status="current"` and SQLite/Qdrant sync.
3. **Step 3 — Versioned Eval Corpus, `VERSIONING_ENABLED` Flag & Scoring Helpers (`sample_docs_versioned/`, `agentic_rag/config.py`, `eval.py`)**
   - *Change:* Create 4 versioned TXT files (`v1` & `v2` of `leave_policy` and `expense_policy`), 20-question versioned eval set, `VERSIONING_ENABLED` env flag (default `true`), and deterministic scoring helpers (`stale_answer_rate` with word-boundary regex for forbidden `v1` values, `citation_version_correctness`).
   - *Offline Test:* Unit test word-boundary regexes and both metric functions on synthetic answers (confirming partial substring numbers like `1500` do not falsely match `150`).
4. **Step 4 — Version-Aware Ingestion & Uniqueness Guard (`agentic_rag/ingestion.py`)**
   - *Change:* Persist `documents` metadata and Qdrant payload fields on `index_document()`, enforce unique `(doc_family, version)` rejection, auto-supersede older versions (explicit `vN` or exact same filename re-upload only; never date-only), and handle out-of-order lower-version uploads as `superseded` with notice. Respect `VERSIONING_ENABLED`.
   - *Offline Test:* Temp `DATA_DIR` with mocked 384-d embeddings testing `v1`->`v2` superseding, duplicate `(family, version)` rejection, date-only non-superseding, and out-of-order `v1`-after-`v2`.
5. **Step 5 — Filtered Retrieval & Word-Boundary Historical Query Detection (`agentic_rag/ingestion.py`, `agentic_rag/nodes.py`, `agentic_rag/state.py`, `agentic_rag/graph.py`)**
   - *Change:* Filter `retrieve_parents()` by `status="current"` when `VERSIONING_ENABLED=true` and `include_superseded=False`; add word-boundary regex `detect_historical_query()`.
   - *Offline Test:* Verify `"threshold"` does NOT set `include_superseded`, `"in v1"` / `"previous version"` DOES set `include_superseded`, and `retrieve_parents` respects the filter.
6. **Step 6 — Conflict Resolver & Canonical Citation Normalization (`agentic_rag/nodes.py`)**
   - *Change:* Add `resolve_version_conflicts()` (skipped when `include_superseded=True` or `VERSIONING_ENABLED=false`) and update `verify_citations()` to accept `[filename, p.X]` and `[filename, vX, p.Y]` and normalize all valid citations to `[filename, vX, p.Y]`.
   - *Offline Test:* Mock `get_llm` to test conflict resolution (skipped on historical queries), `[file, p.1]` -> `[file, v2, p.1]` normalization, and removal of invalid citations.
7. **Step 7 — Gradio UI Table & Management Controls (`agentic_rag/app.py`)**
   - *Change:* Update `indexed_table` to show `Family`, `Version`, `Status`; add dropdown, `Mark Superseded` (blocked if only current version in family), `Delete Document` (promotes highest remaining version), and out-of-order upload notice.
   - *Offline Test:* Call UI handlers directly against temp `DATA_DIR` and verify blocking, promotion, and table formatting.

---

## 5. Evaluation Design (Before vs. After)

- **Corpus:** `leave_policy_v1.txt` / `leave_policy_v2.txt` and `expense_policy_v1.txt` / `expense_policy_v2.txt` with deliberately changed numbers/dates.
- **20 Questions:** 10 current-policy single-doc, 4 cross-policy current, 4 explicit historical (`v1`), and 2 unanswerable near-miss questions.
- **Metrics:**
  1. `stale_answer_rate`: % of current-policy answers containing forbidden `v1`-only values (matched with word boundaries).
  2. `citation_version_correctness`: % of answerable questions citing the expected canonical `[filename, vX, p.Y]` version.
- **Before vs. After:** Measure "Before" by running `VERSIONING_ENABLED=false` against the 4-file corpus, then "After" with `VERSIONING_ENABLED=true`.

---

## 6. Risks & Open Questions

1. **Normalization collisions:** Collapsing separators (`leave-policy` vs `leave_policy`) could accidentally merge distinct documents if naming conventions overlap.
2. **Word-boundary edge cases in historical regex:** Queries like `"compare old and new policy"` vs `"cold start"`—must ensure strict `\b` boundaries and explicit phrases.
3. **Concurrent uploads in local Qdrant:** Embedded Qdrant uses a single-process file lock; UI actions must handle lock errors gracefully.
