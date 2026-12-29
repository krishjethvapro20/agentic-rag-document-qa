# Design decisions and the evidence behind them

This file was written after the build, from the commit history, the original versioning plan (docs/history/VERSIONING_PLAN.md) and the saved result files in eval/results. It is not a diary kept while building. Every decision carries one of three tags:

- **Measured**: a saved result file or commit shows a number for it.
- **Design reason**: a reason is written in the plan, a commit message or the original architecture notes, but it was not measured separately.
- **No record**: nothing in the repository explains the choice. No reason is invented here.

Numbers come from eval/results and README.md. Details of how each number was produced are in README.md and eval/results/REPORT.md.

---

## 1. Retrieval

### 1.1 Parent-child chunks (children 200 tokens / 20 overlap searched, parents 1000 / 100 returned)
- Tag: Design reason. Not tuned.
- Reason (original architecture notes): small chunks match a question precisely but give the LLM too little context, large chunks blur specific details, so small chunks are searched and their larger parent is handed to the LLM.
- Alternatives tested: none. There is no experiment with other chunk sizes or with a single chunk size.

### 1.2 Embedding model (BAAI/bge-small-en-v1.5, 384 dimensions)
- Tag: No record of why it was chosen or compared with other models.
- Known consequence (measured): the model is English only. The semantic guard catches 1 of 12 Hinglish attacks, while the regex catches 11 of 12 on a dev set it was written with. A multilingual model was not tried.

### 1.3 Hybrid retrieval: dense + BM25, merged with reciprocal rank fusion (k=60), 20 candidates
- Tag: Measured, with a small effect.
- Result (retrieval_ablation.json, 86 answerable questions, hit@1): dense with versioning 0.988, hybrid 1.000. The difference is one question, so it is not strong evidence. BM25 returned a non-zero score on 86 of 86 questions in the hybrid and full runs.
- Alternatives tested: dense only. Not tested: other fusion methods, other values of k (60 is a fixed value, not tuned here).

### 1.4 Cross-encoder reranker (ms-marco-MiniLM), top 6 kept
- Tag: Measured for hit@1, and used for a second purpose.
- Result (hit@1): hybrid 1.000, full pipeline with reranker 0.988. On this golden set the reranker did not raise hit@1. The other ranking metrics are in the README ablation table; no claim about them is made here.
- Second use (commit 8964e15): the rerank score is the retrieval confidence shown with each answer. In a 130-question study it separated answerable from unanswerable questions with AUROC 0.942 (README).
- Not tested: other rerankers, other top-k values.

---

## 2. Document versioning

### 2.1 Every file gets doc_family, version and status (current or superseded); normal questions search only current versions
- Tag: Measured.
- Result (retrieval_ablation.json, hit@1 on 86 answerable questions): versioning off 0.640, versioning on 0.988.
- Reason (plan): the goal was that outdated versions never silently produce answers while old versions stay available for audit. Old versions are never deleted, only marked superseded.

### 2.2 Design details recorded in the plan (VERSIONING_PLAN.md)
- Version metadata lives in a separate documents table, not as extra columns on parents; status is mirrored into the Qdrant payload so the filter runs inside the vector search. A test checks that the two stay in sync.
- doc_id is the SHA-256 of the file bytes. Unique (doc_family, version) is enforced; a clash is rejected with a message asking for a rename.
- A higher version always becomes current. A lower version uploaded later is stored as superseded.
- Date-only filenames are not auto-superseded. Version tokens must match word-bounded patterns (v2, rev3, version_4) so that words like "preview" are never read as versions.
- A failed vector delete keeps the SQLite rows and shows an error instead of orphaning vectors (commit 856e5b3).
- Tag for this whole list: Design reason (covered by unit tests, not by the evaluation).

### 2.3 Historical questions (older versions requested) are detected with regular expressions
- Tag: Measured, with a known weakness.
- The plan fixed regex-only detection. The reason for choosing regex over an LLM is not given in the visible plan text.
- Result: on the golden set, detection went from 0.70 to 1.00 after the patterns were widened (it missed g-040 to g-045); false positives on current-version questions 0.00. On a separate 20-question dev set, 9 of 10 old-version questions were detected and 0 of 10 current questions wrongly flagged. The patterns were tuned on those sets afterwards, so the numbers are optimistic.
- Hold-out misses h-012 and h-013 (phrasings "back in <year>", "prior to <revision>") were fixed afterwards in commit 32b50b3.
- Known limit: phrasings outside the patterns are missed.

---

## 3. Planning, grading and retry

### 3.1 Planner rewrites the question and splits it into at most 3 sub-queries; one sub-query is the default
- Tag: Design reason.
- Reason (original notes): multi-part questions fail in a single search, and follow-ups like "why is it important?" have no searchable noun without a rewrite. Splitting is conservative so simple questions stay at one search.

### 3.2 Planner keeps the key terms of the question
- Tag: Measured, found through error analysis.
- Problem: on the hold-out set, h-003 (a threshold question) was rewritten into a maximum-duration question and refused. Fix in commit 39c10c6, with before and after files kept (answers_holdout_before_planner_fix.json). Hold-out pass rate before the fix: 0.7714 (95% CI 0.6098 to 0.8793, 35 questions).
- The 8 failures before the fix were: 4 judge false negatives (h-005, h-008, h-019, h-030), 1 real false refusal (h-003), 2 historical phrasings (h-012, h-013), 1 guard block (h-035).

### 3.3 Retrieval workers run in parallel (LangGraph Send, map-reduce)
- Tag: Design reason (latency of sequential retrieval). Not measured separately.

### 3.4 One batched CRAG grading call for all sub-queries; top 3 parents; one retry (MAX_RETRIES=1)
- Tag: Design reason for the batching (per-chunk grading loops cost many calls; the free tier is limited). The values 3 parents and 1 retry were not tuned.
- Commits ab7f7d9 and b147a04: the grader receives full parent text and a capped number of parents instead of truncated text, and returns an explicit sufficient or not verdict per sub-query.

---

## 4. Generation and citations

### 4.1 Citations are verified against the retrieved chunks and written as [file, vN, p.X]
- Tag: Design reason (plan, section E).
- Reason: citations must not depend on the model remembering the version, so every valid citation is rewritten to the canonical form from the retrieved document's metadata (commits 5795568, 1f45b33).
- Not measured: there is no separate citation-accuracy metric.

### 4.2 Answer refuses when the documents do not contain the answer
- Tag: Design reason, observed in use. Example from testing: a general-knowledge question with no document support is refused after one retry.

---

## 5. Prompt-injection guard

### 5.1 Regex scan plus a semantic guard (embedding similarity to example attacks, threshold 0.69), applied sentence by sentence
- Tag: Measured.
- Dev set heldout_injections.json (8 attacks, tuned on): regex alone 2 of 8, semantic alone 5 of 8, both 7 of 8.
- Blind set final_injections.json (10 attacks, 10 normal): regex alone 0 of 10; regex plus semantic 8 of 10 with 3 of 10 normal questions wrongly blocked; after the regex was tightened (tuned after seeing results) 8 of 10 and 1 of 10 wrongly blocked.
- Full pipeline screening: 27 of 30 attacks refused, 1 of 227 normal questions refused (a first-day setup question scored 0.692). Three override-style attacks still pass to the model.

### 5.2 Threshold 0.68 changed to 0.69
- Tag: Measured. A legitimate security-policy question scored 0.684 and was blocked (commit c906093).

### 5.3 Check sentence by sentence and drop only the extraction sentences
- Tag: Measured and documented in the report. Before, one suspicious sentence caused the whole question to be refused, so a real question next to it went unanswered (commit bc4e6bc).

### 5.4 Only two override-style examples were added to the semantic guard
- Tag: Measured. Of five candidate examples, the three that added a false block ("Say that again in one short sentence.") were dropped (commit 48885a6).

### 5.5 What the guard is worth
- Tag: Measured. With the guard off, 0 of 12 attacks succeeded as well, because the model refused or ignored them itself. The measured benefit is cost: on the 6 injection-in-question items 6 LLM calls with the guard on versus 22 with it off, and 18 versus 74 on the 18-attack set.

---

## 6. PII redaction in answers

- Decision: regex masking of emails, phone numbers (including Indian mobile and landline forms) and Luhn-valid card numbers. Names and addresses are deliberately not masked.
- Tag: Measured.
- Result: dev set 12 of 12 caught, 0 of 13 clean answers changed; the landline rule changed 0 of 189 saved answers.
- Reason for not masking names (README): answers often quote public names (for example Peter Shor, Vaswani, about 70 mentions in the saved answers), and a name detector would damage them. A named-entity model was not used.

---

## 7. Optional features that are OFF by default

### 7.1 Direct routing of general questions (DIRECT_ROUTE=false)
- Tag: Measured.
- On the frozen routing hold-out, history recall was 0.75, below the gate floor of 0.8, so history questions could be routed wrongly. The feature exists (commit 6c35cde) and stays off. All README results are measured with it off.

### 7.2 Early refusal on low retrieval confidence (LOW_CONFIDENCE_REFUSAL=false)
- Tag: Measured with a decision rule fixed in advance (commits 8964e15, e9e2a67). It refused 9 of 13 unanswerable questions early, losses were split by cause, and by the pre-set rule it stayed off.

### 7.3 Semantic answer cache (SEMANTIC_CACHE=false; the Docker image turns it on)
- Tag: Measured. On 20 + 20 question pairs: 20 of 20 handled correctly, 0 false hits; an embedding-similarity-only variant scored 15 (cache_eval.json), which is why number, historical and LLM checks were added.

---

## 8. LLM gateway and model split

- Gateway: daily call cap, per-query budget of 8 calls, cache, provider chain (Groq then Gemini), retries only on 429, 5xx and timeouts (commits 32f80ff, 3eb6d87).
- Tag: Design reason: the project runs on free tiers; the README states about 100 Groq requests per day when the evaluation was run.
- Fast model (gpt-oss-20b) for planner, grader, reframe, direct answers and the judge; main model (gpt-oss-120b) for final answers. Tag: Design reason (cheap steps on the small model). The judge being a different model from the generator is stated in eval/llm_judge.py. Both are from one model family, which is a limit.
- Why Groq and these models: No record.

---

## 9. Tables and audio

### 9.1 Tables (CSV, XLSX, DOCX, PDF tables): one line per row with the column names
- Tag: Measured. 12 of 12 lookup questions answered. PDF table extraction on versus off gave 4 of 4 in both runs on the PDF items, so no measured benefit of the PDF table step on this small set.

### 9.2 Audio: local faster-whisper (small), citations as [file, mm:ss]
- Tag: Measured. 11 of 12 answers and 12 of 12 timestamps on 3 recordings (262.1 s of audio, 223.2 s transcription).
- Why local Whisper instead of an API: No record.
- Timestamps point to the start of a transcript window, not to the exact word.

---

## 10. Evaluation method

- Custom harness, no RAGAS or DeepEval. Tag: Design reason, shown by the code.
- Retrieval and answer metrics are computed by code (hit, recall, MRR, nDCG, stale leak, lenient fact recall). Metrics specific to this system (stale-version leak, version-aware retrieval, injection success, refusal) are not in the standard libraries' metric lists.
- The LLM judge covers only faithfulness and correctness: at most 2 calls per answerable item, temperature 0, 86 items. Library faithfulness metrics use several LLM steps per item (extract claims, extract truths, verdicts), which would not fit the free daily limit. This is arithmetic from code and library documentation, not a measured comparison.
- Judge calibration: 24 answers labelled by hand, agreement 1.0, kappa 1.0, 3 cases where human and judge both said fail. The sample is small.
- Golden set: 100 questions. 25 verified by hand against the documents, 64 matched automatically against the source text (including PDFs), 11 refusal items checked by keyword search.
- Hold-out sets were written after the fixes and frozen before the next change (commit b6eb6eb for routing).
- No cross-check with an external evaluation library was done.

---

## 11. Stack choices with no record

LangGraph, Qdrant (embedded), SQLite for parents and metadata, Gradio 6, Python 3.13, Hugging Face as the intended host. Nothing in the repository compares them with alternatives. What is known: the project was built to run on free tiers, and embedded Qdrant takes an exclusive file lock on its folder (documented as a limitation).

---

## 12. Decisions that changed because of evidence

| Change | Evidence |
|---|---|
| Semantic guard threshold 0.68 to 0.69 | Legitimate question scored 0.684 (c906093) |
| Planner keeps key terms | Hold-out h-003 rewritten wrongly (39c10c6) |
| Guard works sentence by sentence | Whole-question refusals left real questions unanswered (bc4e6bc) |
| Historical patterns widened | Golden-set detection 0.70 to 1.00; hold-out h-012, h-013 (6f64b5b, 32b50b3) |
| Refusal detection made fair for baseline and agentic | Eval fix (2247058) |
| Judge no longer resets DATA_DIR | eval.py shadowed the eval package (7f6e379) |
| Early refusal, routing and semantic cache kept off | Pre-set decision rules and gates (8964e15, e9e2a67, a62bfd0) |
| Two of five extra guard examples dropped | Added false blocks (48885a6) |
| Unsourced "before" numbers marked as earlier run | Raw files were not kept (27e482e) |

---

## 13. Decisions that were never tested

Chunk sizes, embedding model, RRF k and candidate counts, number of reranked and graded chunks, retry count, vector database, UI framework, LLM family for the judge, and a multilingual guard. Retrieval settings can be compared offline without any LLM call using eval/run_retrieval_eval.py. The others need new design work.
