# Architecture: Agentic RAG Document Q&A

A version-aware document Q&A system built with Python 3.13, LangGraph, Qdrant, SQLite and Gradio 6. This file describes the pipeline node by node. Evaluation numbers, ablations and honest limits are in the [README](../README.md); they are not repeated here so they stay in one place.

---

## 1. Problems solved by the main features

| Feature | Problem in standard RAG | How this system handles it |
|---|---|---|
| Parent-child chunking | Small chunks match well but starve the LLM of context; large chunks blur details. | Children (200 tokens, 20 overlap) are searched in Qdrant, then expanded to their parents (1000 tokens, 100 overlap) from SQLite. |
| Document versions | Old and new versions of a policy both match, and the answer can quote a stale value. | Every file has a doc family, a version and a status (current or superseded). Normal questions search current versions; history questions also search older ones. |
| Hybrid retrieval and reranking | Dense search alone misses exact terms and ranks loosely. | Dense (bge-small, 384-d) plus BM25, merged with reciprocal rank fusion (k=60), 20 candidates, cross-encoder rerank to the top 6. |
| Query planning | Multi-part questions and follow-ups ("why is it important?") fail in one search. | The planner rewrites the question and splits it into at most 3 sub-queries. |
| Parallel retrieval | Sequential retrieval for several sub-queries is slow. | The sub-queries run as parallel retrieval workers (LangGraph Send, map-reduce). |
| Batched CRAG grading and 1-step retry | Irrelevant context leads to hallucinated answers. | One batched call grades all sub-queries on the top 3 parents; missing parts are rewritten once (MAX_RETRIES=1) and retrieved again. |
| Strict citations | Ungrounded claims. | The answer must cite `[file, vN, p.X]`; citations are verified against the retrieved parents and the answer gets a trust label. |
| Guard and PII redaction | Instructions hidden in a question or document, and personal data in answers. | A regex plus semantic guard screens questions; regex-based redaction masks emails, phone numbers and card numbers in answers. |
| Conversation compression | Long chats overflow the context and the free-tier token limit. | When history passes 3,000 tokens (SUMMARY_TRIGGER_TOKENS), older turns are summarized. |

---

## 2. Pipeline

```text
user question
   |
   v
summarize_check  (compress history if over 3,000 tokens)
   |
   v
planner  (query guard first; rewrite, at most 3 sub-queries, historical detection)
   |                         \
   |                          +--> refused by the guard: template answer, 0 LLM calls
   v
retrieval workers in parallel (one per sub-query)
   dense (Qdrant) + BM25 -> RRF -> cross-encoder rerank -> parent expansion (SQLite)
   |
   v
grader  (one batched call: is the context sufficient for each sub-query?)
   |
   v
router
   |-- sufficient ----------------------> generate (citations checked, PII masked, trust label)
   |-- missing parts, retry left -------> reframe (one batched rewrite) --> retrieval workers again
   |-- retries used up -----------------> refusal
   |
   +-- optional DIRECT_ROUTE for general questions --> answer_direct
```

Models: the fast model (openai/gpt-oss-20b on Groq) runs planner, grader, reframe, answer_direct and the judge; the main model (openai/gpt-oss-120b) writes the final answer. Gemini is only a fallback provider. All calls go through one gateway with a daily cap, a per-query budget of 8 calls, a cache, and retries only on 429, 5xx and timeouts.

---

## 3. LLM calls per query

| Query type | Planning | Grading | Reframing | Generation | Total |
|---|---|---|---|---|---|
| Standard factual query | 1 (fast) | 1 (fast) | 0 | 1 (main) | 3 |
| Self-correction (1 retry) | 1 (fast) | 2 (fast) | 1 (fast) | 1 (main) | 5 |
| Unanswerable, refused after retry | 1 (fast) | 2 (fast) | 1 (fast) | 0 (template) | 4 |
| Refused by the guard, or cache hit | 0 | 0 | 0 | 0 | 0 |
| History compression, if triggered | - | - | - | - | +1 (fast) |

---

## 4. Configuration

Defaults come from the code; `.env.example` lists the rest.

| Variable | Default | Meaning |
|---|---|---|
| LLM_PROVIDER | groq | Backend, groq or gemini. |
| GROQ_API_KEY | required | Key from console.groq.com. Never commit it; `.env` is gitignored. |
| GROQ_FAST_MODEL | openai/gpt-oss-20b | Planner, grader, reframe, answer_direct. |
| GROQ_MAIN_MODEL | openai/gpt-oss-120b | Final answer. |
| GOOGLE_API_KEY | optional | Gemini fallback only. |
| DIRECT_ROUTE | false | Optional route that answers general questions without retrieval. |
| SEMANTIC_CACHE | false | Optional semantic answer cache (the Docker image turns it on). |
| LOW_CONFIDENCE_REFUSAL | false | Refuse early when rerank confidence is below TRUST_REFUSE_BELOW (-5). |
| GENERAL_MAX_RERANK | -3.0 | Rerank score limit used by the general-question route. |
| SUMMARY_TRIGGER_TOKENS | 3000 | History size that triggers compression. |
| METRICS_STORE_QUESTION | false | Whether the question text is stored in the metrics log. |
| DATA_DIR | data | Folder for the Qdrant and SQLite files. |

---

## 5. Quickstart (WSL or Linux)

### Step 1: Create a virtual environment (Python 3.13)
```bash
uv venv --python 3.13
source .venv/bin/activate
```

### Step 2: Install dependencies
```bash
uv pip install -r requirements.txt
```

### Step 3: Configure environment variables
```bash
cp .env.example .env
```
Then put your own Groq key into `.env` with an editor. Do not paste keys into chats or commit them.

### Step 4: Run the smoke test
It checks 4 scenarios against the documents in `sample_docs/`:
1. Simple Question (single lookup)
2. Multi-Part Question (decomposition)
3. Follow-Up Question with pronoun resolution
4. Unanswerable Question (refusal)
```bash
python tests/test_full_flow.py
```

### Step 5: Launch the web app
```bash
python app.py
```
Open http://127.0.0.1:7860

### Step 6: Run the unit tests
```bash
pytest -q
```
The evaluation scripts live in `eval/` and need `PYTHONPATH=eval:.`; see the README for what each one measures.

---

## 6. Limitations

The full, measured list is in the README ("Honest limits"). Structural points specific to this design:

1. Embedded Qdrant takes an exclusive file lock on its folder, so two processes cannot share one DATA_DIR; use separate DATA_DIR values.
2. Historical-question detection is regex-based, so phrasings outside its patterns are missed.
3. The CRAG grader depends on the LLM returning valid structured output.
4. Free-tier Groq has daily and per-minute limits, so back-to-back queries can be slow and a full evaluation run takes days.
5. On a free Hugging Face Space the storage is ephemeral: uploaded documents disappear when the Space restarts.
