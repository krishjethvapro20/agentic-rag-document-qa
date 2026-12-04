# Agentic RAG Document Q&A System

An autonomous, multi-step Document Q&A system built with **Python 3.13**, **LangGraph**, **LangChain**, **Qdrant**, and **Gradio 6**.

Unlike naive single-shot RAG pipelines that blindly retrieve text and pass it directly to an LLM, this system implements an agentic reasoning loop: conservative query planning and decomposition, parallel map-reduce vector search, batched Corrective RAG (CRAG) chunk evaluation, automated self-correction query reframing, and multi-turn context compression.

---

## 1. Problems Solved by Key Architectural Features

| Feature | The Problem in Standard RAG | How This System Solves It |
|---|---|---|
| **Hierarchical Parent-Child Chunking** | *Embedding dilution vs. context fragmentation:* Small chunks (~200 tokens) yield high similarity matches but starve the LLM of necessary context. Large chunks (~1,000 tokens) wash out specific details in average embeddings. | Splits documents into large ~1,000-token parent chunks saved in SQLite, then subdivides each into ~200-token child chunks indexed in Qdrant. Vector search matches on small children, but retrieves full parents for generation. |
| **Query Planning & Conservative Decomposition** | Multi-part questions fail to retrieve all necessary aspects in a single vector search, and ambiguous conversational follow-ups (e.g. *"Why is it important?"*) lack necessary search entities. | A fast planner node rewrites queries using conversation history to resolve pronouns. It defaults to 1 sub-query for simple questions, only decomposing into up to 3 queries when questions are explicitly multi-part or comparative. |
| **Map-Reduce Parallel Retrieval** | Sequential retrieval across multiple decomposed queries introduces severe latency bottlenecks. | Dispatches parallel retrieval workers (LangGraph Send, map-reduce) across separate threads, aggregating results through a `merge_retrieval_results` reducer into shared graph state. |
| **Batched CRAG Grading & 1-Step Self-Correction** | Standard RAG hallucinates when retrieved context is irrelevant or incomplete, and per-chunk grading loops cause severe latency. | A single batched LLM call checks sufficiency per sub-query and computes coverage (sufficient sub-queries / total). If any sub-query is missing facts, a batched reframe node rewrites failed queries (max 1 retry). Partial answers include only sufficient chunks and note missing parts. |
| **Grounded Synthesis with Strict Citations** | LLMs hallucinate external knowledge or output ungrounded assertions when context is ambiguous. | Answer synthesis is strictly constrained to verified parent chunks with inline citations in `[filename, p.X]` format. If context is insufficient, it emits a clean refusal template without hallucinating. |
| **Multi-Turn Context Compression** | Multi-turn chats quickly overflow context windows and trigger free-tier token rate limits. | `tiktoken` monitors total conversation tokens. When history exceeds 3,000 tokens, older messages are compressed into a 2-4 sentence summary and pruned with `RemoveMessage`. |

---

## 2. System Workflow Diagram

```text
               +-------------------------------------------------------------+
               |                       START USER INPUT                      |
               +-------------------------------------------------------------+
                                              |
                                              v
                               +-------------------------------+
                               |     summarize_check_node      |
                               |  (Monitors token volume;      |
                               |   compresses turns > 3,000)   |
                               +-------------------------------+
                                              |
                                              v
                               +-------------------------------+
                               |         planner_node          |
                               |  - Resolves pronouns          |
                               |  - Defaults to 1 sub-query    |
                               |  - Max 3 for multi-part/comp  |
                               +-------------------------------+
                                              |
                     +------------------------+------------------------+
                     | MAP STEP: LangGraph Send("retrieve_worker", q)   |
                     v                        v                        v
            +------------------+     +------------------+     +------------------+
            | retrieve_worker  |     | retrieve_worker  |     | retrieve_worker  |
            | (Sub-query 1)    |     | (Sub-query 2)    |     | (Sub-query 3)    |
            | Qdrant Children  |     | Qdrant Children  |     | Qdrant Children  |
            | SQLite Parents   |     | SQLite Parents   |     | SQLite Parents   |
            +------------------+     +------------------+     +------------------+
                     |                        |                        |
                     +------------------------+------------------------+
                                              |
                                              v (REDUCE STEP via merge_retrieval_results)
                               +-------------------------------+
                               |          grader_node          |
                               |  - Batched CRAG Evaluation    |
                               |  - 1 LLM call for all queries |
                               |  - Coverage = sufficient/total|
                               +-------------------------------+
                                              |
                                              v
                                      /  router_edge  \
                                     /                 \
                  Coverage == 100%  /                   \ Missing parts & Retry < 1
                                   /                     \
                                  v                       v
                      +-----------------------+  +-------------------------------+
                      |     generate_node     |  |          reframe_node         |
                      |  - Strict factual     |  |  - Batched self-correction    |
                      |    synthesis          |  |  - 1 LLM call rewrites failed |
                      |  - [file, p.X] inline |  |    queries for missing info   |
                      |    citations          |  +-------------------------------+
                      +-----------------------+                  |
                                  ▲                              |
                                  | Retries exhausted            +--> [Fan-Out Again]
                                  | (Refusal fallback)
                                  |
                                 END
```

---

## 3. Performance & LLM Call Counts

Intermediate planning, grading, and reframing tasks run on a lightweight, ultra-fast model, while final generation uses a high-capacity model:

| Query Type | Planning | Grading | Reframing | Generation | Total LLM Calls |
|---|---|---|---|---|---|
| **Standard Factual Query (Passing)** | 1 (`fast`) | 1 (`fast`) | 0 | 1 (`main`) | **3 calls** |
| **Self-Correction Query (1 Retry)** | 1 (`fast`) | 2 (`fast`) | 1 (`fast`) | 1 (`main`) | **5 calls** |
| **Unanswerable / Refusal Query** | 1 (`fast`) | 2 (`fast`) | 1 (`fast`) | 0 (template) | **4 calls** |
| **Baseline Mode (eval benchmark)** | 0 | 0 | 0 | 1 (`main`) | **1 call** |
| *Memory Compression (if triggered)*| — | — | — | — | **+1 call** (`fast`) |

---

## 4. Configuration & Environment Variables

| Variable | Default Value | Description |
|---|---|---|
| `LLM_PROVIDER` | `groq` | Selected LLM backend (`groq` or `gemini`). |
| `GROQ_API_KEY` | *(Required)* | API key from [console.groq.com](https://console.groq.com). |
| `GROQ_FAST_MODEL` | `openai/gpt-oss-20b` | Lightweight model for planner, batched grader, and reframe. |
| `GROQ_MAIN_MODEL` | `openai/gpt-oss-120b` | Flagship model for strict answer generation with citations. |
| `GOOGLE_API_KEY` | *(Optional)* | API key from [aistudio.google.com](https://aistudio.google.com). |
| `GEMINI_FAST_MODEL`| `gemini-2.5-flash` | Fast model when using Google Gemini. |
| `GEMINI_MAIN_MODEL`| `gemini-2.5-flash` | Main model when using Google Gemini. |
| `BASELINE_MODE` | `false` | When `true`, skips planning, grading, and retries for direct retrieve-and-generate. |
| `DATA_DIR` | `data` | Base directory for vector and SQLite stores (override with `data_eval` for isolated benchmarks). |

---

## 5. Quickstart & Setup Guide (Windows PowerShell)

### Step 1: Create a Fresh Virtual Environment (Python 3.13)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 2: Install Dependencies
```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 3: Configure Environment Variables
Copy `.env.example` to `.env` and insert your free Groq API key:
```powershell
cp .env.example .env
```
Ensure `.env` contains:
```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_actual_groq_api_key_here
GROQ_FAST_MODEL=openai/gpt-oss-20b
GROQ_MAIN_MODEL=openai/gpt-oss-120b
```

### Step 4: Run Smoke Tests
Verify all 4 scenarios using the documents in `sample_docs/`:
1. **Simple Question (Single Query Lookup)**
2. **Multi-Part Question (Decomposition)**
3. **Follow-Up Question with Pronoun Resolution**
4. **Unanswerable Question (Refusal Fallback)**
```powershell
python tests/test_full_flow.py
```

### Step 5: Launch the Web Application
```powershell
python app.py
```
Open your browser to: **`http://127.0.0.1:7860`**

### Step 6: Run Comparative Benchmark (Baseline vs. Agentic RAG)
```powershell
python eval.py
```
This runs 16 benchmark questions in `eval_set.json` in an isolated data directory (`data_eval/`), outputs metrics to `eval_results.json`, and prints a side-by-side comparative table.

---

## 6. System Limitations

1. **Pure Vector Semantic Retrieval:** Retrieval currently relies exclusively on dense vector similarity (`BAAI/bge-small-en-v1.5`). It does not incorporate sparse lexical matching (BM25) or a cross-encoder reranker.
2. **LLM-Based Evaluator Variance:** The CRAG grader relies on LLM structured output. While batched evaluation eliminates sequential latency, grading accuracy depends on model compliance with structured output formats.
3. **Local Qdrant File Locks:** Embedded Qdrant locks its local storage folder with an exclusive filesystem lock (`portalocker`). Running concurrent processes on the same directory will cause a lock error; use the `DATA_DIR` environment variable to isolate test and evaluation runs.
4. **Free-Tier Rate Limits:** Free-tier Groq has a tokens-per-minute limit, so back-to-back queries can be slow due to rate-limit pacing delays.
