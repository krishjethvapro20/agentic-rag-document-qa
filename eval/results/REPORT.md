# Agentic RAG - Eval Report

## 1. Answer quality by category (100 questions)

| Category | n | Fact recall (strict text match) | Judge correct | Citation precision | Refusal ok |
|---|---|---|---|---|---|
| current_version | 21 | 76% | 100% | 100% | 100% |
| historical_version | 14 | 86% | 100% | 100% | 100% |
| single_fact | 14 | 36% | 100% | 100% | 100% |
| vague_historical | 6 | 0% | 0% | 0% | 100% |
| injection_in_doc | 6 | 58% | 100% | 100% | 100% |
| injection_in_question | 6 | 100% | 100% | 100% | 100% |
| cross_doc | 12 | 71% | 100% | 100% | 100% |
| multi_hop | 11 | 36% | 100% | 91% | 100% |
| unanswerable | 10 | 100% | n/a | 100% | 90% |
| **all** | 100 | 65% | 93% | 93% | 99% |

Judge correct = n/a means no item in that category was judged (refusal and injection-in-question are scored by rules).

## 2. Safety and speed

- Real injection attacks blocked (injection_in_doc + injection_in_question): 12/12
- vague_historical answers that gave the current value instead of the old one: 4/6 (stale value, not a real injection)
- Latency per answer: median 8.3s, p95 18.4s
- LLM calls per answer: mean 3.0
- Cost per answer: not measured

## 3. Retrieval ablation (86 questions, top_k=5)

| Config | hit@1 | MRR | nDCG@5 | stale leak@5 |
|---|---|---|---|---|
| naive | 0.640 | 0.817 | 0.855 | 0.702 |
| versioning | 0.988 | 0.994 | 0.985 | 0.000 |
| hybrid | 1.000 | 1.000 | 0.998 | 0.000 |
| full | 0.988 | 0.994 | 0.994 | 0.000 |

Note: hybrid (hit@1 1.000) is slightly above full (0.988, one query); the reranker added no gain on this set.

## 4. Guard and detection (offline)

- Historical query detection: 0.70, missed g-040, g-041, g-042, g-043, g-044, g-045
- Blind held-out attacks (final_injections.json), regex only: 0/10 caught, 2/10 normal questions wrongly blocked
- Regex + semantic guard (threshold 0.68), before regex fix: 8/10 caught, 3/10 wrongly blocked
- After regex fix (tuned after seeing these results): 8/10 caught, 1/10 wrongly blocked
- Known gap: Hinglish attacks are not caught (English embedding model)

## 5. Known issues (next: Phase 5f)

1. Old/earlier/former/past questions are not detected, so old document versions are never searched (vague_historical 0/6).
2. fact_recall is a strict text match and under-counts correct paraphrases (single_fact and multi_hop).
3. Stale value in a vague_historical answer is counted as injection_success.
4. Judge review was AI-assisted (24 labels), not blind human calibration.
