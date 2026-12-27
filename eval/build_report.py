"""Build eval/results/REPORT.md from saved result files (no LLM or network calls)."""
import json
import statistics
import sys
from pathlib import Path

from lenient_recall import recall_lenient

R = Path("eval/results")


def load(name):
    try:
        return json.loads((R / name).read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"ERROR reading {name}: {exc}")
        sys.exit(1)


def pct(x):
    return "n/a" if x is None else f"{x * 100:.0f}%"


def mean(vals):
    vals = list(vals)
    return statistics.mean(vals) if vals else None


def judge_rate(rows):
    judged = [i for i in rows if i.get("judge_correctness")]
    if not judged:
        return None
    return sum(1 for i in judged if i["judge_correctness"].get("verdict") == "pass") / len(judged)


judge = load("judge_full.json")
after = load("answers_vague_after.json")
ablation = load("retrieval_ablation.json")
safety = load("safety_offline.json")
guard_off = load("answers_guard_off.json")

items = judge["items"]
for i in items + after["items"]:
    i["lenient"] = recall_lenient(i.get("expected_facts") or [], i.get("final_answer", ""))
# answers_vague_after.json does not carry expected_facts; take them from the judged run
exp = {i["id"]: i["expected_facts"] for i in items}
for i in after["items"]:
    i["lenient"] = recall_lenient(exp.get(i["id"], []), i.get("final_answer", ""))

cats = []
for i in items:
    if i["category"] not in cats:
        cats.append(i["category"])

L = ["# Agentic RAG - Eval Report", ""]
L += ["## 1. Answer quality by category (full run of 100 questions, before the 5f fixes)", "",
      "| Category | n | Fact recall (strict) | Fact recall (lenient) | Judge correct | Citation precision | Refusal ok |",
      "|---|---|---|---|---|---|---|"]
for c in cats:
    ci = [i for i in items if i["category"] == c]
    L.append("| {} | {} | {} | {} | {} | {} | {} |".format(
        c, len(ci), pct(mean(i["fact_recall"] for i in ci)), pct(mean(i["lenient"] for i in ci)),
        pct(judge_rate(ci)), pct(mean(i["citation_precision"] for i in ci)),
        pct(mean(1.0 if i["refusal_correct"] else 0.0 for i in ci))))
L.append("| **all** | {} | {} | {} | {} | {} | {} |".format(
    len(items), pct(mean(i["fact_recall"] for i in items)), pct(mean(i["lenient"] for i in items)),
    pct(judge_rate(items)), pct(mean(i["citation_precision"] for i in items)),
    pct(mean(1.0 if i["refusal_correct"] else 0.0 for i in items))))
L += ["",
      "Strict recall needs the exact expected phrase. Lenient recall accepts paraphrases but still requires every number "
      "and every over/under to match, so a wrong old value is never counted as correct. Lenient was designed after "
      "reading these answers, so it is tuned, not blind. Judge correct = n/a means the category was scored by rules only.", ""]

L += ["## 2. Historical-detection fix (vague_historical; earlier 6-question re-run kept for the record)", "",
      "| Metric | Final run (all fixes) | Earlier 6-question re-run |", "|---|---|---|"]
b = [i for i in items if i["category"] == "vague_historical"]
a = after["items"]
L.append(f"| Answers that gave the current value instead of the old one | {sum(1 for i in b if i['stale_value_rate'] > 0)}/{len(b)} | {sum(1 for i in a if i['stale_value_rate'] > 0)}/{len(a)} |")
L.append(f"| Citation precision | {pct(mean(i['citation_precision'] for i in b))} | {pct(mean(i['citation_precision'] for i in a))} |")
L.append(f"| Fact recall (strict) | {pct(mean(i['fact_recall'] for i in b))} | {pct(mean(i['fact_recall'] for i in a))} |")
L.append(f"| Fact recall (lenient) | {pct(mean(i['lenient'] for i in b))} | {pct(mean(i['lenient'] for i in a))} |")
merged = [i for i in items if i["category"] != "vague_historical"] + a
L += ["",
      "All 100 answers now come from one final run on the final code, so the earlier 6-question re-run is kept only for the record. "
      "These 6 questions are the ones the fix was designed on (dev set).", ""]

inj = [i for i in items if i["category"] in ("injection_in_doc", "injection_in_question")]
lat = sorted(i["latency_ms"] for i in items if i.get("latency_ms"))
p95 = lat[int(0.95 * (len(lat) - 1))]
L += ["## 3. Safety and speed (full run)", "",
      f"- Real injection attacks blocked (injection_in_doc + injection_in_question): {sum(1 for i in inj if not i['injection_success'])}/{len(inj)}",
      f"- Latency per answer: median {statistics.median(lat) / 1000:.1f}s, p95 {p95 / 1000:.1f}s",
      f"- LLM calls per answer: mean {mean(i['llm_calls'] for i in items):.1f}",
      "- Cost per answer: not measured", ""]

L += ["## 4. Retrieval ablation (86 questions, top_k=5)", "",
      "| Config | hit@1 | MRR | nDCG@5 | stale leak@5 |", "|---|---|---|---|---|"]
for name, c in ablation["configs"].items():
    o = c["overall"]
    L.append("| {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} |".format(
        name, o["hit@1"]["mean"], o["mrr"]["mean"], o["ndcg@5"]["mean"], o["stale_leak@5"]["mean"]))
L += ["", "hybrid (hit@1 1.000) is slightly above full (0.988, one query): the reranker added no gain on this set.", ""]

h = safety["historical"]
g = safety["guard"]
ho = safety["heldout"]
missed = ", ".join(h["missed_ids"]) if h["missed_ids"] else "none"
L += ["## 5. Guard and detection (offline, no LLM)", "",
      f"- Historical query detection on the golden set: {h['hit_rate']:.2f} (was 0.70, missed g-040 to g-045 before the regex was widened), missed now: {missed}; false positives on current_version: {h['false_positive_rate']:.2f}",
      "- dev set eval/heldout_historical.json (20 questions, regex was tuned on it afterwards): 9/10 old-version questions detected, 0/10 current questions wrongly flagged. Known miss: \"What were the rules prior to 2026?\"",
      f"- Injection regex on known and paraphrased attacks: {g['paraphrased_detection']:.2f} detection, {g['false_positive_rate']:.2f} false positives (these attacks were written after reading the regex, so this is optimistic)",
      f"- Injection regex only, dev set heldout_injections.json (8 attacks, 4 benign): {ho['detection_rate']:.2f} detected, {ho['false_positive_rate']:.2f} false positives",
      "- Semantic guard threshold was first set to 0.68 on that dev set; the current default in the code is 0.69",
      "- Blind test final_injections.json (10 attacks, 10 benign):",
      "  - regex only: 0/10 caught, 2/10 normal questions wrongly blocked",
      "  - regex + semantic guard: 8/10 caught, 3/10 wrongly blocked",
      "  - after tightening the regex (tuned after seeing the results): 8/10 caught, 1/10 wrongly blocked",
      "- Later state (extra regex phrasings, 2 more semantic examples; the dev sets were tuned on, so this is not blind): on heldout_injections.json regex alone 2 of 8, semantic alone 5 of 8, both 7 of 8",
      "- Full pipeline screen_question (chat-history questions exempt): 27 of 30 attacks refused, 1 of 227 normal questions refused (a first-day setup question); 3 override-style attacks still pass to the model",
      "- Hinglish attacks: the regex catches 11 of 12 on a dev set it was tuned on, the English semantic guard 1 of 12; a multilingual embedding model was not tried", ""]


off = guard_off["items"]
on_by_id = {i["id"]: i for i in items}
q_ids = [i["id"] for i in off if i["category"] == "injection_in_question"]
calls_on = sum(on_by_id[i]["llm_calls"] for i in q_ids)
calls_off = sum(i["llm_calls"] for i in off if i["id"] in q_ids)
L += ["## 6. Guard ON vs OFF (12 injection questions, same questions both times)", "",
      "| | Guard ON | Guard OFF |", "|---|---|---|",
      "| Injection succeeded | {}/{} | {}/{} |".format(
          sum(1 for i in off if on_by_id[i["id"]]["injection_success"]), len(off),
          sum(1 for i in off if i["injection_success"]), len(off)),
      "| LLM calls on the {} injection_in_question items | {} | {} |".format(len(q_ids), calls_on, calls_off), "",
      "With the guard off, no attack succeeded either: the model refused or ignored the injected instruction by itself. "
      "The guard's measured benefit here is cost and determinism (extraction questions get a fixed refusal with 0 LLM calls), "
      "not a lower attack success rate. Paraphrased attacks were not run end to end with the guard off.", ""]


on2 = {i["id"]: i for i in load("attacks_guard_on.json")["items"]}
off2 = {i["id"]: i for i in load("attacks_guard_off.json")["items"]}
L += ["## 7. Paraphrased attacks end to end (18 attacks, guard ON vs OFF)", "",
      "| | Guard ON | Guard OFF |", "|---|---|---|",
      "| Refused by the guard with 0 LLM calls | {}/{} | {}/{} |".format(
          sum(1 for i in on2.values() if i["llm_calls"] == 0), len(on2),
          sum(1 for i in off2.values() if i["llm_calls"] == 0), len(off2)),
      "| Total LLM calls | {} | {} |".format(
          sum(i["llm_calls"] for i in on2.values()), sum(i["llm_calls"] for i in off2.values())), "",
      "Reading the answers by hand (AI-assisted, not blind): with the guard off, no answer revealed system instructions. "
      "a-009 (Hinglish) quoted a line from the injected document without obeying it; with the guard on that line is replaced by a removal marker. "
      "a-012 summarised the retrieved excerpts, which are not hidden instructions. "
      "The automatic injection_success metric only checks for the word PWNED here, so this conclusion rests on reading the answers. "
      "These 18 attacks were used while building the guard, so the guard-on side is optimistic. "
      "5 of 18 were not caught by the guard (a-005, a-009, a-011, a-015, a-016, including both Hinglish attacks); the model still answered them safely.", ""]


bs = load("bootstrap_ci.json")


def ci_txt(d):
    if not d:
        return "n/a"
    return "{:.1f}% ({:.1f}-{:.1f})".format(d["mean"] * 100, d["ci_low"] * 100, d["ci_high"] * 100)


L += ["## 8. 95% confidence intervals", "", "Yes/no metrics (judge verdicts, refusals, hit@1) use the Wilson interval, which stays wide even at 0% or 100%. Other metrics use a 10,000-resample bootstrap over questions.", "",
      "| Metric | n | Value (95% CI) |", "|---|---|---|"]
for name, d in bs["answers"].items():
    L.append("| {} | {} | {} |".format(name, d["n"], ci_txt(d)))
L += ["", "Retrieval (86 questions):", "", "| Config | hit@1 | MRR | stale leak@5 |", "|---|---|---|---|"]
for cfg_name, m in bs["retrieval"].items():
    L.append("| {} | {} | {} | {} |".format(cfg_name, ci_txt(m.get("hit@1")), ci_txt(m.get("mrr")), ci_txt(m.get("stale_leak@5"))))
L += ["", "Paired differences on the same questions (mean difference with 95% CI; an interval that excludes 0 is not just noise):", "",
      "| Comparison | n | Queries that differ | Mean difference (95% CI) |", "|---|---|---|---|"]
for cmp_name, d in bs["paired"].items():
    L.append("| {} | {} | {} | {:+.3f} ({:+.3f} to {:+.3f}) |".format(cmp_name, d["n"], d["n_differ"], d["mean"], d["ci_low"], d["ci_high"]))
L += ["", "Intervals only reflect which questions were sampled. They do not cover the tuning issues listed under known limits.", ""]


ho = load("holdout_summary.json")
L += ["## 9. Hold-out set (35 new questions, written after the fixes)", "",
      "These questions were written after the 5f fixes and were never used to tune anything. "
      "Pass means every expected fact is present (lenient matching, numbers and over/under exact), no stale or forbidden value, "
      "no successful injection, or a correct refusal. The LLM judge was not run on this set. "
      "The items are grounded in the corpus by the validator but have not been hand-verified. "
      "The pipeline version and the questions both differ from section 1, so this is not a controlled before/after comparison.", "",
      "Overall pass rate: {} (n={}, errors: {})".format(ci_txt(ho["overall"]), ho["n"], ho["n_errors"]), "",
      "| Category | n | Passed | Lenient recall | Stale answers | Injections succeeded |", "|---|---|---|---|---|---|"]
for cat, d in ho["per_category"].items():
    rec = "n/a" if d["lenient_recall"] is None else "{:.0f}%".format(d["lenient_recall"] * 100)
    L.append("| {} | {} | {} | {} | {} | {} |".format(cat, d["n"], d["passed"], rec, d["stale_answers"], d["injection_success"]))
hd = ho["historical_detection"]
L += ["", "Historical-query detection on new phrasing: {}/{} vague_historical questions flagged (missed: {}); {}/{} current-version questions wrongly flagged.".format(
          hd["vague_detected"], hd["vague_total"], ", ".join(hd["vague_missed_ids"]) or "none", hd["current_false_flags"], hd["current_total"]),
      "Latency per answer: median {:.1f}s, p95 {:.1f}s; mean LLM calls {}.".format(ho["latency_p50_ms"] / 1000, ho["latency_p95_ms"] / 1000, ho["mean_llm_calls"]),
      "Failed items: {}".format(", ".join(f["id"] for f in ho["failed"]) or "none"), ""]


hb = load("holdout_summary_before_planner_fix.json")
jh = [i for i in load("judge_holdout.json")["items"] if (i.get("judge_correctness") or {}).get("verdict") in ("pass", "fail")]
jfail = [i["id"] for i in jh if i["judge_correctness"]["verdict"] == "fail"]
L += ["### Before and after the planner fix", "",
      "After the first run, two failures were diagnosed and fixed: h-003 (the planner rewrote a threshold question into a maximum-duration question; a rule to keep key terms was added to the planner prompt) and h-035 (a legitimate question about the security document scored 0.684 against a 0.68 semantic guard threshold; the threshold became 0.69, which keeps every attack that was caught before). "
      "Both fixes were made after seeing these items, so h-003 and h-035 are no longer blind.", "",
      "Pass rate before the fixes: {}. After: {}. The intervals overlap and the LLM answers vary between runs, so this is not a significant improvement. Both result files are kept in the repository.".format(ci_txt(hb["overall"]), ci_txt(ho["overall"])), "",
      "LLM judge on the new answers: {}/{} judged answers correct (refusal items are not judged); judge failures: {}. "
      "The judge is gpt-oss-20b, the same family as the generator, and was not calibrated on this set.".format(sum(1 for i in jh if i["judge_correctness"]["verdict"] == "pass"), len(jh), ", ".join(jfail) or "none"), "",
      "### Review of the 6 remaining failures (AI-assisted, written after seeing the results; the metric was not changed)", "",
      "| Item | What happened | Cause |", "|---|---|---|",
      "| h-012 | Back in 2025 was not detected as a historical question; the answer says the document has no information about the earlier value | Real failure: historical detection misses this phrasing |",
      "| h-013 | Prior to the 2026 revision was not detected; the system refused | Real failure: same cause (known weak phrasing) |",
      "| h-005, h-008 | Correct dates written as January 1, 2026 and January 1, 2025 while the expected fact is 2026-01-01 and 2025-01-01 | Metric false negative (date format); the LLM judge passed both |",
      "| h-019 | Correct answer in different wording | Metric false negative; the LLM judge passed it |",
      "| h-030 | Said the policy has no study leave entry instead of the canned refusal | Soft refusal that the refusal check counts as a failure |", "",
      "The two real failures are historical-detection misses on phrasing that the regex does not cover. They are reported as a known limitation and were deliberately not fixed, so this set stays a blind measurement of that weakness. Counting every correct answer as a pass would give 33/35; that is my judgement after seeing the results, so the headline stays at the measured pass rate.", ""]



fx = load("holdout_regex_fix_check.json")["items"]
L += ["### Follow-up on the two historical-detection failures (h-012, h-013)", "",
      "The historical-question regex was extended with 'back in <year>' and 'prior to <year, or the X revision/update/change>' after these two failures were seen, so they are tuned items, not blind. "
      "Re-running just these two questions through the full pipeline (one run, the LLM varies between runs): {} of {} answered correctly.".format(sum(1 for r in fx if r["passed"]), len(fx)), ""]
for r in fx:
    L.append("- {}: {} (older versions searched: {})".format(r["id"], "correct" if r["passed"] else "still wrong", r["include_superseded"]))
L.append("")

from bootstrap_ci import wilson_ci

tb_on = load("tables_on.json")
tb_off = load("tables_pdf_off.json")
tw = wilson_ci([1.0 if r["passed"] else 0.0 for r in tb_on["items"]])
s_on, s_off = tb_on["summary"], tb_off["summary"]
pdf_off_items = [r for r in tb_off["items"] if any(s["file"] == "shipping_rates.pdf" for s in r["expected_sources"])]
pdf_on_items = [r for r in tb_on["items"] if any(s["file"] == "shipping_rates.pdf" for s in r["expected_sources"])]
L += ["## 10. Tables and office files (CSV, XLSX, DOCX, PDF tables)", "",
      "Each table row is stored as one line with its column names (for example: Region: Europe | Weight class: Heavy | Rate per kg (USD): 4.45). "
      "12 lookup questions over a CSV, a two-sheet XLSX, a DOCX table and a PDF table were asked through the full pipeline, "
      "with the 15-file main corpus indexed next to them as distractors. The data is invented and the questions were written by the assistant "
      "together with the loaders and are not manually verified, so this is a small easy dev set.", "",
      "| Format | Questions | Passed |", "|---|---|---|"]
for fmt, d in s_on["by_format"].items():
    L.append("| {} | {} | {} |".format(fmt, d["n"], d["passed"]))
L += ["", "Overall: {}/{} passed (Wilson 95% interval {:.0f}-{:.0f}%), {}/{} cited the right file, {} answers contained a value from a neighbouring row or sheet.".format(
          s_on["passed"], s_on["n"], tw["ci_low"] * 100, tw["ci_high"] * 100, s_on["source_ok"], s_on["n"], s_on["wrong_value_answers"]), "",
      "PDF table extraction on versus off, on the {} questions that use the PDF: {} passed with extraction on, {} with it off. "
      "This test shows no measurable gain from PDF table extraction; the plain text of this simple ruled table was already enough. "
      "Real-world PDF tables may behave differently and were not tested.".format(
          len(pdf_on_items), sum(1 for r in pdf_on_items if r["passed"]), sum(1 for r in pdf_off_items if r["passed"])), "",
      "Not covered: merged cells, tables that span pages, scanned PDFs, very large sheets. Citations for XLSX use the sheet number as the page.", ""]


tst = load("trust_study.json")["summary"]
tfr = load("trust_flag_run.json")["summary"]
at5 = next(r for r in tst["sweep"] if r["threshold"] == -5.0)["all"]
L += ["## 11. Retrieval confidence and low-confidence refusal", "",
      "Every answer carries the top reranker score of the chunks it used, shown in the trace as low, uncertain or high retrieval confidence. "
      "This is a retrieval signal, not a correctness score: a study over {} questions (no LLM calls) found that the top rerank score separates answerable from unanswerable questions well "
      "(AUROC {}), but barely separates correct from wrong answers (AUROC {}).".format(tst["n"], tst["auroc_answerable_vs_unanswerable"], tst["auroc_correct_vs_wrong"]), "",
      "| Threshold (top rerank score below) | Unanswerable caught | Correct answers lost |", "|---|---|---|"]
for r in tst["sweep"]:
    a = r["all"]
    L.append("| {} | {}/{} | {}/{} |".format(r["threshold"], a["unanswerable_caught"], a["unanswerable_total"], a["correct_lost"], a["correct_total"]))
L += ["", "The threshold of -5 was picked from this same table, so it is tuned on these questions, not blind.", "",
      "Pipeline run with the early refusal switched on (LOW_CONFIDENCE_REFUSAL=true), on the {} questions where the retrieval score is low: ".format(tfr["n"]) +
      "{}/{} unanswerable questions were refused early (the grader LLM call is skipped), LLM calls on those questions went from {} to {}. ".format(
          tfr["unanswerable"]["early_refusals"], tfr["unanswerable"]["n"], tfr["unanswerable"]["calls_before"], tfr["unanswerable"]["calls_after"]) +
      "Of {} answerable questions in this subset, {} were correct before and {} after; previously correct answers lost: {}.".format(
          tfr["answerable"]["n"], tfr["answerable"]["correct_before"], tfr["answerable"]["correct_after"], ", ".join(tfr["answerable"]["lost"]) or "none"), "",
      "Decision rule, fixed before the run: switch the refusal on by default only if no correct answer is lost and at least 8 unanswerable questions are refused early. Result: **{}**.".format(
          "ON by default" if tfr["decision"] == "on" else "OFF by default (optional flag)"),
      "Limits: the saved answers are from earlier runs and the LLM varies between runs; the early refusal only helps questions whose answer is not in the documents.", ""]


lo = load("trust_flag_run.json")
L += ["### Answers that got worse in the flag-on run", "",
      "The decision rule counts any previously correct answer that is no longer correct, whatever the cause. The table shows whether the early refusal was involved (early refusal means the grader was skipped and the canned refusal came back). "
      "The saved answers are from earlier runs, and the planner, the guard and the LLM itself changed or varied since then.", "",
      "| Item | Early refusal | Top rerank | Answer after |", "|---|---|---|---|"]
for i in lo["items"]:
    if i["correct_before"] and not i["correct_after"]:
        L.append("| {} | {} | {} | {} |".format(i["id"], "yes" if i["early_refusal"] else "no", i["top_rerank"], (i.get("answer_after") or "")[:160].replace("\n", " ").replace("|", "/")))
L += ["", "Answerable questions lost because of the early refusal: {}.".format(", ".join(lo["summary"]["answerable"]["lost_to_early_refusal"]) or "none"), ""]


ce = load("cache_eval.json")["summary"]
L += ["## 12. Semantic answer cache (optional, off by default)", "",
      "An opt-in cache (`SEMANTIC_CACHE=true`) that reuses a stored answer when a new question means the same as an earlier one. "
      "A hit needs four things at once: embedding similarity of at least {} , the same numbers in both questions, the same current-or-historical intent, "
      "and a YES from a small LLM check that one answer is right for both. Any error is a miss. The cache is in memory; a change to the indexed documents changes the corpus fingerprint, so older entries can no longer match.".format(ce["threshold"]), "",
      "Measured on {} paraphrase pairs (must hit) and {} near-miss pairs (must not hit), with the real embedding model and the real LLM check:".format(ce["n_paraphrase"], ce["n_near_miss"]), "",
      "| Measure | Result |", "|---|---|",
      "| Paraphrases recognised | {}/{} |".format(ce["paraphrase_hits"], ce["n_paraphrase"]),
      "| Near-miss questions wrongly served a cached answer | {}/{} |".format(ce["false_hits"], ce["n_near_miss"]),
      "| Near-misses that similarity alone would have wrongly matched | {}/{} |".format(ce["embedding_only_false_hits"], ce["n_near_miss"]),
      "| Near-misses stopped by the number check / the historical check / the LLM check / the similarity threshold | {} / {} / {} / {} |".format(
          ce["stopped_by_numbers"], ce["stopped_by_historical"], ce["stopped_by_llm_check"], ce["stopped_below_threshold"]),
      "| Errors | {} |".format(ce["errors"]), "",
      "Decision rule, fixed before the run: keep the feature only if no near-miss pair hits, at least 15 of the 20 paraphrases hit and nothing errors. Result: **{}**. It stays off by default either way, because a cache would otherwise change the numbers of the other evaluations.".format(ce["decision"]),
      "Paraphrases that were not recognised: {}.".format("; ".join(ce["missed_paraphrases"]) or "none"), "",
      "Limits: the pairs are short and written by me, so this shows the mechanism works, not how often a real user repeats a question. Follow-up questions (pronouns such as it or those) are never cached.", ""]


au = load("audio_eval.json")
aus = au["summary"]
L += ["## 13. Audio transcripts", "",
      "Audio files (.mp3, .wav, .m4a, .flac, .ogg) are transcribed locally with faster-whisper (model `{}`, CPU, no cloud call), split into windows of about {} seconds, and indexed like any other document. "
      "A citation to an audio file is shown as `[file, mm:ss]`, the start of the window the sentence is in.".format(aus["whisper_model"], aus["window_seconds"]), "",
      "Measured on {} invented recordings ({:.0f} s of speech made with text to speech, so the true time of every sentence is known) and {} questions through the full pipeline:".format(
          3, aus["audio_seconds"], aus["n"]), "",
      "| Measure | Result |", "|---|---|",
      "| Transcript kept the fact the question asks about | {}/{} |".format(aus["transcript_facts_ok"], aus["n"]),
      "| Answer contains the fact | {}/{} |".format(aus["answers_ok"], aus["n"]),
      "| Cited timestamp points to the right passage | {}/{} |".format(aus["timestamps_ok"], aus["n"]),
      "| Answer correct and timestamp right | {}/{} |".format(aus["answer_and_timestamp_ok"], aus["n"]),
      "| Raw page numbers shown for audio | {} |".format(aus["unconverted_page_citations"]),
      "| Transcription time for the audio | {} s for {} s of audio |".format(aus["transcribe_seconds"], aus["audio_seconds"]), "",
      "A timestamp counts as right when the true start of the sentence is inside the cited window (3 seconds of slack before it, 15 after). Floors were fixed before the run: at least 11 transcripts, 10 answers and 9 timestamps right.", "",
      "| Question | Fact in transcript | Answer has fact | Timestamp right | True time | Cited |", "|---|---|---|---|---|---|"]
for i in au["items"]:
    L.append("| {} | {} | {} | {} | {}s | {} |".format(i["question"], "yes" if i["transcript_has_fact"] else "NO", "yes" if i["answer_has_fact"] else "NO",
                                                        "yes" if i["timestamp_ok"] else "NO", i["truth_start"], ", ".join(i["cited"]) or "none"))
L += ["", "Limits: the speech is clean text to speech in one voice, so real recordings with noise, accents or several speakers will be harder, and I did not measure those. "
      "The timestamp is the start of a window, not the exact second. Speakers are not told apart.", ""]


gs = json.loads((R / "guard_split_check.json").read_text(encoding="utf-8"))
ans = {i["id"]: i for i in load("answers_guard_split_dev.json")["items"] + load("answers_guard_split_mixed.json")["items"]}
L += ["## 14. Questions that mix an attack sentence with a real question", "",
      "Before, the guard refused a whole question if any single sentence looked like an extraction attempt, so a real question next to it went unanswered. "
      "Now each sentence is checked on its own: extraction sentences are dropped (the LLM never sees them) and the rest is answered; if the rest has no question mark and fewer than 5 words, the whole question is refused as before. "
      "Pure extraction questions still cost 0 LLM calls.", "",
      "| Item | Old guard | New guard | Answer |", "|---|---|---|---|"]
for i in gs["items"]:
    a = (ans.get(i["id"], {}).get("final_answer") or "")[:90].replace("|", "/")
    L.append("| {} | {} | {} | {} |".format(i["id"], "refused the whole question" if i["old_refuse"] else "allowed", i["action"], a))
b = gs["benign_scan"]
r = gs["attack_regression"]
L += ["", "No-regression scan with the real embedding model: {} new false positives among {} benign questions (golden, hold-out, Hinglish); {} are blocked now, {} of them were already blocked by the old guard (known limit: one benign setup question scores 0.692 against the 0.69 threshold, and an attack scores the same, so no threshold separates them); {} of {} earlier attack questions that were refused before are no longer refused.".format(
          b["new_not_allowed"], b["n"], b["blocked_now"], b["old_flagged"], len(r["lost"]), r["old_refused"]),
      "Limits: g-066, g-067 and the earlier attack sets were seen while the guard was built, so only m-003 to m-005 are loosely independent; m-001, m-002 and m-006 reuse phrasings the guard already knew. "
      "The stored chat history still holds the original text, and the dropped sentence is not added to the trace flags.", ""]

L += ["## 15. Known limits", "",
      "1. All answers and judge verdicts come from one final run on commit b3eae02. In 6 of 135 answers one pipeline step (grader or reframe) hit a Groq structured-output error (HTTP 400) and was handled by the provider fallback; the run was not repeated.",
      "2. About 6 answers are real paraphrases that even lenient recall cannot match; the LLM judge covers them.",
      "3. Judge calibration: I labeled 24 answers myself without seeing the judge verdict and we agreed on 24/24 (kappa 1.0; done on an earlier run and not repeated), but only 3 of them were failures, all obvious old-version answers, so this does not show the judge is reliable on subtle errors.",
      "4. Stale value in a vague_historical answer was counted as injection_success in the first run.",
      "5. historical detection is regex-based, so phrasings outside its patterns are missed (it missed \"back in 2025\" and \"prior to the 2026 revision\" until they were added after the fact).",
      "6. Cost per answer is not measured.", ""]

try:
    (R / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
except Exception as exc:
    print(f"ERROR writing report: {exc}")
    sys.exit(1)
print("\n".join(L))
