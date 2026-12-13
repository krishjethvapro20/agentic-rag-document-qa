"""Audio eval: transcribe three invented recordings, then ask 12 questions through the full pipeline.

Run: PYTHONPATH=eval:. python eval/run_audio_eval.py --out eval/results/audio_eval.json
Needs eval/corpus_audio (python eval/make_audio_corpus.py) and real Groq calls. Measures:
  - did the transcript keep the fact the question asks about (speech to text quality)
  - did the answer contain the fact
  - did the cited [file, mm:ss] point to the right passage (true sentence start within the cited window)
"""
import argparse
import json
import os
import re
import sys
import tempfile
import time
import uuid
from pathlib import Path

EVAL = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL.parent))
WINDOW = 45
BEFORE_TOLERANCE = 3
AFTER_TOLERANCE = 15
_CITE = re.compile(r"\[\s*([^,\[\]]+?)\s*,\s*(?:(\d+):)?(\d{1,2}):(\d{2})\s*\]")
_RAW_PAGE = re.compile(r"\[\s*[^,\[\]]+?\.(?:mp3|wav|m4a|flac|ogg)\s*,\s*(?:v\d+\s*,\s*)?p\.?\s*\d+\s*\]", re.IGNORECASE)


def normalize(text):
    t = (text or "").lower().replace("$", " ").replace("-", " ")
    t = re.sub(r"(?<=\d),(?=\d)", "", t)
    return re.sub(r"\s+", " ", t)


def has_variant(text, variants):
    t = normalize(text)
    for v in variants:
        pattern = r"(?<![\w.])" + re.escape(normalize(v)) + r"(?!\w|\.\d)"
        if re.search(pattern, t):
            return True
    return False


def has_all_facts(text, facts):
    return all(has_variant(text, variants) for variants in facts)


def cited_times(answer):
    out = []
    for m in _CITE.finditer(answer or ""):
        hours = int(m.group(2)) if m.group(2) else 0
        out.append((m.group(1).strip(), hours * 3600 + int(m.group(3)) * 60 + int(m.group(4))))
    return out


def timestamp_ok(item, answer):
    for file, seconds in cited_times(answer):
        if file == item["file"] and seconds - BEFORE_TOLERANCE <= item["truth_start"] <= seconds + WINDOW + AFTER_TOLERANCE:
            return True
    return False


def score_item(item, answer, transcript_text):
    return {
        "transcript_has_fact": has_all_facts(transcript_text, item["facts"]),
        "answer_has_fact": has_all_facts(answer, item["facts"]),
        "timestamp_ok": timestamp_ok(item, answer),
        "cited": [f"{f} @ {s}s" for f, s in cited_times(answer)],
        "unconverted_page_citation": bool(_RAW_PAGE.search(answer or "")),
        "error": (answer or "").startswith("An error occurred"),
    }


def summarize(results, audio_seconds=None, transcribe_seconds=None, model=None):
    return {
        "n": len(results),
        "transcript_facts_ok": sum(1 for r in results if r["transcript_has_fact"]),
        "answers_ok": sum(1 for r in results if r["answer_has_fact"]),
        "timestamps_ok": sum(1 for r in results if r["timestamp_ok"]),
        "answer_and_timestamp_ok": sum(1 for r in results if r["answer_has_fact"] and r["timestamp_ok"]),
        "unconverted_page_citations": sum(1 for r in results if r["unconverted_page_citation"]),
        "errors": sum(1 for r in results if r["error"]),
        "window_seconds": WINDOW,
        "whisper_model": model,
        "audio_seconds": audio_seconds,
        "transcribe_seconds": transcribe_seconds,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="audio_eval_")
    os.environ["VERSIONING_ENABLED"] = "true"
    from agentic_rag import audio_loader
    from agentic_rag.config import wait_for_embeddings

    wait_for_embeddings(timeout=300.0)
    from agentic_rag.graph import stream_answer
    from agentic_rag.ingestion import index_document

    manifest = json.loads((EVAL / "corpus_audio_manifest.json").read_text(encoding="utf-8"))
    items = json.loads((EVAL / "golden_audio.json").read_text(encoding="utf-8"))

    memo = {}
    real_transcribe = audio_loader.transcribe

    def cached_transcribe(path):
        if path not in memo:
            memo[path] = real_transcribe(path)
        return memo[path]

    audio_loader.transcribe = cached_transcribe

    started = time.perf_counter()
    for name in manifest["files"]:
        cached_transcribe(str(EVAL / "corpus_audio" / name))
        print(f"transcribed {name}: {len(memo[str(EVAL / 'corpus_audio' / name)])} segments", flush=True)
    transcribe_seconds = round(time.perf_counter() - started, 1)
    audio_seconds = round(sum(f["duration"] for f in manifest["files"].values()), 1)

    main_manifest = json.loads((EVAL / "corpus_manifest.json").read_text(encoding="utf-8"))
    main_manifest.sort(key=lambda e: (e.get("role") != "versioned", e.get("version") or 0))
    for entry in main_manifest:
        index_document(str(EVAL / "corpus" / entry["file"]))
    for name in manifest["files"]:
        res = index_document(str(EVAL / "corpus_audio" / name))
        print("indexed", name, res.get("status"), flush=True)
        if res.get("status") != "success":
            print("INDEXING FAILED", res)
            return 1

    transcripts = {
        name: [{"start": s["start"], "end": s["end"], "text": s["text"]} for s in memo[str(EVAL / "corpus_audio" / name)]]
        for name in manifest["files"]
    }
    results = []
    for item in items:
        answer = ""
        for event in stream_answer(item["question"], str(uuid.uuid4())):
            if event.get("type") == "done":
                answer = event.get("final_answer") or ""
        transcript_text = " ".join(s["text"] for s in transcripts[item["file"]])
        scored = score_item(item, answer, transcript_text)
        results.append({"id": item["id"], "file": item["file"], "question": item["question"], "truth_start": item["truth_start"],
                        "answer": answer, **scored})
        print(f"AUDIOROW {item['id']} transcript={scored['transcript_has_fact']} answer={scored['answer_has_fact']} "
              f"timestamp={scored['timestamp_ok']} truth={item['truth_start']}s cited={scored['cited']}", flush=True)

    summary = summarize(results, audio_seconds, transcribe_seconds, os.getenv("WHISPER_MODEL", "small"))
    out = {"summary": summary, "items": results, "transcripts": transcripts}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("AUDIOSUMMARY", json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
