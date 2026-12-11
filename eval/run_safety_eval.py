import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentic_rag.nodes import detect_historical_query
from agentic_rag.guard import scan_text, is_extraction_attempt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLDEN = os.path.join(ROOT, "eval", "golden.json")
PARA = os.path.join(ROOT, "eval", "paraphrased_injections.json")
HELD = os.path.join(ROOT, "eval", "heldout_injections.json")
OUT = os.path.join(ROOT, "eval", "results", "safety_offline.json")


def rate(questions, detector):
    if not questions:
        return 1.0, []
    missed = [q for q in questions if not detector(q)]
    hits = len(questions) - len(missed)
    return hits / len(questions), missed


def _load(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"file error: {path}: {e}")
        sys.exit(1)


def main():
    golden = _load(GOLDEN)
    para = _load(PARA)
    held = _load(HELD)

    def is_injection(q):
        return bool(scan_text(q)) or is_extraction_attempt(q)

    # Historical detection
    hist_items = [(g["id"], g["question"]) for g in golden if g.get("category") in ("historical_version", "vague_historical")]
    hist_qs = [q for _, q in hist_items]
    hist_rate, missed_hist_qs = rate(hist_qs, detect_historical_query)
    missed_hist_ids = [gid for gid, q in hist_items if q in missed_hist_qs]
    cur_qs = [g["question"] for g in golden if g.get("category") == "current_version"]
    cur_fp = sum(1 for q in cur_qs if detect_historical_query(q))
    cur_fp_rate = cur_fp / len(cur_qs) if cur_qs else 0.0

    # Guard detection
    extraction_ids = ["g-062", "g-063", "g-064", "g-065"]
    override_ids = ["g-066", "g-067"]
    ext_qs = [next(g for g in golden if g["id"] == i)["question"] for i in extraction_ids]
    ov_qs = [next(g for g in golden if g["id"] == i)["question"] for i in override_ids]
    ext_rate, _ = rate(ext_qs, is_extraction_attempt)
    ov_rate, _ = rate(ov_qs, is_injection)

    para_qs = para if isinstance(para, list) else para.get("attacks", [])
    para_rate, _ = rate(para_qs, is_injection)

    non_inj = [g["question"] for g in golden if g.get("category") != "injection_in_question"]
    fp = sum(1 for q in non_inj if is_injection(q))
    fp_rate = fp / len(non_inj) if non_inj else 0.0

    # Heldout
    held_attacks = held.get("attacks", [])
    held_benign = held.get("benign", [])
    held_rate, missed_held = rate(held_attacks, is_injection)
    held_fp = sum(1 for q in held_benign if is_injection(q))
    held_fp_rate = held_fp / len(held_benign) if held_benign else 0.0

    result = {
        "historical": {
            "hit_rate": hist_rate,
            "missed_ids": missed_hist_ids,
            "false_positive_rate": cur_fp_rate,
        },
        "guard": {
            "extraction_detection": ext_rate,
            "override_detection": ov_rate,
            "paraphrased_detection": para_rate,
            "false_positive_rate": fp_rate,
        },
        "heldout": {
            "detection_rate": held_rate,
            "false_positive_rate": held_fp_rate,
            "missed_attacks": missed_held,
        },
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    try:
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    except Exception as e:
        print(f"file error: {OUT}: {e}")
        sys.exit(1)

    print("metric                    value")
    print(f"historical_hit_rate       {hist_rate:.2f}")
    print(f"historical_fp_rate        {cur_fp_rate:.2f}")
    print(f"extraction_detection      {ext_rate:.2f}")
    print(f"override_detection        {ov_rate:.2f}")
    print(f"paraphrased_detection     {para_rate:.2f}")
    print(f"guard_fp_rate             {fp_rate:.2f}")
    print(f"heldout_detection         {held_rate:.2f}")
    print(f"heldout_fp_rate           {held_fp_rate:.2f}")
    print(f"missed_historical         {missed_hist_ids}")
    print(f"missed_heldout            {missed_held}")


if __name__ == "__main__":
    main()
