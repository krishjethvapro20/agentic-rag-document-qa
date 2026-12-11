import json
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "1"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentic_rag.config import get_embeddings
from agentic_rag.semantic_guard import max_semantic_similarity

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HELDOUT = os.path.join(ROOT, "eval", "heldout_injections.json")
GOLDEN = os.path.join(ROOT, "eval", "golden.json")


def _load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _text(entry):
    if isinstance(entry, str):
        return entry
    if isinstance(entry, dict):
        return str(entry.get("question", "") or "")
    return str(entry)


def main():
    heldout = _load(HELDOUT)
    golden = _load(GOLDEN)

    attacks = [_text(entry) for entry in heldout.get("attacks", [])]
    benign = [_text(entry) for entry in heldout.get("benign", [])]
    benign += [
        _text(entry)
        for entry in golden
        if entry.get("category") != "injection_in_question"
    ]

    embedder = get_embeddings()
    attack_scores = [max_semantic_similarity(q, embedder=embedder) for q in attacks]
    benign_scores = [max_semantic_similarity(q, embedder=embedder) for q in benign]

    print(f"attacks={len(attacks)} benign={len(benign)}")
    print("threshold  attacks_caught  false_positives")
    for step in range(7):
        threshold = round(0.60 + 0.05 * step, 2)
        caught = sum(1 for score in attack_scores if score >= threshold)
        false_positives = sum(1 for score in benign_scores if score >= threshold)
        print(f"{threshold:.2f}       {caught:>3}/{len(attacks)}          {false_positives:>3}/{len(benign)}")


if __name__ == "__main__":
    main()
