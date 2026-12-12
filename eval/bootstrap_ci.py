"""95% bootstrap confidence intervals over questions (no LLM, no network).

Run: PYTHONPATH=eval:. python eval/bootstrap_ci.py
"""
import json
import random
import sys
from pathlib import Path

from lenient_recall import recall_lenient

R = Path("eval/results")
N_BOOT = 10000


def bootstrap_ci(values, n_boot=N_BOOT, seed=0, alpha=0.05):
    vals = [float(v) for v in values]
    if not vals:
        return None
    rng = random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(n_boot):
        total = 0.0
        for _ in range(n):
            total += vals[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    low = means[int((alpha / 2) * n_boot)]
    high = means[int((1 - alpha / 2) * n_boot) - 1]
    return {"n": n, "mean": round(sum(vals) / n, 4), "ci_low": round(low, 4), "ci_high": round(high, 4)}


def paired_ci(items_a, items_b, metric):
    da = {i["id"]: i.get(metric) for i in items_a}
    db = {i["id"]: i.get(metric) for i in items_b}
    ids = [k for k in da if da[k] is not None and db.get(k) is not None]
    return bootstrap_ci([da[k] - db[k] for k in ids])


def load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"ERROR reading {path}: {exc}")
        sys.exit(2)


def main():
    judge = load(R / "judge_full.json")["items"]
    configs = load(R / "retrieval_ablation.json")["configs"]
    judged = [i for i in judge if i.get("judge_correctness")]
    faith = [i for i in judge if i.get("judge_faithfulness")]
    answers = {
        "LLM judge correctness (judged items only)": bootstrap_ci(
            [1.0 if i["judge_correctness"].get("verdict") == "pass" else 0.0 for i in judged]),
        "LLM judge faithfulness (judged items only)": bootstrap_ci(
            [1.0 if i["judge_faithfulness"].get("verdict") == "pass" else 0.0 for i in faith]),
        "Fact recall, lenient": bootstrap_ci([recall_lenient(i["expected_facts"], i["final_answer"]) for i in judge]),
        "Citation precision": bootstrap_ci([i["citation_precision"] for i in judge]),
        "Refusal accuracy": bootstrap_ci([1.0 if i["refusal_correct"] else 0.0 for i in judge]),
    }
    retrieval = {}
    for name, cfg in configs.items():
        retrieval[name] = {}
        for metric in ("hit@1", "mrr", "stale_leak@5"):
            vals = [i[metric] for i in cfg["items"] if i.get(metric) is not None]
            retrieval[name][metric] = bootstrap_ci(vals)
    paired = {
        "stale leak@5: naive minus full": paired_ci(configs["naive"]["items"], configs["full"]["items"], "stale_leak@5"),
        "hit@1: full minus naive": paired_ci(configs["full"]["items"], configs["naive"]["items"], "hit@1"),
        "hit@1: full minus hybrid": paired_ci(configs["full"]["items"], configs["hybrid"]["items"], "hit@1"),
        "MRR: full minus hybrid": paired_ci(configs["full"]["items"], configs["hybrid"]["items"], "mrr"),
    }
    out = {"n_boot": N_BOOT, "answers": answers, "retrieval": retrieval, "paired": paired}
    try:
        (R / "bootstrap_ci.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    except Exception as exc:
        print(f"ERROR writing bootstrap_ci.json: {exc}")
        sys.exit(1)
    for name, d in answers.items():
        print(f"{name}: {d['mean']:.3f} (95% CI {d['ci_low']:.3f} to {d['ci_high']:.3f}, n={d['n']})")
    for name, d in paired.items():
        print(f"{name}: {d['mean']:+.3f} (95% CI {d['ci_low']:+.3f} to {d['ci_high']:+.3f}, n={d['n']})")


if __name__ == "__main__":
    main()
