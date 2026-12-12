"""95% confidence intervals over questions (no LLM, no network).

Yes/no metrics use the Wilson interval, which is never zero-width at 0% or 100%.
Other metrics and paired differences use a percentile bootstrap over questions.

Run: PYTHONPATH=eval:. python eval/bootstrap_ci.py
"""
import json
import math
import random
import sys
from pathlib import Path

from lenient_recall import recall_lenient

R = Path("eval/results")
N_BOOT = 10000
Z = 1.959964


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
    return {"n": n, "mean": round(sum(vals) / n, 4), "ci_low": round(low, 4),
            "ci_high": round(high, 4), "method": "bootstrap"}


def wilson_ci(values):
    vals = [float(v) for v in values]
    if not vals:
        return None
    n = len(vals)
    p = sum(vals) / n
    denom = 1 + Z * Z / n
    center = (p + Z * Z / (2 * n)) / denom
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / denom
    return {"n": n, "mean": round(p, 4), "ci_low": round(max(0.0, center - half), 4),
            "ci_high": round(min(1.0, center + half), 4), "method": "wilson"}


def interval(values):
    vals = [float(v) for v in values]
    if not vals:
        return None
    if all(v in (0.0, 1.0) for v in vals):
        return wilson_ci(vals)
    return bootstrap_ci(vals)


def paired_ci(items_a, items_b, metric):
    da = {i["id"]: i.get(metric) for i in items_a}
    db = {i["id"]: i.get(metric) for i in items_b}
    ids = [k for k in da if da[k] is not None and db.get(k) is not None]
    diffs = [da[k] - db[k] for k in ids]
    ci = bootstrap_ci(diffs)
    if ci is None:
        return None
    ci["n_differ"] = sum(1 for d in diffs if abs(d) > 1e-12)
    return ci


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
        "LLM judge correctness (judged items only)": interval(
            [1.0 if i["judge_correctness"].get("verdict") == "pass" else 0.0 for i in judged]),
        "LLM judge faithfulness (judged items only)": interval(
            [1.0 if i["judge_faithfulness"].get("verdict") == "pass" else 0.0 for i in faith]),
        "Fact recall, lenient": interval([recall_lenient(i["expected_facts"], i["final_answer"]) for i in judge]),
        "Citation precision": interval([i["citation_precision"] for i in judge]),
        "Refusal accuracy": interval([1.0 if i["refusal_correct"] else 0.0 for i in judge]),
    }
    retrieval = {}
    for name, cfg in configs.items():
        retrieval[name] = {}
        for metric in ("hit@1", "mrr", "stale_leak@5"):
            vals = [i[metric] for i in cfg["items"] if i.get(metric) is not None]
            retrieval[name][metric] = interval(vals)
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
        print(f"{name}: {d['mean']:.3f} (95% CI {d['ci_low']:.3f} to {d['ci_high']:.3f}, n={d['n']}, {d['method']})")
    for cfg_name, m in retrieval.items():
        for metric, d in m.items():
            print(f"retrieval {cfg_name} {metric}: {d['mean']:.3f} ({d['ci_low']:.3f} to {d['ci_high']:.3f}, {d['method']})")
    for name, d in paired.items():
        print(f"{name}: {d['mean']:+.3f} (95% CI {d['ci_low']:+.3f} to {d['ci_high']:+.3f}, n={d['n']}, queries that differ={d['n_differ']})")


if __name__ == "__main__":
    main()
