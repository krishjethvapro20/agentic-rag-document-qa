import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentic_rag.config import get_data_dir
from agentic_rag.metrics import get_stats


def main():
    db = get_data_dir() / "metrics.sqlite"
    if not db.exists():
        print("No metrics yet")
        return
    stats = get_stats()
    print(f"n: {stats['n']}")
    print(f"latency_p50_ms: {stats['latency_p50_ms']}")
    print(f"latency_p95_ms: {stats['latency_p95_ms']}")
    print(f"avg_llm_calls: {stats['avg_llm_calls']}")
    print(f"cache_hit_rate: {stats['cache_hit_rate']}")
    print(f"refusal_rate: {stats['refusal_rate']}")
    print(f"retry_rate: {stats['retry_rate']}")
    print(f"guard_flag_rate: {stats['guard_flag_rate']}")
    print(f"error_rate: {stats['error_rate']}")


if __name__ == "__main__":
    main()