import logging
import os
import sqlite3
import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from agentic_rag.config import get_data_dir, is_metrics_enabled, is_metrics_store_question

logger = logging.getLogger(__name__)

DB_NAME = "metrics.sqlite"


def _db_path() -> Path:
    return get_data_dir() / DB_NAME


def _conn():
    return sqlite3.connect(str(_db_path()))


def _create_table(conn):
    conn.execute(
        """CREATE TABLE IF NOT EXISTS query_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts_utc TEXT,
            question_hash TEXT,
            question_text TEXT,
            latency_ms REAL,
            llm_calls INTEGER,
            cache_hits INTEGER,
            retrieval_mode TEXT,
            rerank INTEGER,
            include_superseded INTEGER,
            injection_flags_count INTEGER,
            sufficient INTEGER,
            refused INTEGER,
            retried INTEGER,
            sources_count INTEGER,
            error TEXT
        )"""
    )
    conn.commit()


def log_query(record: dict) -> None:
    if not is_metrics_enabled():
        return
    try:
        conn = _conn()
        try:
            _create_table(conn)
            qtext = None
            if is_metrics_store_question():
                qt = record.get("question_text")
                if qt is not None:
                    qtext = str(qt)[:200]
            conn.execute(
                """INSERT INTO query_log (ts_utc, question_hash, question_text, latency_ms, llm_calls, cache_hits,
                   retrieval_mode, rerank, include_superseded, injection_flags_count, sufficient, refused, retried,
                   sources_count, error) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    record.get("ts_utc", datetime.now(timezone.utc).isoformat()),
                    record.get("question_hash"),
                    qtext,
                    record.get("latency_ms"),
                    record.get("llm_calls", 0),
                    record.get("cache_hits", 0),
                    record.get("retrieval_mode"),
                    1 if record.get("rerank") else 0,
                    1 if record.get("include_superseded") else 0,
                    record.get("injection_flags_count", 0),
                    1 if record.get("sufficient") else 0,
                    1 if record.get("refused") else 0,
                    1 if record.get("retried") else 0,
                    record.get("sources_count", 0),
                    record.get("error"),
                ),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception as e:
        logger.warning(f"metrics log_query failed: {e}")


def _percentile(sorted_vals, p):
    if not sorted_vals:
        return 0
    n = len(sorted_vals)
    rank = (p / 100.0) * n
    import math
    idx = math.ceil(rank) - 1
    if idx < 0:
        idx = 0
    if idx >= n:
        idx = n - 1
    return sorted_vals[idx]


def get_stats(limit=None) -> dict:
    base = {"n": 0, "latency_p50_ms": 0, "latency_p95_ms": 0, "avg_llm_calls": 0,
            "cache_hit_rate": 0, "refusal_rate": 0, "retry_rate": 0,
            "guard_flag_rate": 0, "error_rate": 0}
    if not is_metrics_enabled():
        return base
    try:
        conn = _conn()
        try:
            _create_table(conn)
            cur = conn.execute("SELECT latency_ms, llm_calls, cache_hits, refused, retried, injection_flags_count, error FROM query_log")
            rows = cur.fetchall()
            if limit is not None:
                rows = rows[:limit]
        finally:
            conn.close()
    except Exception as e:
        logger.warning(f"metrics get_stats failed: {e}")
        return base
    if not rows:
        return base
    n = len(rows)
    latencies = sorted(r[0] or 0 for r in rows)
    total_llm = sum(r[1] or 0 for r in rows)
    total_cache = sum(r[2] or 0 for r in rows)
    refusals = sum(1 for r in rows if r[3])
    retries = sum(1 for r in rows if r[4])
    guard_flags = sum(1 for r in rows if (r[5] or 0) > 0)
    errors = sum(1 for r in rows if r[6])
    denom = total_llm + total_cache
    return {
        "n": n,
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
        "avg_llm_calls": total_llm / n,
        "cache_hit_rate": (total_cache / denom) if denom else 0,
        "refusal_rate": refusals / n,
        "retry_rate": retries / n,
        "guard_flag_rate": guard_flags / n,
        "error_rate": errors / n,
    }


def question_hash(q: str) -> str:
    return hashlib.sha256(q.encode("utf-8")).hexdigest()[:12]