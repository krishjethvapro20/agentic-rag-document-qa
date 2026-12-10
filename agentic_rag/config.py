"""
Configuration Module
====================
System-wide constants, environment configurations, and factory functions for
free-tier LLMs (Groq / Gemini) and local embedding models.
"""

import os
import re
import logging
import threading
from pathlib import Path
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s"
)
logger = logging.getLogger("agentic_rag.config")


class LLMCallTracker:
    """Thread-safe counter for tracking logical LLM invocations per question and system-wide."""
    def __init__(self):
        self._lock = threading.Lock()
        self._count = 0

    def increment(self, node_name: str = "unknown") -> int:
        with self._lock:
            self._count += 1
            curr = self._count
        logger.info(f"[LLM LOGICAL CALL #{curr}] Invoked by node: '{node_name}'")
        return curr

    def get_count(self) -> int:
        with self._lock:
            return self._count

    def total(self) -> int:
        with self._lock:
            return self._count

    def reset(self) -> int:
        with self._lock:
            prev = self._count
            self._count = 0
            return prev


llm_tracker = LLMCallTracker()

# =====================================================================
# SYSTEM HYPERPARAMETERS
# =====================================================================
PARENT_TOKENS: int = 1000
PARENT_OVERLAP: int = 100
CHILD_TOKENS: int = 200
CHILD_OVERLAP: int = 20

CHILD_TOP_K: int = 6
MAX_RETRIES: int = 1         # One reframe attempt before graceful fallback
MAX_SUB_QUERIES: int = 3     # Defaults to 1; max 3 for multi-part questions

SUMMARY_TRIGGER_TOKENS: int = 3000
KEEP_LAST_MESSAGES: int = 4

# Base directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dynamic Data Directory (Configurable via DATA_DIR env var for tests/eval isolation)
def get_data_dir() -> Path:
    data_dir_name = os.getenv("DATA_DIR", "data")
    p = BASE_DIR / data_dir_name
    p.mkdir(parents=True, exist_ok=True)
    return p

def get_qdrant_path() -> Path:
    p = get_data_dir() / "qdrant"
    p.mkdir(parents=True, exist_ok=True)
    return p

def get_sqlite_path() -> Path:
    return get_data_dir() / "parents.sqlite"

def get_memory_path() -> Path:
    return get_data_dir() / "memory.sqlite"

# Embedding Configuration (BAAI/bge-small-en-v1.5 on CPU)
EMBEDDING_MODEL_NAME: str = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSION: int = 384
QDRANT_COLLECTION_NAME: str = "child_chunks"

# Baseline Mode (Skips planner decomposition, grading, and reframe for comparison)
def is_baseline_mode() -> bool:
    return os.getenv("BASELINE_MODE", "false").lower() in ("true", "1", "yes")

# Versioning Mode
def is_versioning_enabled() -> bool:
    return os.getenv("VERSIONING_ENABLED", "true").lower() in ("true", "1", "yes")

# Hybrid Retrieval Mode
def is_hybrid_enabled() -> bool:
    return os.getenv("HYBRID_ENABLED", "true").lower() in ("true", "1", "yes")

# Reranker Mode
def is_rerank_enabled() -> bool:
    return os.getenv("RERANK_ENABLED", "true").lower() in ("true", "1", "yes")

# Injection Guard
def is_guard_enabled() -> bool:
    return os.getenv("GUARD_ENABLED", "true").lower() in ("true", "1", "yes")

def is_injection_guard_enabled() -> bool:
    return os.getenv("INJECTION_GUARD", "true").lower() in ("true", "1", "yes")

# Metrics
def is_metrics_enabled() -> bool:
    return os.getenv("METRICS_ENABLED", "true").lower() in ("true", "1", "yes")

def is_metrics_store_question() -> bool:
    return os.getenv("METRICS_STORE_QUESTION", "false").lower() in ("true", "1", "yes")

def is_injection_guard_enabled() -> bool:
    return os.getenv("INJECTION_GUARD", "true").lower() in ("true", "1", "yes")

# LLM Cache
def is_llm_cache_enabled() -> bool:
    return os.getenv("LLM_CACHE", "true").lower() in ("true", "1", "yes")

def is_llm_cache_bypass() -> bool:
    return os.getenv("LLM_CACHE_BYPASS", "false").lower() in ("true", "1", "yes")

# LLM Budget
def get_max_calls_per_query() -> int:
    return int(os.getenv("MAX_CALLS_PER_QUERY", "8"))

def get_max_provider_attempts() -> int:
    return int(os.getenv("MAX_PROVIDER_ATTEMPTS", "6"))

def get_daily_call_cap() -> int:
    cap = os.getenv("DAILY_CALL_CAP")
    if cap:
        return int(cap)
    return None

# LLM Provider Configuration
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "groq").lower()

# Two model tiers: Fast for planning/grading/reframing, Main for answer generation
GROQ_FAST_MODEL: str = os.getenv("GROQ_FAST_MODEL", "openai/gpt-oss-20b")
GROQ_MAIN_MODEL: str = os.getenv("GROQ_MAIN_MODEL", "openai/gpt-oss-120b")
EVAL_JUDGE_MODEL: str = os.getenv("EVAL_JUDGE_MODEL", "qwen/qwen3.8-27b")

GEMINI_FAST_MODEL: str = os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash")
GEMINI_MAIN_MODEL: str = os.getenv("GEMINI_MAIN_MODEL", "gemini-2.5-flash")

# Fallback chain
def get_fallback_chain() -> list:
    chain = os.getenv("LLM_FALLBACK", "groq,gemini")
    return [p.strip().lower() for p in chain.split(",") if p.strip()]

# Singleton embedding instance & background loading status
_embeddings_instance = None
_embeddings_lock = threading.Lock()
_embeddings_ready = threading.Event()
_embeddings_started = False


def is_embeddings_ready() -> bool:
    return _embeddings_ready.is_set()


def is_embedding_model_cached() -> bool:
    """Checks whether the local HuggingFace embedding model already exists in cache."""
    try:
        from huggingface_hub import try_to_load_from_cache
        cached = try_to_load_from_cache(repo_id=EMBEDDING_MODEL_NAME, filename="modules.json")
        return isinstance(cached, str) and Path(cached).exists()
    except Exception as e:
        logger.debug(f"Could not inspect HuggingFace cache: {e}")
        return False


def configure_hf_offline_mode() -> bool:
    """
    Sets HF_HUB_OFFLINE=1 only if the embedding model is already cached locally.
    On a fresh machine without cache, allows online download.
    """
    if is_embedding_model_cached():
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        logger.info("Embedding model found in local cache; enabled HF_HUB_OFFLINE=1.")
        return True
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    logger.info("Embedding model not found in local cache; allowing online download.")
    return False


def get_embeddings():
    """
    Initializes and returns the local HuggingFace embedding model singleton.
    Runs locally on CPU without remote API keys or network latency.
    """
    global _embeddings_instance
    if _embeddings_instance is None:
        with _embeddings_lock:
            if _embeddings_instance is None:
                try:
                    configure_hf_offline_mode()
                    from langchain_huggingface import HuggingFaceEmbeddings
                    logger.info(f"Initializing local embedding model: {EMBEDDING_MODEL_NAME}")
                    _embeddings_instance = HuggingFaceEmbeddings(
                        model_name=EMBEDDING_MODEL_NAME,
                        model_kwargs={"device": "cpu"},
                        encode_kwargs={"normalize_embeddings": True}
                    )
                    _embeddings_ready.set()
                    logger.info("Local embedding model is ready.")
                except Exception as e:
                    logger.error(f"Failed to initialize embedding model: {e}", exc_info=True)
                    raise
    return _embeddings_instance


def preload_embeddings_in_background():
    """Loads the embedding model in a background daemon thread so UI launches instantly."""
    global _embeddings_started
    if _embeddings_started and _embeddings_ready.is_set():
        return None
    _embeddings_started = True
    t = threading.Thread(target=get_embeddings, daemon=True, name="EmbeddingPreloader")
    t.start()
    return t


def wait_for_embeddings(timeout: float = 30.0) -> bool:
    """
    Waits up to `timeout` seconds for background embedding initialization to finish.
    Returns True if ready, False if timed out. Never crashes.
    """
    if _embeddings_ready.is_set():
        return True
    if not _embeddings_started:
        preload_embeddings_in_background()
    try:
        return bool(_embeddings_ready.wait(timeout=timeout))
    except Exception as e:
        logger.warning(f"Error while waiting for embedding model: {e}")
        return _embeddings_ready.is_set()


def get_llm(model_type: str = "fast", temperature: float = 0.0, streaming: bool = False, max_tokens: int = None):
    """
    Factory function returning ChatGroq or ChatGoogleGenerativeAI based on LLM_PROVIDER.
    model_type: 'fast' (for planning, grading, reframe) or 'main' (for answer generation).
    max_retries is set to 0 so the client library does not perform internal stacked retries.
    DEPRECATED: Use llm_gateway.gateway_invoke() instead.
    """
    provider = os.getenv("LLM_PROVIDER", LLM_PROVIDER).lower()

    if provider == "gemini":
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key or "your_" in api_key:
            raise ValueError(
                "GOOGLE_API_KEY is missing or invalid in your .env file. "
                "Get a free key at https://aistudio.google.com"
            )
        model_name = GEMINI_MAIN_MODEL if model_type == "main" else GEMINI_FAST_MODEL
        default_tokens = 1500 if model_type == "main" else 400
        output_tokens = max_tokens if max_tokens is not None else default_tokens
        from langchain_google_genai import ChatGoogleGenerativeAI
        logger.info(f"Instantiating Gemini LLM ({model_name}, tier={model_type}, max_retries=0)")
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=temperature,
            streaming=streaming,
            max_output_tokens=output_tokens,
            max_retries=0
        )
    else:
        # Default to Groq
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key or "your_" in api_key:
            raise ValueError(
                "GROQ_API_KEY is missing or invalid in your .env file. "
                "Get a free key at https://console.groq.com"
            )
        model_name = GROQ_MAIN_MODEL if model_type == "main" else GROQ_FAST_MODEL
        default_tokens = 1500 if model_type == "main" else 400
        output_tokens = max_tokens if max_tokens is not None else default_tokens

        from langchain_groq import ChatGroq
        kwargs = {
            "model": model_name,
            "groq_api_key": api_key,
            "temperature": temperature,
            "streaming": streaming,
            "max_tokens": output_tokens,
            "max_retries": 0,  # Disable SDK internal retries to prevent stacked retries
        }

        # Apply low reasoning effort on gpt-oss fast models to reduce latency and token usage
        if "gpt-oss" in model_name.lower() and model_type == "fast":
            kwargs["reasoning_effort"] = "low"

        logger.info(f"Instantiating Groq LLM ({model_name}, tier={model_type}, max_retries=0, max_tokens={output_tokens})")
        return ChatGroq(**kwargs)


# Base exponential wait for tenacity
_exp_wait = wait_exponential(multiplier=1, min=2, max=8)


def custom_wait(retry_state) -> float:
    """
    Custom wait strategy for tenacity:
    If a 429 error includes a suggested wait time ('try again in X s'), parses it and
    waits roughly that duration (capped at 15s). Otherwise, falls back to exponential backoff.
    """
    try:
        exc = retry_state.outcome.exception()
        if exc:
            exc_str = str(exc)
            # Match formats like 'try again in 7.42s' or 'try again in 12s'
            match = re.search(r"try again in ([0-9]+(?:\.[0-9]+)?)\s*s", exc_str, re.IGNORECASE)
            if not match:
                match = re.search(r"in ([0-9]+(?:\.[0-9]+)?)s", exc_str, re.IGNORECASE)

            if match:
                parsed_seconds = float(match.group(1))
                # Add a small 0.5s safety margin and cap at 15s
                wait_time = min(max(parsed_seconds + 0.5, 2.0), 15.0)
                logger.info(f"[429 RATE LIMIT] Parsed rate-limit header: waiting {wait_time:.1f}s (capped at 15s)")
                return wait_time
    except Exception:
        pass
    return _exp_wait(retry_state)


def _log_retry(retry_state):
    """Logs rate-limit backoff details clearly."""
    exc = retry_state.outcome.exception()
    sleep_s = retry_state.next_action.sleep
    attempt = retry_state.attempt_number
    logger.warning(
        f"[RETRY #{attempt}/3] Error encountered: {exc}. Retrying in {sleep_s:.1f}s..."
    )


# Single, non-stacked exponential retry decorator (max 3 attempts, parses 429 wait times)
llm_retry = retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=custom_wait,
    retry=retry_if_exception_type(Exception),
    before_sleep=_log_retry
)
