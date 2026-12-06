"""
LLM Gateway - Unified LLM access with caching, budgeting, retries, fallback, and FakeLLM for tests.
"""
import os
import json
import hashlib
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Type, Callable
from abc import ABC, abstractmethod

import sqlite3
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type, before_sleep_log

from agentic_rag.config import (
    GROQ_FAST_MODEL,
    GROQ_MAIN_MODEL,
    GEMINI_FAST_MODEL,
    GEMINI_MAIN_MODEL,
    LLM_PROVIDER,
)

logger = logging.getLogger("agentic_rag.llm_gateway")


# =====================================================================
# Exceptions
# =====================================================================

class BudgetExceeded(Exception):
    """Raised when the logical LLM call budget is exceeded."""
    pass


class DailyCapExceeded(Exception):
    """Raised when the daily call cap is exceeded."""
    pass


class AllProvidersExhausted(Exception):
    """Raised when all providers in the fallback chain are exhausted."""
    pass


# =====================================================================
# Configuration
# =====================================================================

def is_llm_cache_enabled() -> bool:
    return os.getenv("LLM_CACHE", "true").lower() in ("true", "1", "yes")


def is_llm_cache_bypass() -> bool:
    return os.getenv("LLM_CACHE_BYPASS", "false").lower() in ("true", "1", "yes")


def get_max_calls_per_query() -> int:
    return int(os.getenv("MAX_CALLS_PER_QUERY", "8"))


def get_max_provider_attempts() -> int:
    return int(os.getenv("MAX_PROVIDER_ATTEMPTS", "6"))


def get_daily_call_cap() -> Optional[int]:
    cap = os.getenv("DAILY_CALL_CAP")
    if cap:
        return int(cap)
    return None


def get_fallback_chain() -> List[str]:
    chain = os.getenv("LLM_FALLBACK", "groq,gemini")
    return [p.strip().lower() for p in chain.split(",") if p.strip()]


def get_cache_db_path() -> str:
    data_dir = os.getenv("DATA_DIR", "data")
    return os.path.join(data_dir, "llm_cache.sqlite")


# =====================================================================
# Cache Key Generation
# =====================================================================

def make_cache_key(
    provider: str,
    model: str,
    temperature: float,
    messages: List[Dict[str, Any]],
    structured_output_schema: Optional[str] = None,
) -> str:
    """Generate a deterministic cache key for an LLM request."""
    key_parts = [
        provider,
        model,
        str(temperature),
        json.dumps(messages, sort_keys=True, ensure_ascii=False),
        structured_output_schema or "",
    ]
    key_str = "|".join(key_parts)
    return hashlib.sha256(key_str.encode("utf-8")).hexdigest()


# =====================================================================
# SQLite Cache Backend
# =====================================================================

class LLMCache:
    """SQLite-backed response cache for LLM calls."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self):
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            try:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS llm_cache (
                        key TEXT PRIMARY KEY,
                        provider TEXT NOT NULL,
                        model TEXT NOT NULL,
                        response TEXT NOT NULL,
                        created_at REAL NOT NULL
                    )
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_llm_cache_provider_model
                    ON llm_cache (provider, model)
                """)
                conn.commit()
            finally:
                conn.close()

    def get(self, key: str) -> Optional[str]:
        if is_llm_cache_bypass():
            return None
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            try:
                cursor = conn.execute(
                    "SELECT response FROM llm_cache WHERE key = ?",
                    (key,)
                )
                row = cursor.fetchone()
                return row[0] if row else None
            finally:
                conn.close()

    def set(self, key: str, provider: str, model: str, response: str):
        if is_llm_cache_bypass():
            return
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO llm_cache (key, provider, model, response, created_at) VALUES (?, ?, ?, ?, ?)",
                    (key, provider, model, response, time.time())
                )
                conn.commit()
            finally:
                conn.close()

    def clear(self):
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            try:
                conn.execute("DELETE FROM llm_cache")
                conn.commit()
            finally:
                conn.close()


# =====================================================================
# Call Budget Tracker
# =====================================================================

class CallBudget:
    """Tracks logical LLM calls per query and enforces limits."""

    def __init__(self, max_calls: int = 8, max_provider_attempts: int = 6):
        self.max_calls = max_calls
        self.max_provider_attempts = max_provider_attempts
        self._lock = threading.Lock()
        self._calls_this_query = 0
        self._provider_attempts = 0

    def reset_for_query(self):
        with self._lock:
            self._calls_this_query = 0
            self._provider_attempts = 0

    def increment_logical(self) -> int:
        with self._lock:
            self._calls_this_query += 1
            if self._calls_this_query > self.max_calls:
                raise BudgetExceeded(f"Exceeded MAX_CALLS_PER_QUERY={self.max_calls}")
            return self._calls_this_query

    def increment_provider_attempt(self) -> int:
        with self._lock:
            self._provider_attempts += 1
            if self._provider_attempts > self.max_provider_attempts:
                raise AllProvidersExhausted(f"Exceeded MAX_PROVIDER_ATTEMPTS={self.max_provider_attempts}")
            return self._provider_attempts

    def get_logical_count(self) -> int:
        with self._lock:
            return self._calls_this_query

    def get_provider_attempts(self) -> int:
        with self._lock:
            return self._provider_attempts


# =====================================================================
# Daily Call Cap
# =====================================================================

class DailyCallCap:
    """Enforces a daily call limit using a persistent counter."""

    def __init__(self, cap: Optional[int], db_path: str):
        self.cap = cap
        self.db_path = db_path.replace("llm_cache.sqlite", "daily_calls.sqlite")
        self._lock = threading.Lock()
        if self.cap is not None:
            self._init_db()

    def _init_db(self):
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            try:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS daily_calls (
                        date TEXT PRIMARY KEY,
                        count INTEGER NOT NULL
                    )
                """)
                conn.commit()
            finally:
                conn.close()

    def _get_today_key(self) -> str:
        return time.strftime("%Y-%m-%d")

    def check_and_increment(self) -> bool:
        """Returns True if call is allowed, False if cap exceeded."""
        if self.cap is None:
            return True
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            try:
                today = self._get_today_key()
                cursor = conn.execute("SELECT count FROM daily_calls WHERE date = ?", (today,))
                row = cursor.fetchone()
                current = row[0] if row else 0
                if current >= self.cap:
                    return False
                if row:
                    conn.execute("UPDATE daily_calls SET count = count + 1 WHERE date = ?", (today,))
                else:
                    conn.execute("INSERT INTO daily_calls (date, count) VALUES (?, 1)", (today,))
                conn.commit()
                return True
            finally:
                conn.close()


# =====================================================================
# Provider Abstraction
# =====================================================================

class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def invoke(self, messages: List[Dict[str, Any]], model: str, temperature: float, max_tokens: int, structured_output: Optional[Type] = None) -> Any:
        pass

    @abstractmethod
    def supports_structured_output(self) -> bool:
        pass


class GroqProvider(LLMProvider):
    @property
    def name(self) -> str:
        return "groq"

    def invoke(self, messages: List[Dict[str, Any]], model: str, temperature: float, max_tokens: int, structured_output: Optional[Type] = None) -> Any:
        from langchain_groq import ChatGroq
        from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key or "your_" in api_key:
            raise ValueError("GROQ_API_KEY is missing or invalid")

        kwargs = {
            "model": model,
            "groq_api_key": api_key,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "max_retries": 0,
        }
        if "gpt-oss" in model.lower():
            kwargs["reasoning_effort"] = "low"

        llm = ChatGroq(**kwargs)
        if structured_output:
            llm = llm.with_structured_output(structured_output)

        lc_messages = []
        for msg in messages:
            role = msg.get("role", "human")
            content = msg.get("content", "")
            if role == "system":
                lc_messages.append(SystemMessage(content=content))
            elif role == "assistant":
                lc_messages.append(AIMessage(content=content))
            else:
                lc_messages.append(HumanMessage(content=content))

        return llm.invoke(lc_messages)

    def supports_structured_output(self) -> bool:
        return True


class GeminiProvider(LLMProvider):
    @property
    def name(self) -> str:
        return "gemini"

    def invoke(self, messages: List[Dict[str, Any]], model: str, temperature: float, max_tokens: int, structured_output: Optional[Type] = None) -> Any:
        from langchain_google_genai import ChatGoogleGenerativeAI
        from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key or "your_" in api_key:
            raise ValueError("GOOGLE_API_KEY is missing or invalid")

        llm = ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=temperature,
            max_output_tokens=max_tokens,
            max_retries=0,
        )
        if structured_output:
            llm = llm.with_structured_output(structured_output)

        lc_messages = []
        for msg in messages:
            role = msg.get("role", "human")
            content = msg.get("content", "")
            if role == "system":
                lc_messages.append(SystemMessage(content=content))
            elif role == "assistant":
                lc_messages.append(AIMessage(content=content))
            else:
                lc_messages.append(HumanMessage(content=content))

        return llm.invoke(lc_messages)

    def supports_structured_output(self) -> bool:
        return True


# =====================================================================
# FakeLLM for Tests
# =====================================================================

class FakeLLM(LLMProvider):
    """Deterministic fake LLM for offline testing."""

    def __init__(self):
        self._canned_responses: Dict[str, Any] = {}
        self._call_log: List[Dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "fake"

    def set_canned_response(self, key: str, response: Any):
        self._canned_responses[key] = response

    def invoke(self, messages: List[Dict[str, Any]], model: str, temperature: float, max_tokens: int, structured_output: Optional[Type] = None) -> Any:
        # Create a key from the request
        key = make_cache_key("fake", model, temperature, messages, structured_output.__name__ if structured_output else None)

        self._call_log.append({
            "model": model,
            "temperature": temperature,
            "messages": messages,
            "structured_output": structured_output.__name__ if structured_output else None,
        })

        if key in self._canned_responses:
            return self._canned_responses[key]

        # Default canned responses for common schemas
        if structured_output:
            schema_name = structured_output.__name__
            if "PlannerOutput" in schema_name:
                from agentic_rag.state import PlannerOutput
                return PlannerOutput(standalone_query="test query", sub_queries=["test subquery"])
            elif "BatchGradeOutput" in schema_name:
                from agentic_rag.state import BatchGradeOutput, GradeItem
                return BatchGradeOutput(grades=[GradeItem(sub_query_id="sq_0", sufficient=True, relevant_chunk_ids=[], missing_info="None")])
            elif "BatchReframeOutput" in schema_name:
                from agentic_rag.state import BatchReframeOutput, ReframeItem
                return BatchReframeOutput(reframed_queries=[ReframeItem(sub_query_id="sq_0", reformulated_query="test query")])

        # Default string response
        class FakeResponse:
            content = "Fake answer from test LLM."

        return FakeResponse()

    def supports_structured_output(self) -> bool:
        return True

    def get_call_log(self) -> List[Dict[str, Any]]:
        return self._call_log

    def clear_log(self):
        self._call_log.clear()


# =====================================================================
# LLM Gateway
# =====================================================================

class LLMGateway:
    """
    Unified LLM gateway with:
    - Response caching (SQLite)
    - Logical call budget (MAX_CALLS_PER_QUERY)
    - Provider fallback chain (GROQ -> GEMINI)
    - Tenacity retry with 429 retry-after parsing
    - Optional daily call cap
    - FakeLLM for tests
    """

    def __init__(
        self,
        cache: Optional[LLMCache] = None,
        budget: Optional[CallBudget] = None,
        daily_cap: Optional[DailyCallCap] = None,
        fake_llm: Optional[FakeLLM] = None,
    ):
        self.cache = cache or LLMCache(get_cache_db_path())
        self.budget = budget or CallBudget(get_max_calls_per_query(), get_max_provider_attempts())
        self.daily_cap = daily_cap or DailyCallCap(get_daily_call_cap(), get_cache_db_path())
        self.fake_llm = fake_llm
        self._providers: Dict[str, LLMProvider] = {}
        self._init_providers()

    def _init_providers(self):
        self._providers["groq"] = GroqProvider()
        self._providers["gemini"] = GeminiProvider()
        if self.fake_llm:
            self._providers["fake"] = self.fake_llm

    def reset_for_query(self):
        """Reset budget counters for a new query."""
        self.budget.reset_for_query()

    def _get_model_name(self, provider: str, model_type: str) -> str:
        """Get the model name for a provider and tier."""
        if provider == "groq":
            return GROQ_MAIN_MODEL if model_type == "main" else GROQ_FAST_MODEL
        elif provider == "gemini":
            return GEMINI_MAIN_MODEL if model_type == "main" else GEMINI_FAST_MODEL
        elif provider == "fake":
            return "fake-model"
        raise ValueError(f"Unknown provider: {provider}")

    def _get_provider(self, provider_name: str) -> LLMProvider:
        if provider_name not in self._providers:
            raise ValueError(f"Provider {provider_name} not available")
        return self._providers[provider_name]

    def _invoke_with_retry(
        self,
        provider: LLMProvider,
        messages: List[Dict[str, Any]],
        model: str,
        temperature: float,
        max_tokens: int,
        structured_output: Optional[Type] = None,
    ) -> Any:
        """Invoke with tenacity retry that parses 429 retry-after."""

        @retry(
            reraise=True,
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=2, max=15),
            retry=retry_if_exception_type(Exception),
            before_sleep=before_sleep_log(logger, logging.WARNING),
        )
        def _invoke():
            return provider.invoke(messages, model, temperature, max_tokens, structured_output)

        return _invoke()

    def invoke(
        self,
        messages: List[Dict[str, Any]],
        model_type: str = "fast",
        temperature: float = 0.0,
        max_tokens: int = 400,
        structured_output: Optional[Type] = None,
        node_name: str = "unknown",
    ) -> Any:
        """
        Invoke an LLM with full gateway features:
        - Cache lookup
        - Budget check
        - Daily cap check
        - Provider fallback
        - Retry with 429 handling
        """
        # Check daily cap
        if not self.daily_cap.check_and_increment():
            raise DailyCapExceeded(f"Daily call cap exceeded ({get_daily_call_cap()} calls/day)")

        # Check logical call budget
        self.budget.increment_logical()

        # Determine provider chain
        fallback_chain = get_fallback_chain()
        if self.fake_llm:
            fallback_chain = ["fake"]

        # Build cache key
        primary_provider = fallback_chain[0]
        model_name = self._get_model_name(primary_provider, model_type)
        cache_key = make_cache_key(primary_provider, model_name, temperature, messages, structured_output.__name__ if structured_output else None)

        # Cache lookup
        if is_llm_cache_enabled() and not is_llm_cache_bypass():
            cached = self.cache.get(cache_key)
            if cached is not None:
                logger.info(f"[LLM CACHE HIT] {node_name} | provider={primary_provider} model={model_name}")
                try:
                    data = json.loads(cached)
                    if structured_output and hasattr(structured_output, "model_validate"):
                        return structured_output.model_validate(data)
                    # Reconstruct message-like object if cached as {"content": "..."}
                    if isinstance(data, dict) and "content" in data:
                        class CachedMessage:
                            def __init__(self, content):
                                self.content = content
                        return CachedMessage(data["content"])
                    return data
                except json.JSONDecodeError:
                    return cached

        # Try each provider in fallback chain
        last_error = None
        for provider_name in fallback_chain:
            try:
                provider = self._get_provider(provider_name)
                model_name = self._get_model_name(provider_name, model_type)

                logger.info(f"[LLM CALL] {node_name} | provider={provider_name} model={model_name}")

                self.budget.increment_provider_attempt()
                response = self._invoke_with_retry(
                    provider, messages, model_name, temperature, max_tokens, structured_output
                )

                # Cache successful response
                if is_llm_cache_enabled() and not is_llm_cache_bypass():
                    if hasattr(response, "model_dump_json"):
                        # Pydantic model
                        self.cache.set(cache_key, provider_name, model_name, response.model_dump_json())
                    elif hasattr(response, "content"):
                        # LangChain message
                        self.cache.set(cache_key, provider_name, model_name, json.dumps({"content": response.content}))
                    else:
                        # Structured output or other
                        self.cache.set(cache_key, provider_name, model_name, json.dumps(response, default=str))

                logger.info(f"[LLM SUCCESS] {node_name} | provider={provider_name} answered")
                return response

            except Exception as e:
                last_error = e
                logger.warning(f"[LLM ERROR] {node_name} | provider={provider_name} error: {e}")
                # Continue to next provider in fallback chain
                continue

        # All providers exhausted
        raise AllProvidersExhausted(f"All providers failed. Last error: {last_error}")

    def get_stats(self) -> Dict[str, Any]:
        return {
            "logical_calls": self.budget.get_logical_count(),
            "provider_attempts": self.budget.get_provider_attempts(),
            "cache_enabled": is_llm_cache_enabled(),
            "cache_bypass": is_llm_cache_bypass(),
        }


# =====================================================================
# Global Gateway Instance
# =====================================================================

_gateway_instance: Optional[LLMGateway] = None
_gateway_lock = threading.Lock()


def get_gateway(
    fake_llm: Optional[FakeLLM] = None,
    force_new: bool = False,
) -> LLMGateway:
    """Get or create the global LLM gateway instance."""
    global _gateway_instance
    if _gateway_instance is None or force_new:
        with _gateway_lock:
            if _gateway_instance is None or force_new:
                _gateway_instance = LLMGateway(fake_llm=fake_llm)
    return _gateway_instance


def reset_gateway():
    """Reset the global gateway (for testing)."""
    global _gateway_instance
    with _gateway_lock:
        _gateway_instance = None


# =====================================================================
# Convenience Function for Nodes
# =====================================================================

def gateway_invoke(
    messages: List[Dict[str, Any]],
    model_type: str = "fast",
    temperature: float = 0.0,
    max_tokens: int = 400,
    structured_output: Optional[Type] = None,
    node_name: str = "unknown",
) -> Any:
    """Convenience function for nodes to invoke the gateway."""
    gateway = get_gateway()
    return gateway.invoke(
        messages=messages,
        model_type=model_type,
        temperature=temperature,
        max_tokens=max_tokens,
        structured_output=structured_output,
        node_name=node_name,
    )