"""
Storage Module (Qdrant & SQLite)
================================
Manages persistent local storage:
1. Qdrant: Stores vector representations of small child chunks for semantic search.
2. SQLite: Stores full text of larger parent chunks, mapped by unique `parent_id`.
"""

import atexit
import sqlite3
import logging
import threading
from pathlib import Path
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.http import models

from agentic_rag.config import (
    get_qdrant_path,
    get_sqlite_path,
    QDRANT_COLLECTION_NAME,
    EMBEDDING_DIMENSION,
)

logger = logging.getLogger("agentic_rag.stores")

# Thread-safe singleton QdrantClient instance
_qdrant_client: Optional[QdrantClient] = None
_qdrant_lock = threading.Lock()
_current_qdrant_path: Optional[str] = None


def close_qdrant() -> None:
    """Closes the local Qdrant client connection cleanly to release file locks."""
    global _qdrant_client, _current_qdrant_path
    with _qdrant_lock:
        if _qdrant_client is not None:
            try:
                _qdrant_client.close()
                logger.info("Closed local Qdrant client connection.")
            except Exception as e:
                logger.warning(f"Error closing Qdrant client: {e}")
            _qdrant_client = None
            _current_qdrant_path = None


atexit.register(close_qdrant)


def get_qdrant_client() -> QdrantClient:
    """
    Returns the shared singleton QdrantClient instance in local persistent mode.
    Uses double-checked locking for thread safety across parallel workers.
    Re-initializes if the target storage directory changes (e.g. for eval isolation).
    """
    global _qdrant_client, _current_qdrant_path
    target_path = str(get_qdrant_path())

    if _qdrant_client is None or _current_qdrant_path != target_path:
        with _qdrant_lock:
            if _qdrant_client is None or _current_qdrant_path != target_path:
                if _qdrant_client is not None:
                    try:
                        _qdrant_client.close()
                    except Exception:
                        pass
                logger.info(f"Opening local Qdrant storage at {target_path}")
                _qdrant_client = QdrantClient(path=target_path)
                _current_qdrant_path = target_path
                _init_qdrant_collection(_qdrant_client)
    return _qdrant_client


def _init_qdrant_collection(client: QdrantClient) -> None:
    """Ensures that the child chunks collection exists in Qdrant with Cosine distance."""
    try:
        collections = client.get_collections().collections
        existing_names = [c.name for c in collections]
        if QDRANT_COLLECTION_NAME not in existing_names:
            logger.info(
                f"Creating Qdrant collection '{QDRANT_COLLECTION_NAME}' (dim={EMBEDDING_DIMENSION}, distance=COSINE)"
            )
            client.create_collection(
                collection_name=QDRANT_COLLECTION_NAME,
                vectors_config=models.VectorParams(
                    size=EMBEDDING_DIMENSION,
                    distance=models.Distance.COSINE
                )
            )
    except Exception as e:
        logger.error(f"Failed to initialize Qdrant collection: {e}")
        raise


def get_sqlite_conn() -> sqlite3.Connection:
    """Returns a connection to the SQLite database storing parent chunks."""
    db_path = get_sqlite_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Initializes the SQLite schema for parent chunk storage with indexed lookups."""
    try:
        with get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS parents (
                    parent_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    text TEXT NOT NULL
                );
                """
            )
            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_parents_doc_id ON parents(doc_id);
                """
            )
            conn.commit()
    except Exception as e:
        logger.error(f"Failed to initialize SQLite parent database: {e}")
        raise


def is_doc_indexed(doc_id: str) -> bool:
    """Checks if a document with the given SHA-256 hash (doc_id) is already indexed."""
    try:
        with get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT 1 FROM parents WHERE doc_id = ? LIMIT 1;", (doc_id,))
            return cursor.fetchone() is not None
    except Exception as e:
        logger.error(f"Error checking if doc_id {doc_id} is indexed: {e}")
        return False


def store_parents(parents_data: List[Dict[str, Any]]) -> None:
    """Inserts parent chunk records into the SQLite store."""
    if not parents_data:
        return

    try:
        with get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.executemany(
                """
                INSERT OR REPLACE INTO parents (parent_id, doc_id, source, page, text)
                VALUES (:parent_id, :doc_id, :source, :page, :text)
                """,
                parents_data
            )
            conn.commit()
        logger.info(f"Stored {len(parents_data)} parent chunks in SQLite.")
    except Exception as e:
        logger.error(f"Failed to store parent chunks in SQLite: {e}")
        raise


def get_parents_by_ids(parent_ids: List[str]) -> List[Dict[str, Any]]:
    """Fetches parent chunk rows from SQLite matching the requested parent_ids."""
    if not parent_ids:
        return []

    try:
        placeholders = ",".join("?" for _ in parent_ids)
        query = f"SELECT parent_id, doc_id, source, page, text FROM parents WHERE parent_id IN ({placeholders})"

        with get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(query, parent_ids)
            rows = cursor.fetchall()

        results_map = {row["parent_id"]: dict(row) for row in rows}
        return [results_map[pid] for pid in parent_ids if pid in results_map]
    except Exception as e:
        logger.error(f"Error fetching parent chunks by IDs: {e}")
        return []


def get_indexed_docs() -> List[Dict[str, Any]]:
    """Returns unique documents currently indexed in the SQLite store."""
    try:
        with get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT doc_id, source, COUNT(*) as parent_count, MIN(page) as min_page, MAX(page) as max_page
                FROM parents
                GROUP BY doc_id, source
                """
            )
            return [dict(row) for row in cursor.fetchall()]
    except Exception as e:
        logger.error(f"Error reading indexed documents list: {e}")
        return []
