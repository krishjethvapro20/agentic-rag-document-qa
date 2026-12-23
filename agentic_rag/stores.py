"""
Storage Module (Qdrant & SQLite)
================================
Manages persistent local storage:
1. Qdrant: Stores vector representations of small child chunks for semantic search.
2. SQLite: Stores full text of larger parent chunks, mapped by unique `parent_id`.
"""

import atexit
import re
import sqlite3
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.http import models

from agentic_rag.config import (
    get_qdrant_path,
    get_sqlite_path,
    get_data_dir,
    QDRANT_COLLECTION_NAME,
    EMBEDDING_DIMENSION,
)
from agentic_rag.hybrid import bump_corpus_version

logger = logging.getLogger("agentic_rag.stores")

# Thread-safe singleton QdrantClient instance
_qdrant_client: Optional[QdrantClient] = None
_qdrant_lock = threading.Lock()
_current_qdrant_path: Optional[str] = None

# ensure_versioning_ready() state: runs once per (process, DATA_DIR)
_versioning_lock = threading.Lock()
_versioning_ready_dir: Optional[str] = None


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


def ensure_versioning_ready() -> None:
    """
    Runs init_db() then migrate_version_metadata() once per (process, DATA_DIR).
    Remembers the DATA_DIR it already ran for; if DATA_DIR changes, runs again.
    Thread-safe; failures are logged as warnings instead of crashing.
    """
    global _versioning_ready_dir
    target_dir = str(get_data_dir())

    with _versioning_lock:
        if _versioning_ready_dir == target_dir:
            return
        try:
            init_db()
            migrate_version_metadata()
            _versioning_ready_dir = target_dir
        except Exception as e:
            logger.warning(f"ensure_versioning_ready failed (non-fatal): {e}")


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
    """Initializes the SQLite schema for parent chunk storage with indexed lookups,
    plus the normalized documents table for version metadata."""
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
            # Normalized documents table: version metadata, UNIQUE(doc_family, version).
            # No columns are added to parents; parents and documents join on doc_id.
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    doc_family TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    effective_date TEXT,
                    status TEXT NOT NULL DEFAULT 'current',
                    uploaded_at TEXT NOT NULL,
                    UNIQUE(doc_family, version)
                );
                """
            )
            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_documents_family ON documents(doc_family);
                """
            )
            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);
                """
            )
            conn.commit()
    except Exception as e:
        logger.error(f"Failed to initialize SQLite database: {e}")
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
    """Fetches parent chunk rows from SQLite matching the requested parent_ids.
    Joins with documents table to attach doc_family, version, and status metadata."""
    if not parent_ids:
        return []

    try:
        placeholders = ",".join("?" for _ in parent_ids)
        query = f"""
            SELECT p.parent_id, p.doc_id, p.source, p.page, p.text,
                   d.doc_family, d.version, d.status
            FROM parents p
            LEFT JOIN documents d ON p.doc_id = d.doc_id
            WHERE p.parent_id IN ({placeholders})
        """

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
    """Returns unique documents with version metadata joined from the documents table."""
    try:
        with get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT d.doc_id, d.source, d.doc_family, d.version, d.status,
                       COUNT(p.parent_id) as parent_count,
                       MIN(p.page) as min_page, MAX(p.page) as max_page
                FROM documents d
                LEFT JOIN parents p ON p.doc_id = d.doc_id
                GROUP BY d.doc_id, d.source, d.doc_family, d.version, d.status
                ORDER BY d.doc_family, d.version
                """
            )
            return [dict(row) for row in cursor.fetchall()]
    except Exception as e:
        logger.error(f"Error reading indexed documents list: {e}")
        return []


def _docs_lookup() -> Dict[str, Dict[str, Any]]:
    """Load all document metadata keyed by doc_id."""
    lookup: Dict[str, Dict[str, Any]] = {}
    try:
        with get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT doc_id, doc_family, version, status FROM documents"
            )
            for row in cursor.fetchall():
                lookup[row["doc_id"]] = {
                    "doc_family": row["doc_family"],
                    "version": row["version"],
                    "status": row["status"],
                }
    except Exception as e:
        logger.warning(f"Could not load documents lookup: {e}")
    return lookup


def migrate_version_metadata(client: Optional[QdrantClient] = None) -> None:
    """
    Idempotent migration: backfill the documents table from parents, then repair
    Qdrant child-chunk payloads so doc_family/version/status stay in sync with SQLite.
    Safe to call multiple times.
    """
    if client is None:
        client = get_qdrant_client()

    with get_sqlite_conn() as conn:
        cursor = conn.cursor()

        # Backfill: doc_ids present in parents but missing from documents -> v1, current
        cursor.execute(
            """
            SELECT DISTINCT p.doc_id, p.source
            FROM parents p
            LEFT JOIN documents d ON p.doc_id = d.doc_id
            WHERE d.doc_id IS NULL
            """
        )
        missing = cursor.fetchall()

        now = datetime.now(timezone.utc).isoformat()
        for row in missing:
            doc_id = row["doc_id"]
            source = row["source"]
            stem = Path(source).stem
            doc_family = re.sub(r"[\s\-_]+", "_", stem).strip("_").lower() or "document"
            cursor.execute(
                """
                INSERT OR IGNORE INTO documents
                    (doc_id, source, doc_family, version, effective_date, status, uploaded_at)
                VALUES (?, ?, ?, 1, NULL, 'current', ?)
                """,
                (doc_id, source, doc_family, now),
            )
        conn.commit()

    # Repair Qdrant payloads to match SQLite documents
    sync_qdrant_doc_payload(client)


def sync_qdrant_doc_payload(client: Optional[QdrantClient] = None, page_size: int = 1000) -> None:
    """
    Scroll Qdrant points and repair any point whose doc_family, version, or status
    is missing or out of sync with the SQLite documents table. Completely idempotent.
    Paginates through all points using scroll offset.
    """
    if client is None:
        client = get_qdrant_client()

    docs_by_id = _docs_lookup()
    if not docs_by_id:
        return

    try:
        offset = None
        updates = []
        while True:
            scroll_result = client.scroll(
                collection_name=QDRANT_COLLECTION_NAME,
                limit=page_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            points = scroll_result[0] if isinstance(scroll_result, tuple) else scroll_result.points
            if not points:
                break

            for pt in points:
                payload = pt.payload or {}
                doc_id = payload.get("doc_id")
                if not doc_id or doc_id not in docs_by_id:
                    continue
                meta = docs_by_id[doc_id]
                needs_update = False
                new_payload = dict(payload)
                if new_payload.get("doc_family") != meta["doc_family"]:
                    new_payload["doc_family"] = meta["doc_family"]
                    needs_update = True
                if new_payload.get("version") != meta["version"]:
                    new_payload["version"] = meta["version"]
                    needs_update = True
                if new_payload.get("status") != meta["status"]:
                    new_payload["status"] = meta["status"]
                    needs_update = True
                if needs_update:
                    updates.append((str(pt.id), new_payload))

            offset = scroll_result[1] if isinstance(scroll_result, tuple) else scroll_result.next_page_offset
            if offset is None:
                break

        for point_id, payload in updates:
            try:
                client.set_payload(
                    collection_name=QDRANT_COLLECTION_NAME,
                    payload=payload,
                    points=[point_id],
                )
            except Exception as e:
                logger.warning(f"Failed to sync payload for point {point_id}: {e}")

    except Exception as e:
        logger.warning(f"Could not scroll Qdrant collection for payload sync: {e}")
        return


def sync_qdrant_doc_payload_for_doc(client: QdrantClient, doc_id: str) -> None:
    """Sync Qdrant payload for all points belonging to a single doc_id."""
    docs_by_id = _docs_lookup()
    meta = docs_by_id.get(doc_id)
    if not meta:
        return
    try:
        client.set_payload(
            collection_name=QDRANT_COLLECTION_NAME,
            payload={
                "doc_family": meta["doc_family"],
                "version": meta["version"],
                "status": meta["status"],
            },
            points=models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_id", match=models.MatchValue(value=doc_id)
                    )
                ]
            ),
            wait=True,
        )
        bump_corpus_version()
    except Exception as e:
        logger.warning(f"Failed to sync payload for doc_id {doc_id}: {e}")


def store_document_metadata(
    doc_id: str,
    source: str,
    doc_family: str,
    version: int,
    effective_date: Optional[str],
    status: str,
) -> None:
    """Insert or replace document version metadata in SQLite."""
    now = datetime.now(timezone.utc).isoformat()
    with get_sqlite_conn() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR REPLACE INTO documents
                (doc_id, source, doc_family, version, effective_date, status, uploaded_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (doc_id, source, doc_family, version, effective_date, status, now),
        )
        conn.commit()


def get_max_version_for_family(doc_family: str) -> int:
    """Returns the highest version number for a doc_family, or 0 if none exists."""
    try:
        with get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT MAX(version) FROM documents WHERE doc_family = ?",
                (doc_family,),
            )
            row = cursor.fetchone()
            return int(row[0]) if row and row[0] is not None else 0
    except Exception as e:
        logger.warning(f"Could not read max version for family {doc_family}: {e}")
        return 0


def get_doc_by_family_version(doc_family: str, version: int) -> Optional[Dict[str, Any]]:
    """Returns document metadata dict for a given family/version, or None."""
    try:
        with get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM documents WHERE doc_family = ? AND version = ?",
                (doc_family, version),
            )
            row = cursor.fetchone()
            return dict(row) if row else None
    except Exception as e:
        logger.warning(f"Could not read doc {doc_family} v{version}: {e}")
        return None


def get_docs_by_family(doc_family: str) -> List[Dict[str, Any]]:
    """Returns all document metadata for a family, ordered by version."""
    try:
        with get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM documents WHERE doc_family = ? ORDER BY version",
                (doc_family,),
            )
            return [dict(row) for row in cursor.fetchall()]
    except Exception as e:
        logger.warning(f"Could not read docs for family {doc_family}: {e}")
        return []


def mark_family_superseded(doc_family: str, exclude_doc_id: Optional[str] = None) -> None:
    """Mark all documents in a family as superseded, optionally excluding a specific doc_id."""
    try:
        with get_sqlite_conn() as conn:
            cursor = conn.cursor()
            if exclude_doc_id:
                cursor.execute(
                    "UPDATE documents SET status = 'superseded' "
                    "WHERE doc_family = ? AND status = 'current' AND doc_id != ?",
                    (doc_family, exclude_doc_id),
                )
            else:
                cursor.execute(
                    "UPDATE documents SET status = 'superseded' "
                    "WHERE doc_family = ? AND status = 'current'",
                    (doc_family,),
                )
            conn.commit()
            bump_corpus_version()
    except Exception as e:
        logger.warning(f"Could not mark family {doc_family} superseded: {e}")


def mark_doc_status(doc_id: str, status: str) -> None:
    """Set the status of a single document."""
    try:
        with get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE documents SET status = ? WHERE doc_id = ?",
                (status, doc_id),
            )
            conn.commit()
            bump_corpus_version()
    except Exception as e:
        logger.warning(f"Could not mark doc {doc_id} status={status}: {e}")


def delete_document(doc_id: str) -> Dict[str, Any]:
    """
    Deletes a document from Qdrant and SQLite. If the deleted document was 'current',
    promotes the highest remaining version of that doc_family to 'current' in both
    SQLite and Qdrant.
    """
    client = get_qdrant_client()

    # Read metadata before deletion
    doc: Optional[Dict[str, Any]] = None
    try:
        with get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT doc_family, version, status FROM documents WHERE doc_id = ?",
                (doc_id,),
            )
            row = cursor.fetchone()
            doc = dict(row) if row else None
    except Exception as e:
        logger.warning(f"Could not read doc metadata for {doc_id}: {e}")

    if not doc:
        return {"status": "not_found", "doc_id": doc_id}

    doc_family = doc["doc_family"]
    was_current = doc["status"] == "current"

    # Delete from Qdrant
    try:
        client.delete(
            collection_name=QDRANT_COLLECTION_NAME,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="doc_id", match=models.MatchValue(value=doc_id)
                        )
                    ]
                )
            ),
            wait=True,
        )
    except Exception as e:
        logger.error(f"Failed to delete Qdrant points for doc_id {doc_id}: {e}. Keeping the SQLite rows so no vectors are orphaned.")
        return {"status": "error", "doc_id": doc_id, "error": "vector_delete_failed"}

    # Delete from SQLite (parents + documents)
    try:
        with get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM parents WHERE doc_id = ?", (doc_id,))
            cursor.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            conn.commit()
    except Exception as e:
        logger.warning(f"Failed to delete SQLite rows for doc_id {doc_id}: {e}")

    # Promote highest remaining version if the deleted doc was current
    promoted: Optional[Dict[str, Any]] = None
    if was_current:
        remaining = get_docs_by_family(doc_family)
        current_remaining = [d for d in remaining if d["status"] == "current"]
        if not current_remaining and remaining:
            max_ver = max(d["version"] for d in remaining)
            target = next(d for d in remaining if d["version"] == max_ver)
            mark_doc_status(target["doc_id"], "current")
            sync_qdrant_doc_payload_for_doc(client, target["doc_id"])
            promoted = target

    bump_corpus_version()
    return {"status": "deleted", "doc_id": doc_id, "promoted": promoted}
