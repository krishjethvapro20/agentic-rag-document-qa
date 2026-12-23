"""
Document Ingestion & Hierarchical Chunking Module
=================================================
Loads documents (.pdf, .txt, tables and audio transcripts), executes hierarchical Parent-Child chunking,
indexes child chunk vectors into Qdrant, and stores parent texts in SQLite.
"""

import re
import uuid
import hashlib
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client.http import models

from agentic_rag.config import (
    PARENT_TOKENS,
    PARENT_OVERLAP,
    CHILD_TOKENS,
    CHILD_OVERLAP,
    CHILD_TOP_K,
    QDRANT_COLLECTION_NAME,
    get_embeddings,
    is_versioning_enabled,
    is_hybrid_enabled,
    is_rerank_enabled,
)
import agentic_rag.reranker as reranker_mod
from agentic_rag.hybrid import bump_corpus_version, get_bm25_index, reciprocal_rank_fusion
from agentic_rag.stores import (
    get_qdrant_client,
    ensure_versioning_ready,
    is_doc_indexed,
    store_parents,
    get_parents_by_ids,
    store_document_metadata,
    get_max_version_for_family,
    get_doc_by_family_version,
    mark_family_superseded,
    mark_doc_status,
    sync_qdrant_doc_payload,
    get_sqlite_conn,
)

logger = logging.getLogger("agentic_rag.ingestion")


def compute_doc_id(file_bytes: bytes) -> str:
    """Computes a deterministic SHA-256 hash of document binary content for idempotent indexing."""
    return hashlib.sha256(file_bytes).hexdigest()


_DATE_TOKEN_RE = re.compile(r"(?:^|[_\-\s.])(\d{4}[-_]\d{2}[-_]\d{2})(?=$|[_\-\s.])")
_VERSION_TOKEN_RE = re.compile(
    r"(?:^|[_\-\s.])(?:version[_\-\s]?|rev[_\-\s]?|v)(\d+)(?=$|[_\-\s.])",
    re.IGNORECASE,
)


def parse_version_metadata(filename: str, existing_max_version: int = 0) -> Dict[str, Any]:
    """
    Extracts doc_family, version, and optional effective_date from a filename.
    - Explicit tokens supported: vN, revN, version_N (word/separator-bounded).
    - Date tokens (YYYY-MM-DD / YYYY_MM_DD) are parsed as effective_date; date-only
      filenames without an explicit version token retain their date in doc_family so
      they are not auto-superseded.
    - Falls back to existing_max_version + 1 when no explicit version token is present.
    """
    stem = Path(filename).stem

    # 1. Extract optional effective_date
    effective_date: Optional[str] = None
    date_match = _DATE_TOKEN_RE.search(stem)
    if date_match:
        effective_date = date_match.group(1).replace("_", "-")

    # 2. Extract explicit version token
    version_match = _VERSION_TOKEN_RE.search(stem)
    if version_match:
        version = int(version_match.group(1))
        has_explicit_version = True
        family_stem = _VERSION_TOKEN_RE.sub("", stem)
        # Strip date token only when an explicit version token is present
        if date_match:
            family_stem = _DATE_TOKEN_RE.sub("", family_stem)
    else:
        version = max(0, int(existing_max_version)) + 1
        has_explicit_version = False
        family_stem = stem

    # 3. Normalize doc_family (lowercase, underscores for separators)
    doc_family = re.sub(r"[\s\-_]+", "_", family_stem).strip("_").lower()
    if not doc_family:
        doc_family = re.sub(r"[\s\-_]+", "_", stem).strip("_").lower() or "document"

    return {
        "doc_family": doc_family,
        "version": version,
        "effective_date": effective_date,
        "has_explicit_version": has_explicit_version,
    }


def load_document(file_path: str) -> List[Document]:
    """
    Loads extractable text from a PDF or TXT file, preserving file metadata (source and page).
    For .txt files, the page value is defined as 1 (p.1).
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found at: {file_path}")

    ext = path.suffix.lower()
    source_name = path.name
    docs: List[Document] = []

    try:
        if ext == ".pdf":
            loader = PyPDFLoader(str(path))
            from agentic_rag.table_loaders import pdf_tables_by_page
            table_texts = pdf_tables_by_page(str(path))
            raw_docs = loader.load()
            for idx, doc in enumerate(raw_docs):
                page_num = doc.metadata.get("page", idx) + 1  # 1-indexed
                text = (doc.page_content + table_texts.get(page_num, "")).strip()
                if text:
                    docs.append(Document(
                        page_content=text,
                        metadata={"source": source_name, "page": page_num}
                    ))
        elif ext == ".txt":
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read().strip()
            if content:
                docs.append(Document(
                    page_content=content,
                    metadata={"source": source_name, "page": 1}
                ))
        elif ext in (".csv", ".xlsx", ".docx"):
            from agentic_rag.table_loaders import load_table_file
            for page_num, text in load_table_file(str(path)):
                if text.strip():
                    docs.append(Document(
                        page_content=text.strip(),
                        metadata={"source": source_name, "page": page_num}
                    ))
        elif ext in (".mp3", ".wav", ".m4a", ".flac", ".ogg"):
            from agentic_rag.audio_loader import load_audio_file
            for page_num, text in load_audio_file(str(path)):
                if text.strip():
                    docs.append(Document(
                        page_content=text.strip(),
                        metadata={"source": source_name, "page": page_num}
                    ))
        else:
            raise ValueError(f"Unsupported file type: '{ext}'. Supported formats are .pdf and .txt (plus tables: .csv, .xlsx, .docx, and audio: .mp3, .wav, .m4a, .flac, .ogg).")
    except Exception as e:
        logger.error(f"Error reading file '{source_name}': {e}")
        raise

    total_text = "".join(d.page_content for d in docs).strip()
    if not total_text:
        raise ValueError(
            f"No extractable text found in '{source_name}'. "
            "Please ensure the document contains digital text."
        )

    logger.info(f"Loaded {len(docs)} page(s)/section(s) from {source_name}")
    return docs


def chunk_document(
    docs: List[Document],
    doc_id: str
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Performs hierarchical Parent-Child chunking using tiktoken cl100k_base token boundaries.
    Parents: 1,000 tokens (100 overlap). Children: 200 tokens (20 overlap).
    """
    parent_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=PARENT_TOKENS,
        chunk_overlap=PARENT_OVERLAP
    )

    child_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=CHILD_TOKENS,
        chunk_overlap=CHILD_OVERLAP
    )

    parents_data: List[Dict[str, Any]] = []
    children_data: List[Dict[str, Any]] = []

    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", 1)

        # 1. Split section into Parent chunks (~1000 tokens)
        parent_texts = parent_splitter.split_text(doc.page_content)

        for p_text in parent_texts:
            p_text_clean = p_text.strip()
            if not p_text_clean:
                continue

            parent_id = str(uuid.uuid4())
            parents_data.append({
                "parent_id": parent_id,
                "doc_id": doc_id,
                "source": source,
                "page": page,
                "text": p_text_clean
            })

            # 2. Sub-split each Parent into Child chunks (~200 tokens)
            child_texts = child_splitter.split_text(p_text_clean)
            for c_text in child_texts:
                c_text_clean = c_text.strip()
                if not c_text_clean:
                    continue

                child_id = str(uuid.uuid4())
                children_data.append({
                    "child_id": child_id,
                    "parent_id": parent_id,
                    "doc_id": doc_id,
                    "source": source,
                    "page": page,
                    "text": c_text_clean
                })

    logger.info(
        f"Hierarchical chunking complete: {len(parents_data)} parents, "
        f"{len(children_data)} children for doc_id {doc_id[:8]}..."
    )
    return parents_data, children_data


def index_document(file_path: str) -> Dict[str, Any]:
    """Ingests and indexes a single document end-to-end with SHA-256 idempotency."""
    try:
        ensure_versioning_ready()
        client = get_qdrant_client()

        with open(file_path, "rb") as f:
            file_bytes = f.read()

        doc_id = compute_doc_id(file_bytes)
        filename = Path(file_path).name

        if is_doc_indexed(doc_id):
            logger.info(f"Document '{file_path}' (doc_id: {doc_id[:8]}...) is already indexed. Skipping.")
            return {
                "status": "already_indexed",
                "doc_id": doc_id,
                "filename": filename,
                "message": "Document is already indexed."
            }

        # --- Step 4: version-aware ingestion ---
        versioning_enabled = is_versioning_enabled()

        # First parse to get doc_family (with existing_max_version=0 for family detection)
        meta = parse_version_metadata(filename, 0)
        doc_family = meta["doc_family"]

        # Get existing max version for this family, then re-parse for correct version fallback
        existing_max_version = get_max_version_for_family(doc_family)
        meta = parse_version_metadata(filename, existing_max_version)
        doc_family = meta["doc_family"]
        version = meta["version"]
        effective_date = meta["effective_date"]
        has_explicit_version = meta["has_explicit_version"]

        # Uniqueness guard: (doc_family, version) must not exist with a different doc_id
        existing = get_doc_by_family_version(doc_family, version)
        if existing is not None and existing["doc_id"] != doc_id:
            return {
                "status": "rejected",
                "error": (
                    f"Version {version} of '{doc_family}' already exists "
                    f"(doc_id={existing['doc_id'][:8]}...). Rename the file (bump version) "
                    f"or delete the existing version first."
                ),
                "doc_id": doc_id,
                "filename": filename,
            }

        # No explicit version token + existing doc in same family with a different source: reject
        if (
            versioning_enabled
            and not has_explicit_version
            and existing_max_version > 0
        ):
            existing_doc = get_doc_by_family_version(doc_family, existing_max_version)
            if existing_doc and existing_doc.get("source") != filename:
                return {
                    "status": "rejected",
                    "error": (
                        f"'{filename}' has no version token (e.g. _v2) but '{doc_family}' "
                        f"already has '{existing_doc['source']}' at v{existing_max_version}. "
                        f"Add a version token to the filename (e.g. {doc_family}_v{existing_max_version + 1}.txt) "
                        f"or delete the existing version first."
                    ),
                    "doc_id": doc_id,
                    "filename": filename,
                }

        # Determine doc_status
        doc_status = "current"
        notice: Optional[str] = None
        if versioning_enabled:
            if version < existing_max_version:
                # Out-of-order: lower version than existing current -> superseded with notice
                doc_status = "superseded"
                notice = (
                    f"A newer version (v{existing_max_version}) of '{doc_family}' "
                    f"is already current. This upload (v{version}) is stored as superseded."
                )
            # version > existing_max_version or == -> current (supersede step happens after writes)

        docs = load_document(file_path)
        parents_data, children_data = chunk_document(docs, doc_id)

        if not children_data:
            raise ValueError(f"Document '{file_path}' produced no valid text chunks.")

        # Embed child chunks locally on CPU
        embeddings_model = get_embeddings()
        child_texts = [c["text"] for c in children_data]
        logger.info(f"Computing embeddings for {len(child_texts)} child chunks...")
        vectors = embeddings_model.embed_documents(child_texts)

        # Build Qdrant points WITH version metadata in payload
        points = [
            models.PointStruct(
                id=c["child_id"],
                vector=vector,
                payload={
                    "child_id": c["child_id"],
                    "parent_id": c["parent_id"],
                    "doc_id": c["doc_id"],
                    "source": c["source"],
                    "page": c["page"],
                    "text": c["text"],
                    "doc_family": doc_family,
                    "version": version,
                    "status": doc_status,
                }
            )
            for c, vector in zip(children_data, vectors)
        ]

        # Batch upsert points to Qdrant
        point_ids = [str(c["child_id"]) for c in children_data]
        client.upsert(
            collection_name=QDRANT_COLLECTION_NAME,
            points=points,
            wait=True
        )

        # Store parent chunks in SQLite
        store_parents(parents_data)

        # Store document metadata in SQLite
        store_document_metadata(doc_id, filename, doc_family, version, effective_date, doc_status)

        # --- Supersede step (only after all writes succeeded) ---
        if versioning_enabled and version > existing_max_version and existing_max_version > 0:
            mark_family_superseded(doc_family, exclude_doc_id=doc_id)
            sync_qdrant_doc_payload(client)

        result: Dict[str, Any] = {
            "status": "success",
            "doc_id": doc_id,
            "filename": filename,
            "doc_family": doc_family,
            "version": version,
            "doc_status": doc_status,
            "parents_count": len(parents_data),
            "children_count": len(children_data),
        }
        if notice:
            result["notice"] = notice

        bump_corpus_version()
        return result
    except Exception as e:
        # Clean up any partial writes so the older version stays current
        doc_family_for_cleanup = None
        try:
            if 'doc_id' in locals() and doc_id:
                # Get doc_family before deleting, to check if family loses its current doc
                with get_sqlite_conn() as conn:
                    cursor = conn.cursor()
                    cursor.execute("SELECT doc_family FROM documents WHERE doc_id = ?", (doc_id,))
                    row = cursor.fetchone()
                    if row:
                        doc_family_for_cleanup = row[0]
        except Exception:
            pass
        
        try:
            if 'point_ids' in locals() and point_ids:
                client.delete(
                    collection_name=QDRANT_COLLECTION_NAME,
                    points_selector=models.PointIdsList(points=point_ids),
                )
        except Exception:
            pass
        try:
            if 'doc_id' in locals() and doc_id:
                with get_sqlite_conn() as conn:
                    cursor = conn.cursor()
                    cursor.execute("DELETE FROM parents WHERE doc_id = ?", (doc_id,))
                    cursor.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
                    conn.commit()
        except Exception:
            pass
        
        # Ensure family still has a current doc after cleanup
        if doc_family_for_cleanup:
            try:
                with get_sqlite_conn() as conn:
                    cursor = conn.cursor()
                    cursor.execute(
                        "SELECT 1 FROM documents WHERE doc_family = ? AND status = 'current' LIMIT 1",
                        (doc_family_for_cleanup,)
                    )
                    if cursor.fetchone() is None:
                        # No current doc left - promote highest remaining version
                        cursor.execute(
                            "SELECT doc_id FROM documents WHERE doc_family = ? ORDER BY version DESC LIMIT 1",
                            (doc_family_for_cleanup,)
                        )
                        row = cursor.fetchone()
                        if row:
                            promote_doc_id = row[0]
                            cursor.execute(
                                "UPDATE documents SET status = 'current' WHERE doc_id = ?",
                                (promote_doc_id,)
                            )
                            conn.commit()
                            # Sync Qdrant payload for promoted doc
                            try:
                                sync_qdrant_doc_payload_for_doc(client, promote_doc_id)
                            except Exception:
                                pass
            except Exception:
                pass
        
        logger.error(f"Failed to index document '{file_path}': {e}", exc_info=True)
        raise


def retrieve_parents(
    query: str,
    top_k: int = CHILD_TOP_K,
    include_superseded: bool = False
) -> List[Dict[str, Any]]:
    """
    Hierarchical retrieval:
    1. Computes local query embedding.
    2. Searches Qdrant for top_k most similar child chunks.
    3. Gathers unique parent_ids maintaining similarity rank.
    4. Fetches full parent chunks from SQLite.
    
    When VERSIONING_ENABLED and not include_superseded, filters Qdrant search to status == "current".
    """
    try:
        client = get_qdrant_client()
        embeddings_model = get_embeddings()

        query_vector = embeddings_model.embed_query(query)

        # Build Qdrant filter: only current versions unless include_superseded or versioning disabled
        query_filter = None
        if is_versioning_enabled() and not include_superseded:
            from qdrant_client.http import models
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="status", match=models.MatchValue(value="current")
                    )
                ]
            )

        hybrid_enabled = is_hybrid_enabled()
        rerank_enabled = is_rerank_enabled()
        candidate_limit = max(top_k * 3, 20) if (hybrid_enabled or rerank_enabled) else top_k

        search_result = client.query_points(
            collection_name=QDRANT_COLLECTION_NAME,
            query=query_vector,
            limit=candidate_limit,
            with_payload=True,
            query_filter=query_filter
        )

        scored_points = search_result.points
        dense_count = len(scored_points)
        bm25_count = 0
        candidate_children: List[Dict[str, Any]] = []

        if hybrid_enabled:
            bm25_index = get_bm25_index(client, include_superseded=include_superseded)
            bm25_ids = bm25_index.search(query, candidate_limit)
            bm25_count = len(bm25_ids)
            dense_ids: List[str] = []
            parent_by_child: Dict[str, str] = dict(bm25_index.parent_by_child)
            text_by_child: Dict[str, str] = dict(getattr(bm25_index, "text_by_child", {}) or {})
            dense_score_by_child: Dict[str, float] = {}
            for pt in scored_points:
                payload = pt.payload or {}
                cid = str(payload.get("child_id") or pt.id)
                dense_ids.append(cid)
                dense_score_by_child[cid] = float(pt.score) if hasattr(pt, "score") and pt.score is not None else 0.0
                if payload.get("parent_id"):
                    parent_by_child[cid] = str(payload["parent_id"])
                if payload.get("text"):
                    text_by_child[cid] = str(payload["text"])
            fused_pool_limit = candidate_limit if rerank_enabled else top_k
            fused = reciprocal_rank_fusion([dense_ids, bm25_ids], k=60, top_n=fused_pool_limit)
            for cid, fused_score in fused:
                pid = parent_by_child.get(cid)
                if pid:
                    candidate_children.append({
                        "child_id": cid,
                        "parent_id": pid,
                        "text": text_by_child.get(cid),
                        "score": dense_score_by_child.get(cid, fused_score),
                    })
        else:
            for pt in scored_points:
                if pt.payload and "parent_id" in pt.payload:
                    score_val = float(pt.score) if hasattr(pt, "score") and pt.score is not None else 0.0
                    candidate_children.append({
                        "child_id": str(pt.payload.get("child_id") or pt.id),
                        "parent_id": pt.payload["parent_id"],
                        "text": pt.payload.get("text"),
                        "score": score_val,
                    })

        kept_children = candidate_children[:top_k]
        parent_rerank_scores: Dict[str, float] = {}
        rerank_ran = False
        pool_size = len(candidate_children)
        if rerank_enabled:
            pool = [c for c in candidate_children if c.get("text")]
            pool_size = len(pool)
            if pool:
                try:
                    reranker = reranker_mod.get_reranker()
                    pairs = [(query, str(c["text"])) for c in pool]
                    rerank_scores = [float(s) for s in reranker.predict(pairs)]
                    if len(rerank_scores) != len(pool):
                        raise ValueError(f"Reranker returned {len(rerank_scores)} scores for {len(pool)} pairs")
                    order = sorted(range(len(pool)), key=lambda i: rerank_scores[i], reverse=True)
                    kept_children = [pool[i] for i in order[:top_k]]
                    for i in order[:top_k]:
                        pid = pool[i]["parent_id"]
                        parent_rerank_scores[pid] = max(rerank_scores[i], parent_rerank_scores.get(pid, float("-inf")))
                    rerank_ran = True
                except Exception as e:
                    logger.warning(f"Reranking failed, falling back to un-reranked order: {e}")
                    kept_children = candidate_children[:top_k]
                    parent_rerank_scores = {}
                    rerank_ran = False

        ranked_entries: List[Tuple[str, float]] = [(c["parent_id"], c["score"]) for c in kept_children]

        # Collect unique parent IDs while preserving ranking
        unique_parent_ids: List[str] = []
        parent_sim: Dict[str, float] = {}
        seen = set()

        for pid, score_val in ranked_entries:
            if pid not in seen:
                seen.add(pid)
                unique_parent_ids.append(pid)
                parent_sim[pid] = score_val
            else:
                parent_sim[pid] = max(parent_sim.get(pid, 0.0), score_val)

        retrieval_mode = "hybrid" if hybrid_enabled else "dense"
        logger.info(
            f"Retrieval mode={retrieval_mode} dense={dense_count} bm25={bm25_count} | Query: '{query[:40]}' | Retrieved {len(ranked_entries)} children -> {len(unique_parent_ids)} unique parents (include_superseded: {include_superseded})"
        )
        logger.info(f"rerank={'on' if rerank_ran else 'off'} pool={pool_size} kept={len(kept_children)}")

        parents = get_parents_by_ids(unique_parent_ids)
        for p in parents:
            p["similarity_score"] = parent_sim.get(p["parent_id"], 0.0)
            if rerank_ran:
                p["rerank_score"] = parent_rerank_scores.get(p["parent_id"], 0.0)
            p["is_relevant"] = False  # Set by grader
        return parents
    except Exception as e:
        logger.error(f"Error during hierarchical parent retrieval: {e}", exc_info=True)
        return []
