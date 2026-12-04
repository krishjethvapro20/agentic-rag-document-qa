"""
Reset Data Script
=================
Deletes local persistent storage (Qdrant vector folder, SQLite parent store,
and SQLite conversation memory) to allow a clean re-indexing.
Respects DATA_DIR environment variable for isolated test/eval data dirs.
"""

import os
import sys
import shutil
import logging
from pathlib import Path

# Ensure UTF-8 console output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agentic_rag.config import get_data_dir, get_qdrant_path, get_sqlite_path, get_memory_path
from agentic_rag.stores import close_qdrant

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] - %(message)s")
logger = logging.getLogger("reset_data")


def reset():
    print("=" * 60)
    print(f"[RESET DATA] Cleaning up local stores in: {get_data_dir()}...")
    print("=" * 60)

    # Release any open Qdrant locks
    close_qdrant()

    def _handle_remove_readonly(func, path, exc_info):
        import stat
        try:
            os.chmod(path, stat.S_IWRITE)
            func(path)
        except Exception:
            pass

    qdrant_dir = get_qdrant_path()
    parents_sqlite = get_sqlite_path()
    memory_sqlite = get_memory_path()

    # 1. Delete Qdrant local directory
    if qdrant_dir.exists():
        try:
            shutil.rmtree(qdrant_dir, onerror=_handle_remove_readonly)
            print(f"  [DELETED] Qdrant storage: {qdrant_dir}")
        except Exception as e:
            print(f"  [WARNING] Could not delete {qdrant_dir}: {e}")
    else:
        print(f"  [SKIP] Qdrant storage does not exist: {qdrant_dir}")

    qdrant_dir.mkdir(parents=True, exist_ok=True)

    # 2. Delete parents SQLite database
    if parents_sqlite.exists():
        try:
            parents_sqlite.unlink()
            print(f"  [DELETED] Parents SQLite: {parents_sqlite}")
        except Exception as e:
            print(f"  [WARNING] Could not delete {parents_sqlite}: {e}")
    else:
        print(f"  [SKIP] Parents SQLite does not exist: {parents_sqlite}")

    # 3. Delete memory SQLite database
    if memory_sqlite.exists():
        try:
            memory_sqlite.unlink()
            print(f"  [DELETED] Memory SQLite: {memory_sqlite}")
        except Exception as e:
            print(f"  [WARNING] Could not delete {memory_sqlite}: {e}")
    else:
        print(f"  [SKIP] Memory SQLite does not exist: {memory_sqlite}")

    # 4. Clean up any lingering WAL/SHM journal files
    data_dir = get_data_dir()
    for extra in data_dir.glob("*.sqlite-*"):
        try:
            extra.unlink()
            print(f"  [DELETED] SQLite journal: {extra.name}")
        except Exception:
            pass

    print("=" * 60)
    print("[SUCCESS] Local persistent stores have been reset cleanly.")
    print("=" * 60)


if __name__ == "__main__":
    reset()
