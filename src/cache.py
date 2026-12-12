"""SQLite 本地快取模組，降低重複 API 請求並提升載入速度。"""

import json
import os
import sqlite3
import time
from typing import Any, Optional

from src.config import CACHE_DB_PATH, DATA_DIR


class LocalCache:
    """輕量級 SQLite Key-Value 快取，支援 TTL 過期機制。"""

    def __init__(self, db_path: str = CACHE_DB_PATH) -> None:
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) or DATA_DIR, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        try:
            with conn:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS cache_entries (
                        cache_key TEXT PRIMARY KEY,
                        payload TEXT NOT NULL,
                        expires_at REAL NOT NULL
                    )
                    """
                )
        finally:
            conn.close()

    def get(self, key: str) -> Optional[Any]:
        """讀取尚未過期的快取資料，若不存在或已過期則回傳 None。"""
        now = time.time()
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        try:
            row = conn.execute(
                "SELECT payload, expires_at FROM cache_entries WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if not row:
                return None
            payload, expires_at = row
            if now > expires_at:
                with conn:
                    conn.execute("DELETE FROM cache_entries WHERE cache_key = ?", (key,))
                return None
            return json.loads(payload)
        finally:
            conn.close()

    def set(self, key: str, value: Any, ttl_seconds: int = 900) -> None:
        """寫入快取資料並設定有效秒數。"""
        expires_at = time.time() + ttl_seconds
        payload = json.dumps(value, ensure_ascii=False, default=str)
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO cache_entries (cache_key, payload, expires_at)
                    VALUES (?, ?, ?)
                    """,
                    (key, payload, expires_at),
                )
        finally:
            conn.close()


cache = LocalCache()
