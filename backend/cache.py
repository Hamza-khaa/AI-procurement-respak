"""SQLite-backed TTL cache for scraped vendor quotes."""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

DEFAULT_CACHE_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "cache.db"
DEFAULT_TTL_SECONDS = 20 * 60  # 20 minutes


class QuoteCache:
    """Persistent SQLite TTL cache keyed by catalog `item_id`."""

    def __init__(
        self,
        db_path: Path = DEFAULT_CACHE_DB_PATH,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
    ) -> None:
        self.db_path = Path(db_path)
        self.ttl_seconds = ttl_seconds
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS quote_cache (
                    item_id TEXT PRIMARY KEY,
                    scraped_at_epoch REAL NOT NULL,
                    scraped_at_iso TEXT NOT NULL,
                    vendors_scanned INTEGER NOT NULL,
                    quotes_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def get(self, item_id: str) -> Optional[dict[str, Any]]:
        """Return cached quote bundle if present and within TTL; else None."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT scraped_at_epoch, scraped_at_iso, vendors_scanned, quotes_json
                FROM quote_cache
                WHERE item_id = ?
                """,
                (item_id,),
            ).fetchone()

        if row is None:
            return None

        scraped_at_epoch, scraped_at_iso, vendors_scanned, quotes_json = row
        age_seconds = time.time() - float(scraped_at_epoch)
        if age_seconds > self.ttl_seconds:
            return None

        return {
            "scraped_at_epoch": float(scraped_at_epoch),
            "scraped_at_iso": str(scraped_at_iso),
            "vendors_scanned": int(vendors_scanned),
            "quotes": json.loads(quotes_json),
        }

    def set(
        self,
        item_id: str,
        quotes: list[dict[str, Any]],
        vendors_scanned: int,
    ) -> str:
        """Store or overwrite cached vendor quotes for `item_id` and return ISO timestamp."""
        now_epoch = time.time()
        now_iso = datetime.fromtimestamp(now_epoch, tz=timezone.utc).isoformat()
        payload = json.dumps(quotes, ensure_ascii=False)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO quote_cache (
                    item_id, scraped_at_epoch, scraped_at_iso, vendors_scanned, quotes_json
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(item_id) DO UPDATE SET
                    scraped_at_epoch = excluded.scraped_at_epoch,
                    scraped_at_iso = excluded.scraped_at_iso,
                    vendors_scanned = excluded.vendors_scanned,
                    quotes_json = excluded.quotes_json
                """,
                (item_id, now_epoch, now_iso, vendors_scanned, payload),
            )
            conn.commit()
        return now_iso

    def invalidate(self, item_id: str) -> None:
        """Remove a single `item_id` from the cache."""
        with self._connect() as conn:
            conn.execute("DELETE FROM quote_cache WHERE item_id = ?", (item_id,))
            conn.commit()

    def clear(self) -> None:
        """Clear all cached entries."""
        with self._connect() as conn:
            conn.execute("DELETE FROM quote_cache")
            conn.commit()
