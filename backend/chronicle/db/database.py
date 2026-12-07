"""SQLite database management with WAL mode and optional sqlite-vec support."""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    """Thread-safe SQLite wrapper using WAL mode and explicit write locking."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.has_sqlite_vec = False
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None

    def connect(self) -> sqlite3.Connection:
        """Open or reuse the SQLite connection."""
        with self._lock:
            if self._conn is not None:
                return self._conn
            if str(self.db_path) != ":memory:":
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                str(self.db_path),
                check_same_thread=False,
                isolation_level=None,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            self._try_load_sqlite_vec(conn)
            self._conn = conn
            return conn

    def _try_load_sqlite_vec(self, conn: sqlite3.Connection) -> None:
        """Attempt loading sqlite-vec extension if installed; otherwise use numpy fallback."""
        try:
            import sqlite_vec  # type: ignore

            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
            self.has_sqlite_vec = True
        except Exception:
            self.has_sqlite_vec = False

    def init_db(self) -> None:
        """Execute schema.sql idempotently and run safe incremental migrations."""
        sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self.transaction() as conn:
            conn.executescript(sql)
            self._migrate_phase2(conn)
            self._migrate_phase4(conn)
            self._migrate_phase5(conn)

    def _migrate_phase4(self, conn: sqlite3.Connection) -> None:
        """Upgrade older databases idempotently for Phase 4 shared world links."""
        chat_cols = {r["name"] for r in conn.execute("PRAGMA table_info(chats)").fetchall()}
        if "world_id" not in chat_cols:
            conn.execute("ALTER TABLE chats ADD COLUMN world_id TEXT NOT NULL DEFAULT ''")

    def _migrate_phase5(self, conn: sqlite3.Connection) -> None:
        """Idempotently rename legacy keywords_id columns to neutral keywords."""
        ep_cols = {r["name"] for r in conn.execute("PRAGMA table_info(episodes)").fetchall()}
        if "keywords_id" in ep_cols and "keywords" not in ep_cols:
            conn.execute("ALTER TABLE episodes RENAME COLUMN keywords_id TO keywords")

        cons_cols = {r["name"] for r in conn.execute("PRAGMA table_info(consolidations)").fetchall()}
        if "keywords_id" in cons_cols and "keywords" not in cons_cols:
            conn.execute("ALTER TABLE consolidations RENAME COLUMN keywords_id TO keywords")

    def _migrate_phase2(self, conn: sqlite3.Connection) -> None:
        """Upgrade older Phase 1 tables idempotently (composite PKs & threads.due_abs_min)."""
        # Ensure due_abs_min exists on threads
        thr_cols = {r["name"]: r for r in conn.execute("PRAGMA table_info(threads)").fetchall()}
        if "due_abs_min" not in thr_cols:
            conn.execute("ALTER TABLE threads ADD COLUMN due_abs_min INTEGER")

        # Upgrade single-column PKs on episodes, facts, threads to (chat_id, id) for CoW branching
        ep_cols = {r["name"]: r for r in conn.execute("PRAGMA table_info(episodes)").fetchall()}
        if ep_cols.get("chat_id") and int(ep_cols["chat_id"]["pk"]) == 0:
            conn.executescript(
                """
                CREATE TABLE episodes_new (
                    episode_id TEXT NOT NULL, chat_id TEXT NOT NULL, ord_from REAL NOT NULL,
                    ord_to REAL NOT NULL, source_uids TEXT NOT NULL DEFAULT '[]',
                    ig_time TEXT NOT NULL DEFAULT '', location_id TEXT NOT NULL DEFAULT '',
                    summary_en TEXT NOT NULL, keywords TEXT NOT NULL DEFAULT '',
                    quotes TEXT NOT NULL DEFAULT '[]', entities TEXT NOT NULL DEFAULT '[]',
                    witnesses TEXT NOT NULL DEFAULT '[]', visibility TEXT NOT NULL DEFAULT 'public',
                    importance INTEGER NOT NULL DEFAULT 3, status TEXT NOT NULL DEFAULT 'active',
                    source_op INTEGER, PRIMARY KEY (chat_id, episode_id),
                    FOREIGN KEY (chat_id) REFERENCES chats (chat_id) ON DELETE CASCADE
                );
                INSERT INTO episodes_new SELECT * FROM episodes;
                DROP TABLE episodes;
                ALTER TABLE episodes_new RENAME TO episodes;
                CREATE INDEX IF NOT EXISTS idx_episodes_chat_ord ON episodes (chat_id, ord_from, ord_to);
                """
            )

        fact_cols = {r["name"]: r for r in conn.execute("PRAGMA table_info(facts)").fetchall()}
        if fact_cols.get("chat_id") and int(fact_cols["chat_id"]["pk"]) == 0:
            conn.executescript(
                """
                CREATE TABLE facts_new (
                    fact_id TEXT NOT NULL, chat_id TEXT NOT NULL, statement_en TEXT NOT NULL,
                    truth TEXT NOT NULL DEFAULT 'true' CHECK (truth IN ('true','false','unknown')),
                    secrecy TEXT NOT NULL DEFAULT 'public' CHECK (secrecy IN ('public','restricted','secret')),
                    subjects TEXT NOT NULL DEFAULT '[]', knowers TEXT NOT NULL DEFAULT '[]',
                    unaware TEXT NOT NULL DEFAULT '[]', status TEXT NOT NULL DEFAULT 'active',
                    source_op INTEGER, PRIMARY KEY (chat_id, fact_id),
                    FOREIGN KEY (chat_id) REFERENCES chats (chat_id) ON DELETE CASCADE
                );
                INSERT INTO facts_new SELECT * FROM facts;
                DROP TABLE facts;
                ALTER TABLE facts_new RENAME TO facts;
                CREATE INDEX IF NOT EXISTS idx_facts_chat ON facts (chat_id, status);
                """
            )

        thr_cols = {r["name"]: r for r in conn.execute("PRAGMA table_info(threads)").fetchall()}
        if thr_cols.get("chat_id") and int(thr_cols["chat_id"]["pk"]) == 0:
            conn.executescript(
                """
                CREATE TABLE threads_new (
                    thread_id TEXT NOT NULL, chat_id TEXT NOT NULL, text_en TEXT NOT NULL,
                    entities TEXT NOT NULL DEFAULT '[]', due_ig_time TEXT NOT NULL DEFAULT '',
                    due_abs_min INTEGER, status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open','resolved','dropped')),
                    source_op INTEGER, PRIMARY KEY (chat_id, thread_id),
                    FOREIGN KEY (chat_id) REFERENCES chats (chat_id) ON DELETE CASCADE
                );
                INSERT INTO threads_new (thread_id, chat_id, text_en, entities, due_ig_time, due_abs_min, status, source_op)
                    SELECT thread_id, chat_id, text_en, entities, due_ig_time, due_abs_min, status, source_op FROM threads;
                DROP TABLE threads;
                ALTER TABLE threads_new RENAME TO threads;
                CREATE INDEX IF NOT EXISTS idx_threads_chat ON threads (chat_id, status);
                """
            )

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Yield a locked connection wrapped in a transaction."""
        conn = self.connect()
        with self._lock:
            in_tx = conn.in_transaction
            if not in_tx:
                conn.execute("BEGIN")
            try:
                yield conn
                if not in_tx and conn.in_transaction:
                    conn.execute("COMMIT")
            except Exception:
                if not in_tx and conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    def read(self) -> sqlite3.Connection:
        """Return connection for read queries (still guarded cleanly via lock when iterating)."""
        return self.connect()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
