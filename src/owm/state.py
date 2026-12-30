"""SQLite: the append-only event log (source of truth) and the projected state derived from it.

Projection tables can be dropped and rebuilt by replaying the log. `secure_delete` and a
rollback journal make redacted or deleted text overwritten in place, so forgetting
erases from this file at once.
"""

import json
import sqlite3
from pathlib import Path

LOG = """
CREATE TABLE IF NOT EXISTS events(
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  id TEXT NOT NULL UNIQUE,
  type TEXT NOT NULL,
  at TEXT NOT NULL,
  payload TEXT NOT NULL,
  forgotten INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

PROJECTION_TABLES = ("items", "anchors", "needs", "changes", "touched", "served", "credits", "inherited", "checks",
                     "offered", "rejected")
PROJECTION = """
CREATE TABLE IF NOT EXISTS items(
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, text TEXT NOT NULL, event TEXT NOT NULL, origin TEXT,
  seq INTEGER NOT NULL, at TEXT NOT NULL,
  alpha REAL NOT NULL DEFAULT 1, beta REAL NOT NULL DEFAULT 1,
  stale INTEGER NOT NULL DEFAULT 0, contested INTEGER NOT NULL DEFAULT 0, archived INTEGER NOT NULL DEFAULT 0,
  pointer TEXT, closed_seen INTEGER NOT NULL DEFAULT 0, need_digests TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS anchors(item TEXT NOT NULL, kind TEXT NOT NULL, value TEXT NOT NULL,
  PRIMARY KEY(item, kind, value));
CREATE INDEX IF NOT EXISTS anchors_by_value ON anchors(kind, value);
CREATE TABLE IF NOT EXISTS needs(id TEXT PRIMARY KEY, digest TEXT, currency TEXT,
  relations TEXT NOT NULL DEFAULT '[]', refs TEXT NOT NULL DEFAULT '[]');
CREATE TABLE IF NOT EXISTS changes(id TEXT PRIMARY KEY, status TEXT, attempts INTEGER NOT NULL DEFAULT 0,
  closed_by TEXT);
CREATE TABLE IF NOT EXISTS touched(change TEXT NOT NULL, path TEXT NOT NULL, PRIMARY KEY(change, path));
CREATE INDEX IF NOT EXISTS touched_by_path ON touched(path);
CREATE TABLE IF NOT EXISTS served(change TEXT NOT NULL, item TEXT NOT NULL, rank INTEGER NOT NULL,
  event TEXT NOT NULL, PRIMARY KEY(change, item, event));
CREATE TABLE IF NOT EXISTS credits(item TEXT NOT NULL, event TEXT NOT NULL, at TEXT NOT NULL,
  signal TEXT NOT NULL, d_alpha REAL NOT NULL, d_beta REAL NOT NULL);
CREATE INDEX IF NOT EXISTS credits_by_item ON credits(item);
CREATE TABLE IF NOT EXISTS inherited(item TEXT NOT NULL, occasion TEXT NOT NULL, PRIMARY KEY(item, occasion));
CREATE TABLE IF NOT EXISTS checks(event TEXT PRIMARY KEY, change TEXT, digest TEXT, status TEXT);
CREATE TABLE IF NOT EXISTS offered(id TEXT PRIMARY KEY, members TEXT NOT NULL, changes TEXT NOT NULL,
  statement TEXT NOT NULL, home TEXT NOT NULL, confidence REAL NOT NULL);
CREATE TABLE IF NOT EXISTS rejected(id TEXT PRIMARY KEY, members TEXT NOT NULL, changes INTEGER NOT NULL);
"""


class State:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.db = sqlite3.connect(str(self.path), isolation_level=None, timeout=10)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=DELETE")
        self.db.execute("PRAGMA secure_delete=ON")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript(LOG)
        self.db.executescript(PROJECTION)

    # -- plumbing
    def x(self, sql, params=()):
        return self.db.execute(sql, params)

    def all(self, sql, params=()):
        return self.db.execute(sql, params).fetchall()

    def one(self, sql, params=()):
        return self.db.execute(sql, params).fetchone()

    def occasions(self, item) -> set[str]:
        """Where a lesson was met: its change, or itself when noted outside any, and those of the items merged into it."""
        row = self.item(item)
        return {row["origin"] or item} | {r["occasion"] for r in self.all("SELECT occasion FROM inherited WHERE item = ?", (item,))}

    def begin(self):
        self.db.execute("BEGIN IMMEDIATE")

    def commit(self):
        self.db.execute("COMMIT")

    def rollback(self):
        if self.db.in_transaction:
            self.db.execute("ROLLBACK")

    def close(self):
        self.rollback()
        self.db.close()

    # -- meta
    def get(self, key, default=None):
        row = self.one("SELECT value FROM meta WHERE key = ?", (key,))
        return json.loads(row["value"]) if row else default

    def put(self, key, value):
        self.x("INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
               (key, json.dumps(value)))

    # -- log
    def has_event(self, event_id) -> bool:
        return self.one("SELECT 1 FROM events WHERE id = ?", (event_id,)) is not None

    def append(self, event: dict) -> int:
        cur = self.x("INSERT INTO events(id, type, at, payload) VALUES(?, ?, ?, ?)",
                     (event["id"], event["type"], event["at"], json.dumps(event, sort_keys=True)))
        return cur.lastrowid

    def last_seq(self) -> int:
        return self.one("SELECT COALESCE(MAX(seq), 0) AS s FROM events")["s"]

    def events(self, include_forgotten=False):
        where = "" if include_forgotten else "WHERE forgotten = 0"
        for row in self.all(f"SELECT seq, payload FROM events {where} ORDER BY seq"):
            yield row["seq"], json.loads(row["payload"])

    def reset_projection(self):
        for table in PROJECTION_TABLES:   # plain statements: executescript would commit the open transaction
            self.x(f"DROP TABLE IF EXISTS {table}")
        for statement in PROJECTION.split(";"):
            if statement.strip():
                self.x(statement)

    # -- reads used by the projector, recall and proposals
    def item(self, item_id):
        return self.one("SELECT * FROM items WHERE id = ?", (item_id,))

    def anchors(self, item_id) -> dict[str, list[str]]:
        out = {"path": [], "need": [], "change": []}
        for row in self.all("SELECT kind, value FROM anchors WHERE item = ? ORDER BY kind, value", (item_id,)):
            out[row["kind"]].append(row["value"])
        return out

    def items_anchored(self, kind, value) -> list[str]:
        return [r["item"] for r in self.all("SELECT item FROM anchors WHERE kind = ? AND value = ? ORDER BY item",
                                            (kind, value))]

    def flagged_on(self, change, item) -> bool:
        """Whether the last feedback on item since it was first served to change says it misled."""
        row = self.one(
            "SELECT c.signal FROM credits c JOIN events e ON e.id = c.event "
            "WHERE c.item = ? AND c.signal LIKE 'feedback.%' AND e.seq > "
            "(SELECT MIN(e2.seq) FROM served s JOIN events e2 ON e2.id = s.event WHERE s.change = ? AND s.item = ?) "
            "ORDER BY e.seq DESC LIMIT 1", (item, change, item))
        return row is not None and row["signal"] in ("feedback.misleading", "feedback.wrong")

    def served_for(self, change) -> dict[str, int]:
        rows = self.all("SELECT s.item, MIN(s.rank) AS rank FROM served s JOIN items i ON i.id = s.item "
                        "WHERE s.change = ? GROUP BY s.item ORDER BY s.item", (change,))
        return {r["item"]: r["rank"] for r in rows}
