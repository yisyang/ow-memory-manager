"""Machine-wide notes and explicit ratings, independent of project event logs."""

import re
import sqlite3
from contextlib import contextmanager

from .errors import RequestError
from .paths import data_root

LIBRARY_ID = "library"
ITEM_PREFIX = "lib:"
NOTE_ID = re.compile(r"lib:[A-Za-z0-9_-][A-Za-z0-9._-]{0,123}")
NOTE_SOURCE = re.compile(r"(?:^|[\s(])((?:[^\s()]*?/)?docs/knowledge/[^\s()#]+\.md(?:#[\w.-]+)?)\)?$")
SCHEMA = """
CREATE TABLE IF NOT EXISTS notes(id TEXT PRIMARY KEY, text TEXT NOT NULL, source TEXT NOT NULL, at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS ratings(
  seq INTEGER PRIMARY KEY,
  event TEXT NOT NULL UNIQUE,
  item TEXT NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
  project TEXT NOT NULL,
  verdict TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS ratings_by_item ON ratings(item, project, seq);
CREATE INDEX IF NOT EXISTS ratings_by_project ON ratings(project);
"""


@contextmanager
def _connect(*, create=False):
    path = data_root() / LIBRARY_ID / "library.sqlite3"
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    elif not path.exists():
        yield None
        return
    db = sqlite3.connect(path, timeout=4)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA secure_delete = ON")
        db.executescript(SCHEMA)
        with db:
            yield db
    finally:
        db.close()


def load(items, at):
    if not isinstance(items, list):
        raise RequestError("items must be a list")
    notes = {}
    for item in items:
        if not isinstance(item, dict):
            raise RequestError("library items must be objects")
        ident, text = item.get("id"), item.get("text")
        if not isinstance(ident, str) or not NOTE_ID.fullmatch(ident):
            raise RequestError("library item ID must be lib: followed by its heading anchor")
        if ident in notes:
            raise RequestError(f"duplicate library item {ident}")
        if not isinstance(text, str) or len(text) > 600 or "\x00" in text:
            raise RequestError("library text must be a string of at most 600 characters")
        source = NOTE_SOURCE.search(text.rstrip())
        if source is None:
            raise RequestError("library text must end with its docs/knowledge/ note path")
        notes[ident] = (text, source[1])

    with _connect(create=True) as db:
        db.execute("BEGIN IMMEDIATE")
        removed = [(row["id"],) for row in db.execute("SELECT id FROM notes") if row["id"] not in notes]
        db.executemany("DELETE FROM notes WHERE id = ?", removed)
        db.executemany(
            "INSERT INTO notes VALUES (?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET "
            "text = excluded.text, source = excluded.source, at = excluded.at WHERE notes.text != excluded.text",
            [(ident, text, source, at) for ident, (text, source) in notes.items()],
        )
    return {"loaded": len(notes)}


def feedback_item(event):
    if isinstance(event, dict) and event.get("type") == "feedback" and isinstance(event.get("data"), dict):
        item = event["data"].get("item")
        if isinstance(item, str) and item.startswith(ITEM_PREFIX):
            return item
    return None


def rate(project, item, verdict, event):
    if verdict not in ("helpful", "misleading", "wrong"):
        raise RequestError("feedback verdict must be helpful, misleading or wrong")
    with _connect() as db:
        if db is not None:
            cursor = db.execute(
                "INSERT INTO ratings(event, item, project, verdict) SELECT ?, id, ?, ? FROM notes WHERE id = ? "
                "ON CONFLICT(event) DO NOTHING", (event, project, verdict, item),
            )
            if cursor.rowcount:
                return True
            if db.execute("SELECT 1 FROM ratings WHERE event = ?", (event,)).fetchone():
                return False
    raise RequestError(f"feedback refers to unknown item {item}")


def notes_for(project, item=None):
    """Get note text, combined Beta parameters and this project's latest verdict in one snapshot."""
    with _connect() as db:
        if db is None:
            return []
        where, parameters = ("", (project,)) if item is None else (" WHERE n.id = ?", (project, item))
        return db.execute(
            "SELECT n.*, 1 + COUNT(r.seq) FILTER (WHERE r.verdict = 'helpful') AS alpha, "
            "1 + COUNT(r.seq) FILTER (WHERE r.verdict != 'helpful') AS beta, "
            "(SELECT verdict FROM ratings WHERE item = n.id AND project = ? ORDER BY seq DESC LIMIT 1) AS verdict "
            "FROM notes n LEFT JOIN ratings r ON n.id = r.item" + where + " GROUP BY n.id", parameters,
        ).fetchall()


def withheld(row):
    return row["verdict"] in ("misleading", "wrong")


def rating_for(project, item):
    rows = notes_for(project, item)
    if not rows:
        return None
    row = rows[0]
    return {"id": item, "alpha": row["alpha"], "beta": row["beta"],
            "status": "contested" if withheld(row) else "active"}


def forget_project(project):
    with _connect() as db:
        if db is not None:
            db.execute("DELETE FROM ratings WHERE project = ?", (project,))
