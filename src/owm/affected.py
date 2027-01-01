"""Active notes a change may have made untrue: those tied to its files, or naming a file it removed."""

from pathlib import PurePosixPath
import re

from .errors import RequestError

LIMIT = 80


def _paths(req, key):
    paths = req.get(key) or []
    if not isinstance(paths, list) or not all(isinstance(p, str) and p for p in paths):
        raise RequestError(f"{key} must be a list of repository paths")
    return set(paths)


def affected(state, req: dict) -> list[dict]:
    """Notes about a removed file come first, then the most served ones."""
    changed, removed, limit = _paths(req, "changed"), _paths(req, "removed"), req.get("limit", LIMIT)
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise RequestError("limit must be a positive integer")
    names = sorted({PurePosixPath(p).name for p in removed})
    named = re.compile(r"(?<![\w.-])(?:" + "|".join(map(re.escape, names)) + r")(?![\w-])") if names else None
    found = []
    for row in state.all("SELECT id, kind, text, (SELECT COUNT(*) FROM served WHERE item = items.id) AS served "
                         "FROM items WHERE archived = 0 AND stale = 0 AND pointer IS NULL"):
        paths = state.anchors(row["id"])["path"]
        gone = bool(removed.intersection(paths) or (named and named.search(row["text"])))
        if gone or changed.intersection(paths):
            found.append((not gone, -row["served"], row["id"], {"id": row["id"], "kind": row["kind"], "text": row["text"],
                                                                "paths": paths}))
    return [note for *_, note in sorted(found, key=lambda entry: entry[:3])[:limit]]
