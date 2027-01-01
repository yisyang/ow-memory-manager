"""Fold contract events into the SQLite state, and derive graph-store changes from that state.

Replaying the log through `Projector.apply` from an empty projection reproduces the same
state, so every handler reads only the state and the event (never the clock).
Graph ops are always computed from the state after the event (`item_ops`, `need_ops`,
`change_ops`), which keeps incremental updates and full rebuilds identical.
"""

import hashlib
import json
import math

from .errors import RequestError
from .paths import clean_path
from .secrets import redact
from .store.port import Edge, Node, Ops


def touched_entities(ops: Ops) -> set[str]:
    """Graph node ids whose own ops an event's Ops changed (files are owned by no one)."""
    ids = set(ops.nodes) | set(ops.delete) | {src for src, _ in ops.clear_out}
    return {i for i in ids if i.startswith(("m-", "n:", "c:"))}

OW_TYPES = ("need.snapshot", "change.status", "task.completed", "check.result", "review.recorded",
            "change.closed", "change.disposed", "recall.served", "observation", "feedback", "resolution")
INTERNAL_TYPES = ("owm.forget", "owm.offered")
OBS_KINDS = ("pitfall", "tool-quirk", "context-hint", "plan-miss", "round-lesson", "preference")
EXECUTION_KINDS = ("pitfall", "tool-quirk")   # fast-forward closure credits only these
MAX_TEXT = 1000

# learning
GAMMA = 0.97            # decay toward the Beta(1, 1) prior at each closed change
ARCHIVE_AFTER = 5       # closed changes an item must have lived through before it can be archived
ARCHIVE_BELOW = 0.3     # posterior mean under which a seasoned item is archived
SIGNALS = {             # (d_alpha, d_beta) before the rank weight
    "review.first-pass": (1.0, 0.0),
    "review.blocked": (0.0, 0.3),
    "change.closed": (1.0, 0.0),
    "change.regressed": (0.0, 0.3),
    "plan-miss": (0.0, 1.0),
    "round-lesson.kept": (1.5, 0.0),
    "round-lesson.reverted": (0.0, 1.5),
}

# graph
ANCHOR_WEIGHT = {"path": 1.0, "need": 1.0, "change": 0.6}
REFERENCES_WEIGHT = 0.6
RELATION_WEIGHT = 0.8
TOUCHED_WEIGHT = 0.4
CO_CHANGED_WEIGHT = 0.5
BIG_CHANGE = 30         # changes touching more files are treated as mechanical: no co-change edges
NEED_EDGE_TYPES = ("REFERENCES", "CONSTRAINS", "REQUIRES", "RELATES")


def item_id_for(event_id: str) -> str:
    return "m-" + hashlib.sha256(event_id.encode()).hexdigest()[:16]


def rank_weight(rank: int) -> float:
    return 1.0 / (1.0 + 0.25 * max(rank, 0))


def file_node(path: str) -> Node:
    words = path.replace("/", " ").replace("_", " ").replace(".", " ").replace("-", " ")
    return Node("f:" + path, "file", f"{path} {words}")


def need_node(need: str) -> Node:
    return Node("n:" + need, "need", need)


def change_node(change: str) -> Node:
    return Node("c:" + change, "change", change)


def _str(value, what) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 200:
        raise RequestError(f"{what} must be a non-empty string")
    return value.strip()


def _list(value, what) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if not isinstance(value, list):
        raise RequestError(f"{what} must be a list")
    return value


def validate_envelope(event, project: str) -> dict:
    if not isinstance(event, dict):
        raise RequestError("event must be an object")
    if event.get("contract") != 1:
        raise RequestError("event contract must be 1")
    _str(event.get("id"), "id")
    _str(event.get("type"), "type")
    _str(event.get("at"), "at")
    if event.get("project") != project:
        raise RequestError("event project does not match the request project")
    for key in ("subject", "data"):
        if event.get(key) is None:
            event[key] = {}
        if not isinstance(event[key], dict):
            raise RequestError(f"{key} must be an object")
    if event["type"].startswith("owm."):
        raise RequestError("owm.* event types are internal")
    return event


def sanitize(event: dict) -> dict:
    """Redact credentials before the event is written to the log."""
    data = event.get("data") or {}
    for key in ("text", "reason"):
        if isinstance(data.get(key), str):
            data[key], _ = redact(data[key])
    return event


class Projector:
    def __init__(self, state, embedder, scope: str = "local"):
        self.s = state
        self.embedder = embedder
        self.scope = scope

    def apply(self, seq: int, event: dict, *, replay=False) -> Ops:
        if event["type"] == "observation":
            return self.on_observation(seq, event, replay=replay)
        handler = getattr(self, "on_" + event["type"].replace(".", "_").replace("-", "_"), None)
        return handler(seq, event) if handler else Ops()   # unknown types stay in the log, ignored

    # ---------------------------------------------------------------- graph ops from state
    def item_ops(self, item_id: str, ops: Ops | None = None) -> Ops:
        ops = ops or Ops()
        row = self.s.item(item_id)
        if row is None:
            ops.delete.add(item_id)
            return ops
        ops.clear_out.append((item_id, ("ANCHORS",)))
        ops.node(Node(item_id, "memory", row["text"], tuple(self.embedder.embed(row["text"]))))
        anchors = self.s.anchors(item_id)
        for path in anchors["path"]:
            ops.node(file_node(path))
            ops.edge(Edge(item_id, "f:" + path, "ANCHORS", ANCHOR_WEIGHT["path"]))
        for need in anchors["need"]:
            ops.node(need_node(need))
            ops.edge(Edge(item_id, "n:" + need, "ANCHORS", ANCHOR_WEIGHT["need"]))
        for change in anchors["change"]:
            ops.node(change_node(change))
            ops.edge(Edge(item_id, "c:" + change, "ANCHORS", ANCHOR_WEIGHT["change"]))
        return ops

    def need_ops(self, need: str, ops: Ops | None = None) -> Ops:
        ops = ops or Ops()
        row = self.s.one("SELECT * FROM needs WHERE id = ?", (need,))
        ops.node(need_node(need))
        if row is None:
            return ops
        ops.clear_out.append(("n:" + need, NEED_EDGE_TYPES))
        for path in json.loads(row["refs"]):
            ops.node(file_node(path))
            ops.edge(Edge("n:" + need, "f:" + path, "REFERENCES", REFERENCES_WEIGHT))
        for kind, target in json.loads(row["relations"]):
            edge_type = kind.upper() if kind.upper() in ("CONSTRAINS", "REQUIRES") else "RELATES"
            ops.node(need_node(target))
            ops.edge(Edge("n:" + need, "n:" + target, edge_type, RELATION_WEIGHT))
        return ops

    def change_ops(self, change: str, ops: Ops | None = None) -> Ops:
        ops = ops or Ops()
        ops.node(change_node(change))
        ops.clear_out.append(("c:" + change, ("TOUCHED",)))
        files = [r["path"] for r in self.s.all("SELECT path FROM touched WHERE change = ? ORDER BY path", (change,))]
        for path in files:
            ops.node(file_node(path))
            ops.edge(Edge("c:" + change, "f:" + path, "TOUCHED", TOUCHED_WEIGHT))
        if len(files) <= BIG_CHANGE:
            for i, a in enumerate(files):
                for b in files[i + 1:]:
                    n = self.co_count(a, b)
                    if n:
                        ops.edge(Edge("f:" + a, "f:" + b, "CO_CHANGED", CO_CHANGED_WEIGHT * math.log1p(n)))
        return ops

    def co_count(self, a: str, b: str) -> int:
        return self.s.one(
            "SELECT COUNT(*) AS n FROM touched t1 JOIN touched t2 ON t1.change = t2.change "
            "WHERE t1.path = ? AND t2.path = ? AND t1.change IN "
            f"(SELECT change FROM touched GROUP BY change HAVING COUNT(*) <= {BIG_CHANGE})", (a, b))["n"]

    def entity_ops(self, entities) -> Ops:
        """One merged Ops for the given graph node ids, computed from the current state.

        Each node's outgoing edges of the types it clears belong to it alone, so merging
        the per-entity ops of the state after a batch is the same as applying each event's ops.
        """
        ops = Ops()
        for nid in sorted(entities):
            if nid.startswith("m-"):
                self.item_ops(nid, ops)
            elif nid.startswith("n:"):
                self.need_ops(nid[2:], ops)
            elif nid.startswith("c:"):
                self.change_ops(nid[2:], ops)
        return ops

    def snapshot_ops(self) -> list[Ops]:
        ids = [("n:" + r["id"]) for r in self.s.all("SELECT id FROM needs")]
        ids += [("c:" + r["id"]) for r in self.s.all("SELECT id FROM changes UNION SELECT change AS id FROM touched")]
        ids += [r["id"] for r in self.s.all("SELECT id FROM items")]
        return [self.entity_ops(ids)]

    # ---------------------------------------------------------------- learning helpers
    def credit(self, item: str, event: dict, signal: str, weight: float = 1.0):
        da, db = SIGNALS[signal]
        da, db = da * weight, db * weight
        self.s.x("UPDATE items SET alpha = alpha + ?, beta = beta + ? WHERE id = ?", (da, db, item))
        self.s.x("INSERT INTO credits(item, event, at, signal, d_alpha, d_beta) VALUES(?, ?, ?, ?, ?, ?)",
                 (item, event["id"], event["at"], signal, da, db))

    def refresh_stale(self, items):
        for item in items:
            anchors = self.s.anchors(item)
            stale = 0
            if anchors["need"] and not anchors["path"]:
                rows = self.s.all(f"SELECT currency FROM needs WHERE id IN ({','.join('?' * len(anchors['need']))})",
                                  anchors["need"])
                stale = int(len(rows) == len(anchors["need"]) and all(r["currency"] == "retired" for r in rows))
            self.s.x("UPDATE items SET stale = ? WHERE id = ?", (stale, item))

    def delete_items(self, items) -> Ops:
        ops = Ops()
        for table, proposal in self.derived_proposals(items):
            self.s.x(f"DELETE FROM {table} WHERE id = ?", (proposal,))
        for item in items:
            for table, column in (("items", "id"), ("anchors", "item"), ("served", "item"), ("credits", "item"),
                                  ("inherited", "item")):
                self.s.x(f"DELETE FROM {table} WHERE {column} = ?", (item,))
            ops.delete.add(item)
        return ops

    def derived_proposals(self, items):
        """Offers and rejections depending on any of the given observations."""
        targets = set(items)
        for table in ("offered", "rejected"):
            for row in self.s.all(f"SELECT id, members FROM {table}"):
                if targets.intersection(json.loads(row["members"])):
                    yield table, row["id"]

    @staticmethod
    def _change(event, required=True):
        change = event["subject"].get("change") or event["data"].get("change")
        if change is None and not required:
            return None
        return _str(change, "subject.change")

    # ---------------------------------------------------------------- OW events
    def on_need_snapshot(self, seq, event):
        data = event["data"]
        retired = {_str(n, "retired need") for n in _list(data.get("retired"), "retired")}
        touched = set()
        for need in _list(data.get("needs"), "needs"):
            if not isinstance(need, dict):
                raise RequestError("needs entries must be objects")
            nid = _str(need.get("id"), "need id")
            currency = "retired" if nid in retired else (need.get("currency") or "current")
            refs = sorted({clean_path(r["path"] if isinstance(r, dict) else r)
                           for r in _list(need.get("references"), "references")})
            self.s.x("INSERT INTO needs(id, digest, currency, relations, refs) VALUES(?, ?, ?, ?, ?) "
                     "ON CONFLICT(id) DO UPDATE SET digest = excluded.digest, currency = excluded.currency, "
                     "relations = excluded.relations, refs = excluded.refs",
                     (nid, need.get("digest"), currency, json.dumps(_relations(need.get("relations"))),
                      json.dumps(refs)))
            touched.add(nid)
        for nid in retired - touched:
            self.s.x("INSERT INTO needs(id, currency) VALUES(?, 'retired') "
                     "ON CONFLICT(id) DO UPDATE SET currency = 'retired'", (nid,))
            touched.add(nid)
        items = sorted({i for nid in touched for i in self.s.items_anchored("need", nid)})
        self.refresh_stale(items)
        ops = Ops()
        for nid in sorted(touched):
            self.need_ops(nid, ops)
        return ops

    def on_change_status(self, seq, event):
        change = self._change(event)
        before, after = event["data"].get("from"), event["data"].get("to")
        self.s.x("INSERT INTO changes(id, status) VALUES(?, ?) ON CONFLICT(id) DO UPDATE SET status = excluded.status",
                 (change, after))
        if before == "review" and after == "in-progress":
            for item, rank in self.s.served_for(change).items():
                self.credit(item, event, "change.regressed", rank_weight(rank))
        return Ops(nodes={"c:" + change: change_node(change)})

    def on_task_completed(self, seq, event):
        change = self._change(event)
        for path in _list(event["data"].get("files"), "files"):
            self.s.x("INSERT OR IGNORE INTO touched(change, path) VALUES(?, ?)", (change, clean_path(path)))
        self.s.x("INSERT OR IGNORE INTO changes(id) VALUES(?)", (change,))
        return self.change_ops(change)

    def on_check_result(self, seq, event):
        data = event["data"]
        self.s.x("INSERT OR IGNORE INTO checks(event, change, digest, status) VALUES(?, ?, ?, ?)",
                 (event["id"], self._change(event, required=False), data.get("digest") or data.get("command"),
                  data.get("status")))
        return Ops()

    def on_review_recorded(self, seq, event):
        change = self._change(event)
        verdict = event["data"].get("verdict")
        if verdict not in ("pass", "blocked"):
            raise RequestError("review verdict must be pass or blocked")
        row = self.s.one("SELECT attempts FROM changes WHERE id = ?", (change,))
        attempt = event["data"].get("attempt")
        attempt = int(attempt) if isinstance(attempt, int) and attempt > 0 else (row["attempts"] if row else 0) + 1
        self.s.x("INSERT INTO changes(id, attempts) VALUES(?, ?) ON CONFLICT(id) DO UPDATE SET attempts = excluded.attempts",
                 (change, attempt))
        for item, rank in self.s.served_for(change).items():
            if verdict == "pass" and attempt == 1:
                if not self.s.flagged_on(change, item):   # success never outweighs "this misled me"
                    self.credit(item, event, "review.first-pass", rank_weight(rank))
            elif verdict == "blocked":
                self.credit(item, event, "review.blocked", rank_weight(rank))
        return Ops()

    def on_change_closed(self, seq, event):
        change = self._change(event)
        closed_by = event["data"].get("closed_by") or "human"
        self.s.x("INSERT INTO changes(id, status, closed_by) VALUES(?, 'closed', ?) "
                 "ON CONFLICT(id) DO UPDATE SET status = 'closed', closed_by = excluded.closed_by", (change, closed_by))
        for item, rank in self.s.served_for(change).items():
            kind = self.s.item(item)["kind"]
            if closed_by == "fast-forward" and kind not in EXECUTION_KINDS:
                continue   # fast-forward is acceptance of execution, never of intent
            if self.s.flagged_on(change, item):
                continue   # an item flagged as misleading on this change earns nothing from its success
            self.credit(item, event, "change.closed", rank_weight(rank))
        self.s.x("UPDATE items SET alpha = 1 + ? * (alpha - 1), beta = 1 + ? * (beta - 1), "
                 "closed_seen = closed_seen + 1 WHERE seq < ?", (GAMMA, GAMMA, seq))
        self.s.x("UPDATE items SET archived = 1 WHERE archived = 0 AND pointer IS NULL AND closed_seen >= ? "
                 "AND alpha / (alpha + beta) < ?", (ARCHIVE_AFTER, ARCHIVE_BELOW))
        return Ops(nodes={"c:" + change: change_node(change)})

    def on_change_disposed(self, seq, event):
        change = self._change(event)
        data = event["data"]
        destinations = [clean_path(p) for p in _list(data.get("destinations"), "destinations")]
        for handoff in _list(data.get("handoffs"), "handoffs"):
            if isinstance(handoff, dict):
                destinations += [clean_path(p) for p in _list(handoff.get("destinations"), "destinations")]
        destinations = sorted(set(destinations))
        ops = Ops()
        for item in self.s.items_anchored("change", change):
            self.s.x("DELETE FROM anchors WHERE item = ? AND kind = 'change' AND value = ?", (item, change))
            for path in destinations:
                self.s.x("INSERT OR IGNORE INTO anchors(item, kind, value) VALUES(?, 'path', ?)", (item, path))
            self.refresh_stale([item])
            self.item_ops(item, ops)
        return ops

    def on_recall_served(self, seq, event):
        change = self._change(event, required=False)
        if change is None:
            return Ops()   # nothing to credit later without a change
        for position, entry in enumerate(_list(event["data"].get("items"), "items")):
            item = entry.get("id") if isinstance(entry, dict) else entry
            rank = entry.get("rank", position) if isinstance(entry, dict) else position
            if isinstance(item, str) and self.s.item(item) is not None:
                self.s.x("INSERT OR IGNORE INTO served(change, item, rank, event) VALUES(?, ?, ?, ?)",
                         (change, item, int(rank), event["id"]))
        return Ops()

    def on_observation(self, seq, event, *, replay=False):
        data, subject = event["data"], event["subject"]
        kind = data.get("kind")
        if kind not in OBS_KINDS:
            raise RequestError(f"observation kind must be one of {OBS_KINDS}")
        if kind == "preference" and self.scope == "team":
            raise RequestError("preference observations are local-scope only")
        text = data.get("text")
        if not isinstance(text, str) or not text.strip():
            raise RequestError("observation text is required")
        text = text.strip()
        if len(text) > MAX_TEXT:
            raise RequestError(f"observation text exceeds {MAX_TEXT} characters")
        if kind == "round-lesson" and (data.get("refers") is not None or data.get("outcome") is not None):
            # the trial result of an earlier lesson: credit that lesson, store nothing new
            refers, outcome = _str(data.get("refers"), "refers"), data.get("outcome")
            if outcome not in ("kept", "reverted"):
                raise RequestError("round-lesson outcome must be kept or reverted")
            lesson = self.s.item(refers)
            if lesson is None:
                raise RequestError(f"round-lesson refers to unknown item {refers}")
            if not replay and lesson["kind"] != "round-lesson":
                raise RequestError(f"{refers} is not a round-lesson")
            self.credit(refers, event, f"round-lesson.{outcome}")
            return Ops()
        paths = sorted({clean_path(p) for p in _list(data.get("about"), "about")})
        needs = sorted({_str(n, "need") for n in _list(subject.get("needs"), "needs") + _list(data.get("needs"), "needs")})
        change = self._change(event, required=False)
        item = item_id_for(event["id"])
        digests = {n: r["digest"] for n in needs
                   for r in [self.s.one("SELECT digest FROM needs WHERE id = ?", (n,))] if r and r["digest"]}
        self.s.x("INSERT OR IGNORE INTO items(id, kind, text, event, origin, seq, at, need_digests) "
                 "VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
                 (item, kind, text, event["id"], change, seq, event["at"], json.dumps(digests, sort_keys=True)))
        rows = [("path", p) for p in paths] + [("need", n) for n in needs] + ([("change", change)] if change else [])
        for akind, value in rows:
            self.s.x("INSERT OR IGNORE INTO anchors(item, kind, value) VALUES(?, ?, ?)", (item, akind, value))
        self.refresh_stale([item])
        if kind == "plan-miss" and change:
            for other, rank in self.s.served_for(change).items():
                theirs = self.s.anchors(other)
                if set(theirs["path"]) & set(paths) or set(theirs["need"]) & set(needs):
                    self.credit(other, event, "plan-miss", rank_weight(rank))
        return self.item_ops(item)

    def on_feedback(self, seq, event):
        data = event["data"]
        item, verdict = data.get("item"), data.get("verdict")
        if verdict not in ("helpful", "misleading", "wrong", "merged", "outdated"):
            raise RequestError("feedback verdict must be helpful, misleading, wrong, merged or outdated")
        _str(item, "feedback item")
        if self.s.item(item) is None:
            raise RequestError(f"feedback refers to unknown item {item}")
        if verdict == "merged":
            return self._merge(item, _str(data.get("into"), "feedback into"), event)
        if verdict == "outdated":   # true when written, so nothing counts against it; it is just no longer served
            self.s.x("UPDATE items SET archived = 1 WHERE id = ?", (item,))
            return Ops()
        if verdict == "helpful":
            self.s.x("UPDATE items SET alpha = alpha + 2, contested = 0 WHERE id = ?", (item,))
            da, db = 2.0, 0.0
        else:
            self.s.x("UPDATE items SET beta = beta + 2, contested = contested OR ? WHERE id = ?",
                     (int(verdict == "wrong"), item))
            da, db = 0.0, 2.0
        self.s.x("INSERT INTO credits(item, event, at, signal, d_alpha, d_beta) VALUES(?, ?, ?, ?, ?, ?)",
                 (item, event["id"], event["at"], f"feedback.{verdict}", da, db))
        return Ops()

    def _merge(self, item, into, event):
        """A newer item says what this one said: it takes over the evidence and the occasions."""
        old, new = self.s.item(item), self.s.item(into)
        if event["data"].get("into_forgotten"):   # the newer item was deleted; what it replaced must not come back
            self.s.x("UPDATE items SET archived = 1 WHERE id = ?", (item,))
            return Ops()
        if new is None or new["archived"] or item == into:
            raise RequestError(f"feedback merged needs another, active item to merge into, not {into}")
        if old["archived"]:
            raise RequestError(f"{item} is already archived")
        self.s.x("UPDATE items SET archived = 1 WHERE id = ?", (item,))
        self.s.x("UPDATE items SET alpha = alpha + ?, beta = beta + ? WHERE id = ?", (old["alpha"] - 1, old["beta"] - 1, into))
        self.s.x("INSERT INTO credits(item, event, at, signal, d_alpha, d_beta) VALUES(?, ?, ?, 'feedback.merged', ?, ?)",
                 (into, event["id"], event["at"], old["alpha"] - 1, old["beta"] - 1))
        for occasion in self.s.occasions(item):
            self.s.x("INSERT OR IGNORE INTO inherited(item, occasion) VALUES(?, ?)", (into, occasion))
        return Ops()

    def on_resolution(self, seq, event):
        data = event["data"]
        proposal, outcome = data.get("proposal"), data.get("outcome")
        if outcome not in ("promoted", "rejected"):
            raise RequestError("resolution outcome must be promoted or rejected")
        _str(proposal, "proposal")
        offered = self.s.one("SELECT * FROM offered WHERE id = ?", (proposal,))
        if offered is None:
            raise RequestError(f"unknown or already resolved proposal {proposal}")
        members = json.loads(offered["members"])
        if outcome == "promoted":
            destination = clean_path(data.get("destination"))
            for item in members:
                self.s.x("UPDATE items SET pointer = ? WHERE id = ?", (destination, item))
        else:
            self.s.x("INSERT OR REPLACE INTO rejected(id, members, changes) VALUES(?, ?, ?)",
                     (proposal, offered["members"], len(json.loads(offered["changes"]))))
        self.s.x("DELETE FROM offered WHERE id = ?", (proposal,))
        return Ops()

    # ---------------------------------------------------------------- internal events
    def on_owm_forget(self, seq, event):
        return self.delete_items(event["data"].get("items", []))

    def on_owm_offered(self, seq, event):
        self.s.x("DELETE FROM offered")
        for p in event["data"].get("proposals", []):
            self.s.x("INSERT INTO offered(id, members, changes, statement, home, confidence) VALUES(?, ?, ?, ?, ?, ?)",
                     (p["id"], json.dumps(p["supersedes"]), json.dumps(p["evidence"]), p["statement"], p["home"],
                      p["confidence"]))
        return Ops()


def _relations(value) -> list[list[str]]:
    out = set()
    if isinstance(value, dict):
        for kind, targets in value.items():
            for target in _list(targets, "relation targets"):
                out.add((_str(kind, "relation"), _str(target, "relation target")))
    else:
        for entry in _list(value, "relations"):
            if isinstance(entry, dict):
                out.add((_str(entry.get("type") or entry.get("kind"), "relation"),
                         _str(entry.get("target") or entry.get("need"), "target")))
            elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                out.add((_str(entry[0], "relation"), _str(entry[1], "relation target")))
            else:
                raise RequestError("relations entries must be {type, target}")
    return [list(r) for r in sorted(out)]
