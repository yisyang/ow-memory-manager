"""The provider service: one per project per process, holding the project lock.

Layout under paths.project_dir(project):
  state.sqlite3        event log + projection (source of truth)
  graph-<backend>/     graph store, a cache rebuilt from state whenever its sync.json
                       disagrees with the projection (crash, model change, compaction)
  lock                 flock taken for the life of the Engine
"""

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import CONTRACT, PROVIDER, __version__
from . import library
from . import proposals as proposals_mod
from . import recall as recall_mod
from .affected import affected
from .embed import default_embedder
from .errors import RequestError, Unavailable
from .paths import clean_path, project_dir
from .projector import INTERNAL_TYPES, Projector, item_id_for, sanitize, touched_entities, validate_envelope
from .state import State
from .store import backend_name, open_store

LOCK_WAIT = 4.0
EXPORT_FORMAT = "owm-export/1"


def handshake_info() -> dict:
    return {"contract": CONTRACT, "provider": PROVIDER, "version": __version__,
            "capabilities": ["ingest", "recall", "feedback", "forget", "proposals", "resolve", "export", "import",
                             "status", "affected"],
            "model_calls": False, "data_leaves_machine": False}


def event_id(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Engine:
    def __init__(self, project: str, *, wait: float = LOCK_WAIT):
        if project == library.LIBRARY_ID:
            raise RequestError(f"project id {project!r} is reserved")
        self.project = project
        self.dir = project_dir(project)
        self._lock = open(self.dir / "lock", "a+")
        deadline = time.monotonic() + wait
        while True:
            try:
                fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    self._lock.close()
                    raise Unavailable(f"project {project} is busy (another owm process holds its lock)")
                time.sleep(0.05)
        self.state = State(self.dir / "state.sqlite3")
        self.embedder = default_embedder()
        self.backend = backend_name()
        self.projector = Projector(self.state, self.embedder, self.state.get("scope", "local"))
        self._store = None
        if not self.state.get("forget_scrubbed"):
            self.state.begin()
            try:
                if self._scrub_history():
                    self._replay_projection()
                self.state.put("forget_scrubbed", True)
                self.state.commit()
            except BaseException:
                self.state.rollback()
                self.close()
                raise

    # ---------------------------------------------------------------- lifecycle
    def close(self):
        if self._store is not None:
            self._store.close()
            self._store = None
        self.state.close()
        fcntl.flock(self._lock, fcntl.LOCK_UN)
        self._lock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def graph_dir(self) -> Path:
        return self.dir / f"graph-{self.backend}"

    def _sync_marker(self) -> dict:
        return {"seq": self.state.get("projected_seq", 0), "model": self.embedder.model_id,
                "epoch": self.state.get("graph_epoch", 0)}

    @property
    def store(self):
        """The graph store, rebuilt first if it is missing or out of step with the projection."""
        if self._store is None:
            marker = self.graph_dir / "sync.json"
            current = json.loads(marker.read_text()) if marker.exists() else None
            if current != self._sync_marker():
                self._rebuild_graph()
            else:
                self._store = open_store(self.backend, self.graph_dir, self.embedder.dim)
        return self._store

    def _write_marker(self):
        tmp = self.graph_dir / "sync.json.tmp"
        tmp.write_text(json.dumps(self._sync_marker()))
        os.replace(tmp, self.graph_dir / "sync.json")

    def _rebuild_graph(self):
        """Build a fresh graph store beside the old one, then swap. Erases text the old store kept after deletes."""
        if self._store is not None:
            self._store.close()
            self._store = None
        fresh = self.dir / f"graph-{self.backend}.new"
        shutil.rmtree(fresh, ignore_errors=True)
        store = open_store(self.backend, fresh, self.embedder.dim)
        store.apply(self.projector.snapshot_ops())
        store.close()
        old = self.dir / f"graph-{self.backend}.old"
        shutil.rmtree(old, ignore_errors=True)
        if self.graph_dir.exists():
            os.replace(self.graph_dir, old)
        os.replace(fresh, self.graph_dir)
        shutil.rmtree(old, ignore_errors=True)
        self._write_marker()
        self._store = open_store(self.backend, self.graph_dir, self.embedder.dim)

    # ---------------------------------------------------------------- request context
    def configure(self, req: dict):
        """Remember the repository root and scope that OW passes in requests."""
        root = req.get("root")
        if isinstance(root, str) and root and os.path.isabs(root) and self.state.get("root") != root:
            self.state.put("root", root)
        scope = req.get("scope")
        if scope in ("local", "team") and self.state.get("scope", "local") != scope:
            self.state.put("scope", scope)
            self.projector.scope = scope

    def root(self) -> Path | None:
        root = self.state.get("root")
        return Path(root) if root and Path(root).is_dir() else None

    def provider(self) -> dict:
        return {"name": PROVIDER, "version": __version__, "index_head": self.state.get("head")}

    # ---------------------------------------------------------------- ingest
    def ingest(self, events: list, *, internal: bool = False) -> dict:
        if not isinstance(events, list):
            raise RequestError("events must be a list")
        accepted, duplicates, rejected, dirty, items = [], 0, [], set(), {}
        library_accepted = 0
        self.store   # open, or rebuild if out of step, before the projection moves on
        self.state.begin()
        try:
            for event in events:
                try:
                    if internal and isinstance(event, dict) and event.get("type") in INTERNAL_TYPES:
                        pass
                    else:
                        event = sanitize(validate_envelope(event, self.project))
                    if item := library.feedback_item(event):
                        if library.rate(self.project, item, event["data"].get("verdict"), event["id"]):
                            library_accepted += 1
                        else:
                            duplicates += 1
                        continue
                except RequestError as exc:
                    rejected.append({"id": event.get("id") if isinstance(event, dict) else None, "error": str(exc)})
                    continue
                if self.state.has_event(event["id"]):
                    duplicates += 1
                    continue
                self.state.x("SAVEPOINT ev")
                forgetting = event["type"] == "owm.forget"
                replay = False
                try:
                    seq = self.state.append(event)
                    if forgetting:
                        replay = self._scrub(set(event["data"]["items"]))
                        if not self._store.erases_on_delete:
                            self.state.put("erasure_pending", True)
                    ops = self.projector.apply(seq, event)
                    if replay:
                        self._replay_projection()
                    self.state.x("RELEASE ev")
                except RequestError as exc:
                    self.state.x("ROLLBACK TO ev")
                    self.state.x("RELEASE ev")
                    rejected.append({"id": event["id"], "error": str(exc)})
                    continue
                dirty |= touched_entities(ops)
                accepted.append(event["id"])
                if event.get("type") == "observation" and self.state.item(item_id_for(event["id"])) is not None:
                    items[event["id"]] = item_id_for(event["id"])
                if event.get("head"):
                    self.state.put("head", event["head"])
                self.state.put("projected_seq", seq)
            self.state.commit()
        except BaseException:
            self.state.rollback()
            raise
        if accepted:
            self._store.apply([self.projector.entity_ops(dirty)] if dirty else [])
            self._write_marker()
        out = {"accepted": len(accepted) + library_accepted, "duplicates": duplicates, "rejected": rejected}
        return {**out, "items": items} if items else out

    # ---------------------------------------------------------------- operations
    def recall(self, req: dict) -> dict:
        root = Path(req["root"]) if isinstance(req.get("root"), str) and Path(req["root"]).is_dir() else self.root()
        return recall_mod.recall(self.state, self.store, self.embedder, req, root, self.provider(), self.project)

    def affected(self, req: dict) -> dict:
        return {"items": affected(self.state, req)}

    def feedback(self, req: dict) -> dict:
        event = req.get("event")
        if event is None:
            item, verdict, reason = req.get("item"), req.get("verdict"), req.get("reason") or ""
            into = {"into": req["into"]} if req.get("into") else {}
            at = req.get("at") or now()
            identity = ("feedback", item, verdict, reason, at, *into.values())
            if isinstance(item, str) and item.startswith(library.ITEM_PREFIX):
                identity += (self.project,)
            event = {"contract": CONTRACT, "id": event_id(*identity), "type": "feedback",
                      "at": at, "project": self.project, "head": req.get("head"), "subject": {},
                      "data": {"item": item, "verdict": verdict, "reason": reason, **into}}
        result = self.ingest([event])
        if result["rejected"]:
            raise RequestError(result["rejected"][0]["error"])
        if ident := library.feedback_item(event):
            return {"recorded": result["accepted"] == 1, "duplicate": result["duplicates"] == 1,
                    "item": library.rating_for(self.project, ident)}
        item = self.state.item(event["data"]["item"])
        return {"recorded": result["accepted"] == 1, "duplicate": result["duplicates"] == 1,
                "item": None if item is None else {"id": item["id"], "status": _status(item),
                                                   "alpha": item["alpha"], "beta": item["beta"]}}

    def resolve(self, req: dict) -> dict:
        event = req.get("event")
        if event is None:
            proposal, outcome, destination = req.get("proposal"), req.get("outcome"), req.get("destination")
            at = req.get("at") or now()
            event = {"contract": CONTRACT, "id": event_id("resolution", proposal, outcome, destination),
                     "type": "resolution", "at": at, "project": self.project, "head": req.get("head"), "subject": {},
                     "data": {"proposal": proposal, "outcome": outcome, "destination": destination}}
        data = event.get("data") if isinstance(event, dict) else None
        proposal = data.get("proposal") if isinstance(data, dict) else None
        known = self.state.one("SELECT members FROM offered WHERE id = ?", (proposal,)) if isinstance(proposal, str) else None
        result = self.ingest([event])
        if result["rejected"]:
            raise RequestError(result["rejected"][0]["error"])
        members = json.loads(known["members"]) if known else []
        return {"resolved": result["accepted"] == 1, "duplicate": result["duplicates"] == 1,
                "outcome": data.get("outcome"), "items": members}

    def proposals(self, req: dict) -> dict:
        k = req.get("k", proposals_mod.K)
        if not isinstance(k, int) or k < 1:
            raise RequestError("k must be a positive integer")
        found = proposals_mod.compute(self.state, self.embedder, k)
        offered = sorted(r["id"] for r in self.state.all("SELECT id FROM offered"))
        if sorted(p["id"] for p in found) != offered:
            self.ingest([{"contract": CONTRACT, "id": "owm-offered-" + event_id(found, self.state.last_seq()),
                          "type": "owm.offered", "at": now(), "project": self.project, "subject": {},
                          "data": {"proposals": found}}], internal=True)
        return {"proposals": found}

    def forget(self, req: dict) -> dict:
        ids = req.get("ids") or ([req["id"]] if isinstance(req.get("id"), str) else [])
        about, change, everything = req.get("about"), req.get("change"), req.get("all") is True
        if not (ids or about or change or everything):
            raise RequestError("forget needs ids, about, change or all")
        if everything:
            return self._forget_all()
        targets = set()
        for i in ids:
            if not isinstance(i, str):
                raise RequestError("ids must be strings")
            if self.state.item(i) is not None:
                targets.add(i)
        if about:
            path = clean_path(about)
            targets |= {r["item"] for r in self.state.all(
                "SELECT item FROM anchors WHERE kind = 'path' AND (value = ? OR value LIKE ? ESCAPE '\\')",
                (path, _like_prefix(path)))}
        if change:
            targets |= {r["item"] for r in self.state.all(
                "SELECT item FROM anchors WHERE kind = 'change' AND value = ?", (change,))}
            targets |= {r["id"] for r in self.state.all("SELECT id FROM items WHERE origin = ?", (change,))}
        targets = sorted(targets)
        if not targets:
            return {"forgotten": [], "erasure": "pending" if self.state.get("erasure_pending") else "done"}
        cascaded = sorted(p for _, p in self.projector.derived_proposals(targets))
        self.ingest([{"contract": CONTRACT, "id": "owm-forget-" + event_id(targets, self.state.last_seq()),
                      "type": "owm.forget", "at": now(), "project": self.project, "subject": {},
                      "data": {"items": targets}}], internal=True)
        erasure = "pending" if self.state.get("erasure_pending") else "done"
        if erasure == "pending":
            self._spawn_compact()
        return {"forgotten": targets, "cascaded": cascaded, "erasure": erasure}

    def _scrub(self, targets):
        """Erase content in the same SQLite transaction as the forget event and projection."""
        replay = False
        for row in self.state.all(
            "SELECT id, type, payload FROM events WHERE forgotten = 0 AND type IN ('observation', 'feedback')"
        ):
            payload = json.loads(row["payload"])
            data = payload["data"]
            refers = data.get("refers") if data.get("kind") == "round-lesson" else None
            if row["type"] == "observation" and (item_id_for(row["id"]) in targets or refers in targets):
                replay |= data.get("kind") == "plan-miss"
                stub = {k: payload.get(k) for k in ("contract", "id", "type", "at", "project")}
                stub["data"] = {"forgotten": True}
                self.state.x("UPDATE events SET payload = ?, forgotten = 1 WHERE id = ?", (json.dumps(stub), row["id"]))
            elif row["type"] == "feedback" and (data.get("item") in targets or data.get("into") in targets):
                replay |= data.get("verdict") == "merged"   # evidence moved between items is counted again without it
                payload["data"] = {**data, "reason": "", **({"into_forgotten": True} if data.get("into") in targets else {})}
                self.state.x("UPDATE events SET payload = ? WHERE id = ?", (json.dumps(payload), row["id"]))
        self._scrub_offers(targets)
        return replay

    def _scrub_history(self):
        """Repair copies in legacy logs, including imported logs and interrupted forgets."""
        targets = {item for row in self.state.all("SELECT payload FROM events WHERE type = 'owm.forget'")
                   for item in json.loads(row["payload"])["data"]["items"]}
        if targets:
            self._scrub(targets)
        return bool(targets)

    def _scrub_offers(self, targets):
        # Keep membership so earlier promotions can still replay on surviving members.
        for row in self.state.all("SELECT id, payload FROM events WHERE type = 'owm.offered'"):
            payload = json.loads(row["payload"])
            changed = False
            for proposal in payload["data"]["proposals"]:
                if proposal["statement"] and targets.intersection(proposal["supersedes"]):
                    proposal["statement"] = ""
                    changed = True
            if changed:
                self.state.x("UPDATE events SET payload = ? WHERE id = ?", (json.dumps(payload), row["id"]))

    def _forget_all(self):
        """Erase the project's memory outright: log, projection and graph store."""
        library.forget_project(self.project)
        targets = [r["id"] for r in self.state.all("SELECT id FROM items ORDER BY id")]
        if self._store is not None:
            self._store.close()
            self._store = None
        self.state.close()
        for path in self.dir.iterdir():
            if path.name != "lock":
                shutil.rmtree(path) if path.is_dir() else path.unlink()
        self.state = State(self.dir / "state.sqlite3")
        self.projector = Projector(self.state, self.embedder, "local")
        return {"forgotten": targets, "erasure": "done"}

    def _spawn_compact(self):
        if os.environ.get("OWM_NO_BACKGROUND") == "1":
            return
        subprocess.Popen([sys.executable, "-m", "owm.cli", "compact", "--project", self.project, "--wait", "60"],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True, env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[1])})

    def compact(self) -> dict:
        self._rebuild_graph()
        self.state.x("VACUUM")
        self.state.put("erasure_pending", False)
        return {"compacted": True, "erasure": "done"}

    def rebuild(self) -> dict:
        """Replay the log into a fresh projection and graph store."""
        self.state.begin()
        try:
            self._replay_projection()
            self.state.commit()
        except BaseException:
            self.state.rollback()
            raise
        return self.compact() | {"events": self.state.last_seq()}

    def _replay_projection(self):
        self.state.reset_projection()
        last = 0
        for seq, event in self.state.events():
            self.state.x("SAVEPOINT replay")
            try:
                self.projector.apply(seq, event, replay=True)
                self.state.x("RELEASE replay")
            except RequestError:
                self.state.x("ROLLBACK TO replay")
                self.state.x("RELEASE replay")
            last = seq
        self.state.put("projected_seq", last)
        self.state.put("graph_epoch", self.state.get("graph_epoch", 0) + 1)

    def export(self) -> dict:
        events, tombstones = [], []
        for row in self.state.all("SELECT payload, forgotten FROM events ORDER BY seq"):
            payload = json.loads(row["payload"])
            if row["forgotten"]:
                tombstones.append(payload)
            else:
                events.append(payload)
        meta = {k: self.state.get(k) for k in ("root", "scope", "head") if self.state.get(k) is not None}
        return {"format": EXPORT_FORMAT, "project": self.project, "provider": self.provider(), "meta": meta,
                "events": events, "tombstones": tombstones}

    def import_(self, dump: dict) -> dict:
        if not isinstance(dump, dict) or dump.get("format") != EXPORT_FORMAT:
            raise RequestError(f"import expects {EXPORT_FORMAT}")
        if self.state.last_seq():
            raise RequestError("import needs an empty project; forget --all first")
        self.state.begin()
        try:
            for payload in dump.get("events", []):
                if payload.get("project") != self.project:
                    payload = {**payload, "project": self.project}
                self.state.append(payload)
            for stub in dump.get("tombstones", []):
                self.state.x("INSERT INTO events(id, type, at, payload, forgotten) VALUES(?, ?, ?, ?, 1)",
                             (stub["id"], stub["type"], stub["at"], json.dumps(stub)))
            for key, value in (dump.get("meta") or {}).items():
                if key in ("root", "scope", "head"):
                    self.state.put(key, value)
            self._scrub_history()
            self.state.commit()
        except BaseException:
            self.state.rollback()
            raise
        self.projector.scope = self.state.get("scope", "local")
        return self.rebuild()

    def status(self) -> dict:
        counts = {s: 0 for s in ("active", "stale", "contested", "archived", "pointer")}
        for row in self.state.all("SELECT * FROM items"):
            counts[_status(row)] += 1
        store = self.store
        nodes, edges = store.count()
        return handshake_info() | {
            "project": self.project,
            "events": self.state.one("SELECT COUNT(*) AS n FROM events WHERE forgotten = 0")["n"],
            "forgotten_events": self.state.one("SELECT COUNT(*) AS n FROM events WHERE forgotten = 1")["n"],
            "items": counts,
            "pending_proposals": self.state.one("SELECT COUNT(*) AS n FROM offered")["n"],
            "store": {"backend": store.name, "nodes": nodes, "edges": edges,
                      "recovered": bool(getattr(store, "recovered", False))},
            "embedder": self.embedder.model_id,
            "erasure": "pending" if self.state.get("erasure_pending", False) else "done",
            "index_head": self.state.get("head"),
            "scope": self.state.get("scope", "local"),
        }


def _status(row) -> str:
    if row["pointer"]:
        return "pointer"
    if row["archived"]:
        return "archived"
    if row["stale"]:
        return "stale"
    return "contested" if row["contested"] else "active"


def _like_prefix(path: str) -> str:
    return path.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "/%"
