"""LadybugDB GraphStore (embedded). Mitigations from the storage spike:

- Extensions load by path from vendored, SHA-256-pinned files; owm never runs INSTALL
  unless OWM_ALLOW_EXTENSION_DOWNLOAD=1.
- A marker file records an open store. Finding it on open means the last process died
  without closing, and LadybugDB loses full-text entries on crash recovery, so the
  full-text index is rebuilt (about 3 s per 100k nodes).
- Full-text search drops digits, so ids are resolved through graph anchors, never FTS.
- Delete leaves text in the database file; physical erasure is a rebuild (erases_on_delete = False).
"""

import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import ladybug

from ..errors import Unavailable
from .port import Edge, Ops

EXTENSIONS = ("vector", "fts")
VENDOR = Path(__file__).resolve().parents[1] / "_vendor" / "ladybug"
BATCH = 1000
VECTOR_INDEX = "CALL CREATE_VECTOR_INDEX('Node', 'emb_idx', 'emb', metric := 'cosine')"
REINDEX_BASE = 60       # rebuild the vector index instead of inserting when a batch embeds more than
REINDEX_RATIO = 50      # REINDEX_BASE + (memory nodes / REINDEX_RATIO) nodes


def series() -> str:
    major, minor = ladybug.__version__.split(".")[:2]
    return f"{major}.{minor}"


def platform_key() -> str:
    machine = {"x86_64": "amd64", "AMD64": "amd64", "aarch64": "arm64", "arm64": "arm64"}.get(
        platform.machine(), platform.machine())
    system = {"linux": "linux", "darwin": "osx", "win32": "win"}.get(sys.platform, sys.platform)
    return f"{system}_{machine}"


def _vendored() -> dict[str, Path] | None:
    folder = VENDOR / series() / platform_key()
    manifest = folder / "manifest.json"
    if not manifest.exists():
        return None
    files = json.loads(manifest.read_text())["files"]
    out = {}
    for name in EXTENSIONS:
        path = folder / f"lib{name}.lbug_extension"
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
        if digest != files.get(path.name):
            raise Unavailable(f"vendored ladybug extension {path.name} is missing or fails its SHA-256 pin")
        out[name] = path
    return out


def load_extensions(conn):
    override = os.environ.get("OWM_LADYBUG_EXTENSIONS")
    paths = ({n: Path(override) / f"lib{n}.lbug_extension" for n in EXTENSIONS} if override else _vendored())
    for name in EXTENSIONS:
        try:
            if paths:
                conn.execute(f"LOAD EXTENSION '{paths[name].as_posix()}'")
            else:   # not vendored for this platform: use an extension already installed in ~/.lbdb
                conn.execute(f"LOAD {name}")
        except RuntimeError as exc:
            if os.environ.get("OWM_ALLOW_EXTENSION_DOWNLOAD") == "1" and not paths:
                conn.execute(f"INSTALL {name}")
                conn.execute(f"LOAD {name}")
            else:
                raise Unavailable(f"ladybug extension {name!r} unavailable for {platform_key()}: {exc}. "
                                  "Vendor it with scripts/vendor_ladybug_extensions.py, or set "
                                  "OWM_ALLOW_EXTENSION_DOWNLOAD=1 once.") from exc


class LadybugStore:
    name = "ladybug"
    erases_on_delete = False

    def __init__(self, location: Path, dim: int):
        self.dir = Path(location)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self.marker = self.dir / "open.marker"
        unclean = self.marker.exists()
        try:
            self.db = ladybug.Database(str(self.dir / "db"))
            self.conn = ladybug.Connection(self.db)
        except RuntimeError as exc:
            raise Unavailable(f"cannot open ladybug store at {self.dir}: {exc}") from exc
        load_extensions(self.conn)
        self.marker.write_text(str(os.getpid()))
        self._schema()
        self.recovered = False
        if unclean:
            self._rebuild_text_index()
            self.recovered = True

    def _q(self, query, params=None):
        return self.conn.execute(query, params or {})

    def _rows(self, query, params=None):
        return self._q(query, params).get_all()

    def _schema(self):
        self._q(f"CREATE NODE TABLE IF NOT EXISTS Node(id STRING PRIMARY KEY, kind STRING, text STRING, "
                f"emb FLOAT[{self.dim}])")
        self._q("CREATE REL TABLE IF NOT EXISTS Edge(FROM Node TO Node, type STRING, weight DOUBLE)")
        existing = {r[1] for r in self._rows("CALL SHOW_INDEXES() RETURN *")}
        if "emb_idx" not in existing:
            self._q(VECTOR_INDEX)
        if "text_idx" not in existing:
            self._q("CALL CREATE_FTS_INDEX('Node', 'text_idx', ['text'])")

    def _rebuild_text_index(self):
        self._q("CALL DROP_FTS_INDEX('Node', 'text_idx')")
        self._q("CALL CREATE_FTS_INDEX('Node', 'text_idx', ['text'])")

    def apply(self, batch: list[Ops]):
        batch = [ops for ops in batch if not ops.empty()]
        if not batch:
            return
        for ops in batch:
            self._drop_unchanged(ops)
        embedded = sum(1 for ops in batch for n in ops.nodes.values() if n.emb)
        memory = self._rows("MATCH (n:Node) WHERE n.kind = 'memory' RETURN count(n)")[0][0]
        # Inserting into a live HNSW index costs ~10 ms a node; building one costs ~0.2 ms a node.
        reindex = embedded > REINDEX_BASE + memory / REINDEX_RATIO
        if reindex:
            self._q("CALL DROP_VECTOR_INDEX('Node', 'emb_idx')")
        try:
            self._q("BEGIN TRANSACTION")
            try:
                for ops in batch:
                    self._apply(ops)
                self._q("COMMIT")
            except Exception:
                self._q("ROLLBACK")
                raise
        finally:
            if reindex:   # a crash before this line leaves no index; _schema recreates it on the next open
                self._q(VECTOR_INDEX)

    def _drop_unchanged(self, ops: Ops):
        """Rewriting an unchanged node still churns its full-text and vector index entries."""
        ids = sorted(ops.nodes)
        known = {}
        for i in range(0, len(ids), BATCH):
            for nid, kind, text in self._rows("MATCH (n:Node) WHERE n.id IN $ids RETURN n.id, n.kind, n.text",
                                              {"ids": ids[i:i + BATCH]}):
                known[nid] = (kind, text)
        for nid in ids:
            node = ops.nodes[nid]
            if known.get(nid) == (node.kind, node.text) and nid not in ops.delete:
                del ops.nodes[nid]

    def _apply(self, ops: Ops):
        groups: dict[tuple[str, ...], list[str]] = {}
        for src, types in ops.clear_out:
            groups.setdefault(tuple(sorted(types)), []).append(src)
        for types, srcs in sorted(groups.items()):
            for i in range(0, len(srcs), BATCH):
                self._q("MATCH (a:Node)-[e:Edge]->() WHERE a.id IN $ids AND e.type IN $types DELETE e",
                        {"ids": sorted(set(srcs[i:i + BATCH])), "types": list(types)})
        if ops.delete:
            self._q("MATCH (n:Node) WHERE n.id IN $ids DETACH DELETE n", {"ids": sorted(ops.delete)})
        nodes = sorted(ops.nodes.values(), key=lambda n: n.id)
        with_emb = [{"id": n.id, "kind": n.kind, "text": n.text, "emb": list(n.emb)} for n in nodes if n.emb]
        plain = [{"id": n.id, "kind": n.kind, "text": n.text} for n in nodes if not n.emb]
        for i in range(0, len(with_emb), BATCH):   # all-null FLOAT[n] columns fail to bind, so split rows
            self._q("UNWIND $rows AS r MERGE (n:Node {id: r.id}) SET n.kind = r.kind, n.text = r.text, n.emb = r.emb",
                    {"rows": with_emb[i:i + BATCH]})
        for i in range(0, len(plain), BATCH):
            self._q("UNWIND $rows AS r MERGE (n:Node {id: r.id}) SET n.kind = r.kind, n.text = r.text",
                    {"rows": plain[i:i + BATCH]})
        edges = [{"s": e.src, "t": e.dst, "ty": e.type, "w": float(e.weight)}
                 for e in sorted(ops.edges.values(), key=lambda e: (e.src, e.dst, e.type))]
        for i in range(0, len(edges), BATCH):
            self._q("UNWIND $rows AS r MATCH (a:Node {id: r.s}), (b:Node {id: r.t}) "
                    "MERGE (a)-[e:Edge {type: r.ty}]->(b) SET e.weight = r.w", {"rows": edges[i:i + BATCH]})

    def neighbors(self, ids):
        ids = sorted(set(ids))
        found = set()
        for where in ("a.id IN $ids", "b.id IN $ids"):
            for s, d, t, w in self._rows(f"MATCH (a:Node)-[e:Edge]->(b:Node) WHERE {where} "
                                         "RETURN a.id, b.id, e.type, e.weight", {"ids": ids}):
                found.add(Edge(s, d, t, w))
        return sorted(found, key=lambda e: (e.src, e.dst, e.type))

    def vector_search(self, vec, k):
        rows = self._rows("CALL QUERY_VECTOR_INDEX('Node', 'emb_idx', $v, $k) RETURN node.id, distance",
                          {"v": list(vec), "k": k})
        return sorted(((i, 1.0 - d) for i, d in rows), key=lambda h: (-h[1], h[0]))

    def text_search(self, query, k):
        if not query.strip():
            return []
        rows = self._rows("CALL QUERY_FTS_INDEX('Node', 'text_idx', $q, top := $k) RETURN node.id, score",
                          {"q": query, "k": k})
        return sorted(((i, s) for i, s in rows), key=lambda h: (-h[1], h[0]))

    def count(self):
        n = self._rows("MATCH (n:Node) RETURN count(n)")[0][0]
        e = self._rows("MATCH ()-[e:Edge]->() RETURN count(e)")[0][0]
        return n, e

    def close(self):
        self._q("CHECKPOINT")
        self.conn.close()
        self.db.close()
        self.marker.unlink(missing_ok=True)
