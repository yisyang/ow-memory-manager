"""In-memory GraphStore persisted as JSON. The quality baseline, and the store for tests."""

import json
import math
import os
from collections import defaultdict
from pathlib import Path

from ..embed import cosine, tokens
from .port import Edge, Node, Ops


class MemoryStore:
    name = "memory"
    erases_on_delete = True   # the file is rewritten whole on close

    def __init__(self, location: Path, dim: int):
        self.path = Path(location) / "graph.json"
        Path(location).mkdir(parents=True, exist_ok=True)
        self.nodes: dict[str, Node] = {}
        self.out: dict[str, dict[tuple[str, str], float]] = defaultdict(dict)   # src -> (dst, type) -> weight
        self.inc: dict[str, set[tuple[str, str]]] = defaultdict(set)            # dst -> (src, type)
        if self.path.exists():
            data = json.loads(self.path.read_text())
            for n in data["nodes"]:
                self.nodes[n[0]] = Node(n[0], n[1], n[2], tuple(n[3]) if n[3] else None)
            for s, d, t, w in data["edges"]:
                self._add_edge(Edge(s, d, t, w))

    def _add_edge(self, e: Edge):
        self.out[e.src][(e.dst, e.type)] = e.weight
        self.inc[e.dst].add((e.src, e.type))

    def _drop_edge(self, src, dst, typ):
        self.out[src].pop((dst, typ), None)
        self.inc[dst].discard((src, typ))

    def apply(self, batch: list[Ops]):
        for ops in batch:
            for src, types in ops.clear_out:
                for dst, typ in [k for k in self.out.get(src, {}) if k[1] in types]:
                    self._drop_edge(src, dst, typ)
            for nid in ops.delete:
                for dst, typ in list(self.out.get(nid, {})):
                    self._drop_edge(nid, dst, typ)
                for src, typ in list(self.inc.get(nid, ())):
                    self._drop_edge(src, nid, typ)
                self.nodes.pop(nid, None)
            for n in ops.nodes.values():
                self.nodes[n.id] = n
            for e in ops.edges.values():
                if e.src in self.nodes and e.dst in self.nodes:
                    self._add_edge(e)

    def neighbors(self, ids):
        found = []
        for i in ids:
            found += [Edge(i, d, t, w) for (d, t), w in self.out.get(i, {}).items()]
            found += [Edge(s, i, t, self.out[s][(i, t)]) for s, t in self.inc.get(i, ())]
        return sorted(set(found), key=lambda e: (e.src, e.dst, e.type))

    def vector_search(self, vec, k):
        hits = [(n.id, cosine(vec, n.emb)) for n in self.nodes.values() if n.emb is not None]
        return sorted(hits, key=lambda h: (-h[1], h[0]))[:k]

    def text_search(self, query, k):
        q = set(tokens(query))
        if not q:
            return []
        docs = {n.id: tokens(n.text) for n in self.nodes.values() if n.text}
        df = defaultdict(int)
        for toks in docs.values():
            for t in set(toks) & q:
                df[t] += 1
        n_docs = max(len(docs), 1)
        scores = []
        for nid, toks in docs.items():
            s = sum(math.log(1 + n_docs / df[t]) * toks.count(t) / (toks.count(t) + 1.2) for t in set(toks) & q)
            if s > 0:
                scores.append((nid, s))
        return sorted(scores, key=lambda h: (-h[1], h[0]))[:k]

    def count(self):
        return len(self.nodes), sum(len(v) for v in self.out.values())

    def close(self):
        data = {"nodes": [[n.id, n.kind, n.text, list(n.emb) if n.emb else None] for n in self.nodes.values()],
                "edges": [[s, d, t, w] for s, m in self.out.items() for (d, t), w in m.items()]}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, self.path)
