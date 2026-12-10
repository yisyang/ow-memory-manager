"""The GraphStore port. The graph store is a cache: every adapter can be rebuilt from the event log.

Node ids are prefixed by kind: `f:` file, `n:` need, `c:` change, `m-` memory item.
Only memory nodes carry embeddings.
"""

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class Node:
    id: str
    kind: str
    text: str = ""
    emb: tuple[float, ...] | None = None


@dataclass(frozen=True)
class Edge:
    src: str
    dst: str
    type: str
    weight: float = 1.0


@dataclass
class Ops:
    """One event's graph changes, applied in this order: edge clears, node deletes, node upserts, edge upserts."""
    clear_out: list[tuple[str, tuple[str, ...]]] = field(default_factory=list)
    delete: set[str] = field(default_factory=set)
    nodes: dict[str, Node] = field(default_factory=dict)
    edges: dict[tuple[str, str, str], Edge] = field(default_factory=dict)

    def node(self, node: Node):
        self.nodes[node.id] = node

    def edge(self, edge: Edge):
        self.edges[(edge.src, edge.dst, edge.type)] = edge

    def empty(self) -> bool:
        return not (self.clear_out or self.delete or self.nodes or self.edges)


class GraphStore(Protocol):
    name: str
    erases_on_delete: bool   # True when a delete leaves no copy of the text in the store's files

    def apply(self, batch: list[Ops]) -> None:
        """Apply the batches in order, atomically."""

    def neighbors(self, ids: list[str]) -> list[Edge]:
        """Edges with either end in ids, in their stored direction."""

    def vector_search(self, vec: list[float], k: int) -> list[tuple[str, float]]:
        """Memory nodes by cosine similarity, best first."""

    def text_search(self, query: str, k: int) -> list[tuple[str, float]]:
        """Nodes by full-text score, best first."""

    def count(self) -> tuple[int, int]: ...

    def close(self) -> None: ...
