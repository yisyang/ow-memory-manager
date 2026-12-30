"""Promotion candidates: lessons that recur across at least k changes with good outcomes.

Observations of one kind cluster when their texts are similar (cosine >= SIMILAR, single link)
and they share a path or need anchor, or neither has one (round lessons and general quirks
noted outside any file). A cluster is proposed when its members come from at least k distinct
occasions (changes; a lesson noted outside any change is an occasion of its own; an item
merged into a member counts for it), their mean
utility is at least MIN_UTILITY, and none is contested.
A rejected proposal is offered again only once its cluster spans more changes than it
did when rejected.
"""

import hashlib
import json

from .embed import cosine

K = 3
SIMILAR = 0.4   # default when an embedder declares no `similar` threshold
MIN_UTILITY = 0.65
MAX_ITEMS = 2000
HOME = {"pitfall": "engineering-doc", "tool-quirk": "engineering-doc", "context-hint": "engineering-doc",
        "plan-miss": "policy", "round-lesson": "round-guidance"}


def compute(state, embedder, k: int = K) -> list[dict]:
    rows = state.all("SELECT * FROM items WHERE pointer IS NULL AND archived = 0 AND stale = 0 "
                     "AND kind != 'preference' ORDER BY id LIMIT ?", (MAX_ITEMS,))
    items = {r["id"]: r for r in rows}
    anchors = {i: {(a, v) for a, vs in state.anchors(i).items() if a != "change" for v in vs} for i in items}
    vecs = {i: embedder.embed(r["text"]) for i, r in items.items()}
    parent = {i: i for i in items}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ids = sorted(items)
    for x, a in enumerate(ids):
        for b in ids[x + 1:]:
            shared = bool(anchors[a] & anchors[b]) or not (anchors[a] or anchors[b])
            if (items[a]["kind"] == items[b]["kind"] and shared
                    and cosine(vecs[a], vecs[b]) >= getattr(embedder, "similar", SIMILAR)):
                parent[find(b)] = find(a)
    clusters: dict[str, list[str]] = {}
    for i in ids:
        clusters.setdefault(find(i), []).append(i)

    rejected = [(set(json.loads(r["members"])), r["changes"]) for r in state.all("SELECT * FROM rejected")]
    out = []
    for members in clusters.values():
        changes = sorted(set().union(*(state.occasions(m) for m in members)))
        if len(changes) < k or any(items[m]["contested"] for m in members):
            continue
        utilities = [items[m]["alpha"] / (items[m]["alpha"] + items[m]["beta"]) for m in members]
        mean = sum(utilities) / len(utilities)
        if mean < MIN_UTILITY:
            continue
        if any(len(set(members) & r) * 2 >= len(members) and len(changes) <= n for r, n in rejected):
            continue
        medoid = max(members, key=lambda m: (sum(cosine(vecs[m], vecs[o]) for o in members), m))
        out.append({
            "id": "p-" + hashlib.sha256("\n".join(members).encode()).hexdigest()[:12],
            "statement": items[medoid]["text"],
            "home": HOME[items[medoid]["kind"]],
            "evidence": changes,
            "supersedes": members,
            "confidence": round(mean, 3),
        })
    out.sort(key=lambda p: (-p["confidence"], p["id"]))
    return out
