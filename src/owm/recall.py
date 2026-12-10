"""Recall: anchors seed a graph walk, personalized PageRank spreads relevance, outcomes weight it.

score = relevance × (ppr / peak)^0.3 × utility × freshness × intent prior

- Structural seeds (request files, needs, changes) gate the candidates: an item is a
  candidate only if a 2-hop expansion from them reaches it. Query hits add seed mass but
  never admit an item on their own, unless the structural seeds reach no memory at all
  (new files, a fresh change): then the query alone admits candidates.
- relevance is 0.1 + 0.9 × cosine(query, item) when there is a query, else 1.
- utility is the Beta posterior mean plus a small exploration bonus for unproven items.
- Stale, archived and forgotten items are never served; pointers are served without text.
"""

import json
import math
from collections import defaultdict
from pathlib import Path

from .embed import cosine
from .errors import RequestError
from .paths import clean_path
from .projector import OBS_KINDS

INTENTS = ("intake", "design", "plan", "implement", "review", "coordinate", "adhoc")
INTENT_PRIOR = {
    "intake": {"preference": 1.0, "plan-miss": 0.8, "context-hint": 0.7, "round-lesson": 0.6, "pitfall": 0.6,
               "tool-quirk": 0.4},
    "design": {"plan-miss": 1.0, "context-hint": 0.9, "pitfall": 0.8, "round-lesson": 0.7, "preference": 0.8,
               "tool-quirk": 0.5},
    "plan": {"plan-miss": 1.0, "context-hint": 0.9, "pitfall": 0.8, "round-lesson": 0.8, "preference": 0.7,
             "tool-quirk": 0.6},
    "implement": {"pitfall": 1.0, "tool-quirk": 1.0, "context-hint": 0.9, "plan-miss": 0.6, "preference": 0.6,
                  "round-lesson": 0.5},
    "review": {"pitfall": 1.0, "plan-miss": 0.9, "context-hint": 0.7, "tool-quirk": 0.7, "preference": 0.7,
               "round-lesson": 0.6},
    "coordinate": {"round-lesson": 1.0, "plan-miss": 0.9, "tool-quirk": 0.7, "preference": 0.7, "pitfall": 0.6,
                   "context-hint": 0.6},
    "adhoc": {k: 1.0 for k in OBS_KINDS},
}
DAMPING = 0.85
ITERATIONS = 40
HOPS = 2
MAX_NODES = 3000
GRAPH_EXPONENT = 0.3
QUERY_SEED = 0.3
QUERY_K = 50
DIVERSITY = 0.9          # skip an item this similar to one already chosen
CONTESTED_FACTOR = 0.5
DIGEST_CHANGED = 0.8
DEFAULT_BUDGET = 4000
MAX_BUDGET = 64000


def estimate_tokens(text: str) -> int:
    return len(text) // 4 + 16


def validate(req: dict) -> dict:
    intent = req.get("intent") or "adhoc"
    if intent not in INTENTS:
        raise RequestError(f"intent must be one of {INTENTS}")
    sel = req.get("selection") or {}
    if not isinstance(sel, dict):
        raise RequestError("selection must be an object")

    def strings(value, what):
        value = [] if value is None else [value] if isinstance(value, str) else value
        if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
            raise RequestError(f"{what} must be a list of strings")
        return sorted({v.strip() for v in value})

    budget = req.get("budget_tokens", DEFAULT_BUDGET)
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 0:
        raise RequestError("budget_tokens must be a non-negative integer")
    query = req.get("query") or ""
    if not isinstance(query, str) or len(query) > 4000:
        raise RequestError("query must be a string of at most 4000 characters")
    digests = req.get("need_digests") or {}
    if not isinstance(digests, dict):
        raise RequestError("need_digests must be an object")
    retrieve = req.get("retrieve") or []
    if not isinstance(retrieve, list):
        raise RequestError("retrieve must be a list")
    return {
        "intent": intent,
        "changes": strings(sel.get("changes"), "selection.changes"),
        "needs": strings(sel.get("needs"), "selection.needs"),
        "files": sorted({clean_path(f) for f in strings(req.get("files"), "files")}),
        "query": query.strip(),
        "digests": digests,
        "retrieve": [clean_path(r["path"] if isinstance(r, dict) else r) for r in retrieve],
        "budget": min(budget, MAX_BUDGET),
    }


def personalized_pagerank(edges, seeds: dict[str, float]) -> dict[str, float]:
    adj: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for e in edges:   # undirected: relevance flows both ways along an anchor
        adj[e.src].append((e.dst, e.weight))
        adj[e.dst].append((e.src, e.weight))
    total = sum(seeds.values())
    restart = {k: v / total for k, v in sorted(seeds.items())}
    degree = {n: sum(w for _, w in nbrs) for n, nbrs in adj.items()}
    rank = dict(restart)
    for _ in range(ITERATIONS):
        nxt: dict[str, float] = defaultdict(float)
        dangling = 0.0
        for node, mass in rank.items():
            d = degree.get(node, 0.0)
            if d <= 0:
                dangling += mass
                continue
            for nbr, w in adj[node]:
                nxt[nbr] += DAMPING * mass * w / d
        for node, r in restart.items():
            nxt[node] += (1 - DAMPING + DAMPING * dangling) * r
        rank = nxt
    return rank


def expand(store, seeds, hops=HOPS):
    reached, frontier, edges = set(seeds), set(seeds), set()
    for _ in range(hops):
        if not frontier or len(reached) >= MAX_NODES:
            break
        found = store.neighbors(sorted(frontier))
        nxt = set()
        for e in found:
            edges.add(e)
            for n in (e.src, e.dst):
                if n not in reached and len(reached) + len(nxt) < MAX_NODES:
                    nxt.add(n)
        reached |= nxt
        frontier = nxt
    return reached, edges


def recall(state, store, embedder, raw: dict, root: Path | None, provider: dict) -> dict:
    req = validate(raw)
    structural = {}
    for path in req["files"]:
        structural["f:" + path] = 1.0
    for need in req["needs"]:
        structural["n:" + need] = 1.0
    for change in req["changes"]:
        structural["c:" + change] = 1.0

    qvec = embedder.embed(req["query"]) if req["query"] else None
    query_seeds: dict[str, float] = {}
    if qvec is not None:
        for nid, sim in store.vector_search(qvec, QUERY_K):
            if nid.startswith("m-") and sim > 0:
                query_seeds[nid] = max(query_seeds.get(nid, 0.0), QUERY_SEED * sim)
        hits = store.text_search(req["query"], QUERY_K)
        peak = max((s for _, s in hits), default=0.0)
        for nid, s in hits:
            if peak > 0 and not nid.startswith("m-"):
                query_seeds[nid] = max(query_seeds.get(nid, 0.0), QUERY_SEED * s / peak)

    reached, edges = expand(store, structural) if structural else (set(), set())
    q_reached, q_edges = expand(store, query_seeds, hops=1) if query_seeds else (set(), set())
    gate = reached if any(n.startswith("m-") for n in reached) else q_reached
    seeds = dict(query_seeds)
    for k, v in structural.items():
        seeds[k] = seeds.get(k, 0.0) + v
    candidates = sorted(n for n in gate if n.startswith("m-"))
    ppr = personalized_pagerank(edges | q_edges, seeds) if seeds and candidates else {}
    peak = max((ppr.get(c, 0.0) for c in candidates), default=0.0)

    prior = INTENT_PRIOR[req["intent"]]
    scored = []
    for item_id in candidates:
        row = state.item(item_id)
        if row is None or row["archived"] or row["stale"]:
            continue
        anchors = state.anchors(item_id)
        if root is not None and anchors["path"] and not any((root / p).exists() for p in anchors["path"]):
            continue   # every anchor path is gone from the working tree: stale
        text = row["text"]
        relevance = (0.1 + 0.9 * max(cosine(qvec, embedder.embed(text)), 0.0)) if qvec is not None else 1.0
        graph = (ppr.get(item_id, 0.0) / peak) ** GRAPH_EXPONENT if peak > 0 else 0.0
        alpha, beta = row["alpha"], row["beta"]
        evidence = alpha + beta - 2.0
        utility = alpha / (alpha + beta) + 0.1 / (1.0 + max(evidence, 0.0))
        digests = _json(row["need_digests"])
        fresh = DIGEST_CHANGED if any(n in req["digests"] and req["digests"][n] != d for n, d in digests.items()) else 1.0
        score = relevance * graph * utility * fresh * prior.get(row["kind"], 1.0)
        if row["contested"]:
            score *= CONTESTED_FACTOR
        if score <= 0:
            continue
        scored.append((round(score, 6), item_id, row, anchors))
    scored.sort(key=lambda s: (-s[0], s[1]))

    items, chosen_vecs, pointers, spent = [], [], set(), 0
    for score, item_id, row, anchors in scored:
        pointer = row["pointer"]
        if pointer in pointers:
            continue   # one pointer per promoted destination
        text = f"Promoted to {pointer}; read it there." if pointer else row["text"]
        vec = embedder.embed(row["text"])
        if any(cosine(vec, v) > DIVERSITY for v in chosen_vecs):
            continue
        cost = estimate_tokens(text)
        if spent + cost > req["budget"]:
            continue
        spent += cost
        chosen_vecs.append(vec)
        if pointer:
            pointers.add(pointer)
        items.append(_render(state, row, anchors, text, score, cost))

    served_paths = defaultdict(list)
    for item in items:
        for p in item["anchors"]["paths"]:
            served_paths[p].append(item)
    need_refs = set()
    for need in req["needs"]:
        r = state.one("SELECT refs FROM needs WHERE id = ?", (need,))
        need_refs |= set(_json(r["refs"])) if r else set()
    hints = []
    for path in req["retrieve"]:
        if path in served_paths:
            best = max(served_paths[path], key=lambda i: i["score"])
            hints.append({"path": path, "score": best["score"], "reason": f"anchors recalled {best['kind']} {best['id']}"})
        elif path in need_refs:
            hints.append({"path": path, "score": 0.5, "reason": "referenced by a selected need"})
    hints.sort(key=lambda h: (-h["score"], h["path"]))

    return {"items": items, "retrieve_hints": hints, "related_paths": related_paths(state, req["files"]),
            "provider": provider}


def related_paths(state, files, limit=10, min_count=2):
    if not files:
        return []
    marks = ",".join("?" * len(files))
    base = state.one(f"SELECT COUNT(DISTINCT change) AS n FROM touched WHERE path IN ({marks})", files)["n"]
    rows = state.all(
        f"SELECT t2.path, COUNT(DISTINCT t2.change) AS n FROM touched t1 JOIN touched t2 ON t1.change = t2.change "
        f"WHERE t1.path IN ({marks}) AND t2.path NOT IN ({marks}) GROUP BY t2.path HAVING n >= ? "
        "ORDER BY n DESC, t2.path LIMIT ?", files + files + [min_count, limit])
    return [{"path": r["path"], "score": round(r["n"] / base, 3), "reason": f"co-changed in {r['n']} of {base} changes"}
            for r in rows]


def _render(state, row, anchors, text, score, cost):
    credits = state.all("SELECT event, at FROM credits WHERE item = ? AND d_alpha > 0 ORDER BY at, event",
                        (row["id"],))
    alpha, beta = row["alpha"], row["beta"]
    n = max(alpha + beta - 2.0, 0.0)
    status = "pointer" if row["pointer"] else "contested" if row["contested"] else "active"
    out_anchors = {"paths": anchors["path"], "needs": anchors["need"]}
    if anchors["change"]:
        out_anchors["changes"] = anchors["change"]
    if row["pointer"]:
        out_anchors["paths"] = sorted(set(out_anchors["paths"]) | {row["pointer"]})
    return {
        "id": row["id"],
        "kind": row["kind"],
        "text": text,
        "anchors": out_anchors,
        "evidence": [row["event"]] + [c["event"] for c in credits][-4:],
        "score": score,
        "confidence": round(alpha / (alpha + beta) * (1 - math.exp(-n / 3)), 3),
        "status": status,
        "last_confirmed": (credits[-1]["at"] if credits else row["at"])[:10],
        "estimated_tokens": cost,
    }


def _json(text):
    return json.loads(text) if text else {}
