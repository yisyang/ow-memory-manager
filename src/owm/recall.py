"""Recall: anchors seed a graph walk, personalized PageRank spreads relevance, outcomes weight it.

score = relevance × (ppr / peak)^0.3 × utility × freshness × intent prior

- Structural seeds (request files, needs, changes) gate the candidates: an item is a
  candidate if a 2-hop expansion from them reaches it. When the structural seeds reach no
  memory at all (new files, a fresh change), the query alone admits candidates whose
  similarity to it is at least RELATED.
- Outside that gate, at most OUTSIDE_MAX items are admitted with a fixed graph factor:
  unlinked items (no path or need anchor: round lessons, general tool quirks) that the
  query relates to, any item the query matches strongly, and, without a query, unlinked
  items of the kinds the intent weighs most.
- Relevance uses the stronger of semantic similarity and distinctive word coverage.
  Direct anchors and exact phrases get a bonus. Words only rank candidates, never admit them.
- utility is the Beta posterior mean plus a small exploration bonus for unproven items.
- Stale, archived and forgotten items are never served; pointers are served without text.
"""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from .embed import cosine, tokens
from .errors import RequestError
from .library import notes_for, withheld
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
RELATED = 0.3            # query similarity that admits an unlinked item (an embedder may override)
STRONG = 0.6             # query similarity that admits an item anchored elsewhere
OUTSIDE_GRAPH = 0.5      # graph factor for items admitted outside the structural gate
OUTSIDE_MAX = 5
OUTSIDE_PRIOR = 0.9      # without a query, unlinked items of kinds the intent weighs at least this much
DIRECT_MATCH = 1.5       # direct matches over diffuse graph or word matches
CONTESTED_FACTOR = 0.5
DIGEST_CHANGED = 0.8
DEFAULT_BUDGET = 4000
MAX_BUDGET = 64000
LIBRARY_LIMIT = 2


def estimate_tokens(text: str) -> int:
    return (len(text.encode("utf-8")) + 2) // 3 + 16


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


def word_matches(state, query: str) -> dict[str, float]:
    """Share of the query's known words, weighted by rarity across live notes.

    Mean pooling dilutes a nickname like IFF in a long folder description. Count
    each word once per note; keep only matches, not a second copy of the corpus.
    """
    words = {w for w in tokens(query) if len(w) > 1}
    if not words:
        return {}
    rows = state.all("SELECT id, text FROM items WHERE archived = 0 AND stale = 0")
    matches, counts = {}, Counter()
    for row in rows:
        common = words.intersection(tokens(row["text"]))
        if common:
            matches[row["id"]] = common
            counts.update(common)
    weights = {w: math.log((len(rows) + 1) / n) for w, n in counts.items()}
    total = math.fsum(weights.values())
    return {i: math.fsum(weights[w] for w in common) / total for i, common in matches.items()}


def live_candidate(state, item_id, root):
    """Check anchors in this checkout only; never change the shared projection."""
    row = state.item(item_id)
    if row is None or row["archived"] or row["stale"]:
        return None
    anchors = state.anchors(item_id)
    if root is not None:
        if row["pointer"] and not (root / row["pointer"]).exists():
            return None
        if anchors["path"]:
            anchors["path"] = [p for p in anchors["path"] if (root / p).exists()]
            if not anchors["path"] and not row["pointer"]:
                return None
    return row, anchors


def recall(state, store, embedder, raw: dict, root: Path | None, provider: dict, project: str) -> dict:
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
    query_sims: dict[str, float] = {}
    if qvec is not None:
        for nid, sim in store.vector_search(qvec, QUERY_K):
            if nid.startswith("m-") and sim > 0:
                query_seeds[nid] = max(query_seeds.get(nid, 0.0), QUERY_SEED * sim)
                query_sims[nid] = max(query_sims.get(nid, 0.0), sim)
        hits = store.text_search(req["query"], QUERY_K)
        peak = max((s for _, s in hits), default=0.0)
        for nid, s in hits:
            if peak > 0 and not nid.startswith("m-"):
                query_seeds[nid] = max(query_seeds.get(nid, 0.0), QUERY_SEED * s / peak)

    reached, edges = expand(store, structural) if structural else (set(), set())
    q_reached, q_edges = expand(store, query_seeds, hops=1) if query_seeds else (set(), set())
    # A stale graph node must not disable query fallback for a fresh task.
    live = {n: candidate for n in sorted(reached) if n.startswith("m-")
            and (candidate := live_candidate(state, n, root))}
    query_gated = not live
    related = getattr(embedder, "related", RELATED)
    seeds = dict(query_seeds)
    for k, v in structural.items():
        seeds[k] = seeds.get(k, 0.0) + v
    prior = INTENT_PRIOR[req["intent"]]
    gated = sorted(n for n in q_reached if n.startswith("m-")) if query_gated else list(live)
    outside = outside_candidates(state, embedder, set(gated), query_sims, qvec is not None, prior)
    candidates = gated + outside
    lexical = word_matches(state, req["query"]) if candidates and req["query"] else {}
    words = tokens(req["query"])
    phrase = f" {' '.join(words)} " if len(words) > 1 else None
    task_files = set(req["files"])
    needs, changes = set(req["needs"]), set(req["changes"])
    ppr = personalized_pagerank(edges | q_edges, seeds) if seeds and gated else {}
    peak = max((ppr.get(c, 0.0) for c in gated), default=0.0)

    scored, extra = [], []
    for item_id in candidates:
        candidate = live.get(item_id) or live_candidate(state, item_id, root)
        if not candidate:
            continue
        row, anchors = candidate
        text = row["text"]
        sim = cosine(qvec, embedder.embed(text)) if qvec is not None else None
        if sim is not None and sim < related and query_gated and item_id not in outside:
            continue   # the query alone admits only what it relates to
        relevance = (0.1 + 0.9 * max(sim, lexical.get(item_id, 0.0))) if sim is not None else 1.0
        if task_files.intersection(anchors["path"]):
            relevance *= DIRECT_MATCH
        if needs.intersection(anchors["need"]) or changes.intersection(anchors["change"]):
            relevance *= DIRECT_MATCH
        if phrase and phrase in f" {' '.join(tokens(text))} ":
            relevance *= DIRECT_MATCH
        if item_id in outside:
            graph = OUTSIDE_GRAPH
        else:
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
        (extra if item_id in outside else scored).append((round(score, 6), item_id, row, anchors))
    extra.sort(key=lambda s: (-s[0], s[1]))
    scored = sorted(scored + extra[:OUTSIDE_MAX], key=lambda s: (-s[0], s[1]))

    items, chosen_texts, pointers, spent = [], set(), set(), 0
    for score, item_id, row, anchors in scored:
        pointer = row["pointer"]
        if pointer in pointers:
            continue   # one pointer per promoted destination
        text = f"Promoted to {pointer}; read it there." if pointer else row["text"]
        # Embeddings can be nearly identical for conflicting flags, project names
        # or numbers. Only collapse copies of the same rendered text.
        if text in chosen_texts:
            continue
        cost = estimate_tokens(text)
        if spent + cost > req["budget"]:
            continue
        spent += cost
        chosen_texts.add(text)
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
            "library": library_items(project, embedder, qvec), "provider": provider}


def library_items(project, embedder, qvec):
    if qvec is None:
        return []
    related = getattr(embedder, "related", RELATED)
    ranked = []
    for row in notes_for(project):
        if withheld(row):
            continue
        text = row["text"]
        # The note's path says where it is, not what it is about.
        similarity = cosine(qvec, embedder.embed(text.rstrip().rstrip(")").removesuffix(row["source"])))
        if similarity < related:
            continue
        standing = row["alpha"] / (row["alpha"] + row["beta"])
        ranked.append({
            "id": row["id"], "kind": "context-hint", "text": text, "anchors": {"paths": [], "needs": []},
            "evidence": [row["source"]], "score": round(similarity * standing, 6), "confidence": round(standing, 6),
            "status": "active", "last_confirmed": row["at"][:10], "estimated_tokens": estimate_tokens(text),
        })
    return sorted(ranked, key=lambda item: (-item["score"], item["id"]))[:LIBRARY_LIMIT]


def outside_candidates(state, embedder, gated, query_sims, has_query, prior) -> list[str]:
    """Items the structural gate missed that still belong in this recall, before scoring."""
    unlinked = {r["id"] for r in state.all(
        "SELECT id FROM items WHERE archived = 0 AND stale = 0 AND id NOT IN "
        "(SELECT item FROM anchors WHERE kind IN ('path', 'need'))")}
    if has_query:
        related = getattr(embedder, "related", RELATED)
        strong = getattr(embedder, "strong", STRONG)
        picked = {i for i, sim in query_sims.items()
                  if sim >= strong or (sim >= related and i in unlinked)}
    else:
        kinds = {k for k, w in prior.items() if w >= OUTSIDE_PRIOR}
        picked = {r["id"] for r in state.all("SELECT id, kind FROM items WHERE archived = 0 AND stale = 0")
                  if r["id"] in unlinked and r["kind"] in kinds}
    return sorted(picked - gated)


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
