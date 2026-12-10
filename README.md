# owm — OpenWish memory manager

`owm` is the reference memory provider for OpenWish. It speaks the `ow-memory/1`
contract (`open-wish/docs/proposals/memory-contract.md`): OW sends it outcome events
and observations, asks it for recall, and can forget, export and promote what it
learns. It makes no model calls and keeps all data on the machine.

Status: v0.1, local scope only. The storage choice is recorded in
`open-wish/docs/proposals/memory-graph-db-evaluation.md`.

## Use

```bash
uv venv -p 3.12 && uv pip install -e '.[dev]'
echo '{"contract": 1}' | owm ow-memory/1 handshake
echo '{"contract": 1, "project": "my-proj", "intent": "implement", "files": ["src/a.py"]}' | owm ow-memory/1 recall
```

Each call is `owm ow-memory/1 <op>`: a JSON request on stdin and a JSON response on
stdout. Exit codes are 0 for ok, 2 for an invalid request, 3 when the provider is
unavailable (project locked, extension missing), and 1 for any other failure.

| Operation | Request (besides `contract`, `project`) | Response |
|---|---|---|
| `handshake` | optional `root`, `scope` | `contract, provider, version, capabilities, model_calls, data_leaves_machine` |
| `ingest` | `events: [envelope…]` | `accepted, duplicates, rejected[{id, error}]` |
| `recall` | `intent, selection{changes,needs,task}, files, query, need_digests, retrieve, budget_tokens` | `items, retrieve_hints, related_paths, provider` |
| `feedback` | `item, verdict (helpful/misleading/wrong), reason`, or `event` | `recorded, item{id,status,alpha,beta}` |
| `forget` | `ids` / `about` (path or directory) / `change` / `all: true` | `forgotten, cascaded, erasure (done/pending)` |
| `proposals` | optional `k` (default 3) | `proposals[{id, statement, home, evidence, supersedes, confidence}]` |
| `resolve` | `proposal, outcome (promoted/rejected), destination`, or `event` | `resolved, items` |
| `export` | — | `owm-export/1` document: `events`, `tombstones`, `meta` |
| `import` | `dump` (an export) into an empty project | rebuild summary |
| `status` | — | handshake fields plus counts, store, erasure, embedder |

Any request may carry `root` (the repository's absolute path) and `scope`; owm
remembers both per project. Admin commands are also available: `owm status|export|import|rebuild|compact
--project ID`.

## How it works

```
events ──► SQLite event log (source of truth, dedup by id, tombstones)
             │ fold (projector.py, deterministic)
             ▼
           SQLite projection: items + Beta(α, β), anchors, needs, changes, touched files,
             │                served recalls, credits, proposals
             │ derive (per touched entity, merged per batch)
             ▼
           graph store (cache): file, need, change and memory nodes; ANCHORS, TOUCHED,
             REFERENCES, CONSTRAINS/REQUIRES/RELATES, CO_CHANGED edges; vector + full-text indexes
```

- **The graph store is rebuildable.** `graph-<backend>/sync.json` records the
  projection seq and embedder it matches. Any mismatch, such as after a crash, a model
  change or `rebuild`, builds a fresh store next to the old one and swaps it in.
- **Recall** seeds the graph from the request's files, needs and changes, expands 2
  hops (capped at 3,000 nodes) and runs personalized PageRank in Python. Query hits
  add seed mass but can't admit an item that the anchors don't reach. Score =
  relevance × (ppr/peak)^0.3 × utility × freshness × intent prior. Recall then removes
  near-duplicates and packs results into the token budget, breaking ties by id, so the
  result is deterministic.
- **Learning** comes from outcomes only (`projector.py` `SIGNALS`):
  - A first-pass review, or a change closed by a human or the factory, credits the
    items served to it, weighted by rank.
  - Blocked reviews and review → in-progress regressions are weak negatives.
  - A plan miss penalizes served items whose anchors overlap it.
  - Fast-forward closure credits only pitfalls and tool quirks.
  - Decay (γ = 0.97) runs per closed change, not per day. Items whose utility stays
    under 0.3 after 5 closed changes are archived.
- **Forgetting**:
  - The item and its derived proposals are deleted at once. The source event becomes
    a tombstone, so outbox redelivery stays forgotten.
  - SQLite text is erased with `secure_delete` and `VACUUM`.
  - LadybugDB keeps deleted text in its file. `forget` therefore reports
    `erasure: pending` and starts a detached `owm compact`, which rebuilds the graph
    store. `status` then reports `done`.
- **Promotion** clusters similar observations of one kind that share an anchor
  across at least k changes, have mean utility ≥ 0.65 and include nothing contested.
  `resolve … promoted` turns the members into one pointer to the destination. A
  rejection holds until the cluster spans more changes.

## Storage

- `OWM_STORE=ladybug` (default) uses embedded LadybugDB 0.22.3, the only runtime dependency.
- `OWM_STORE=memory` uses a JSON-backed store for tests and comparisons.

Ladybug notes:
- The `vector` and `fts` extensions are vendored under `src/owm/_vendor/` and pinned
  by SHA-256. They load by path, so owm works offline and never downloads code. On a
  platform with nothing vendored, owm uses an extension already in `~/.lbdb` and runs
  `INSTALL` only with `OWM_ALLOW_EXTENSION_DOWNLOAD=1`.
- To vendor another platform, run `scripts/vendor_ladybug_extensions.py`.
  `OWM_LADYBUG_EXTENSIONS=DIR` overrides the extension location.
- After an unclean shutdown, the full-text index is rebuilt on open, because
  LadybugDB loses its entries on crash recovery.
- A batch that embeds many new items rebuilds the vector index instead of inserting
  into it, since building costs ~0.2 ms per node and inserting ~10 ms.

Data lives in `$OWM_HOME/<project>/`, defaulting to `$XDG_DATA_HOME/owm/<project>/`.
One process at a time holds a project's lock; a busy project returns exit 3 after 4 s.

Measured on WSL2 (2,400 items, 4,000 nodes, 15,000 edges):

| Operation | Time |
|---|---|
| Handshake | 80 ms |
| Cold recall p50 | 0.5 s |
| Single-event ingest | 0.5 s |
| 500-event ingest | 2.4 s |

## Tests

```bash
.venv/bin/python -m pytest -q
```

The suite covers both graph stores:
- Store port.
- Engine: learning, recall, forgetting, promotion, rebuild.
- The wire contract through real subprocesses: exit codes, locking, export → import
  round trip, crash recovery, and background compaction erasing text from disk.

## Not done yet

- The embedder is a hashed bag of words (`hash-bow-256/1`), which is lexical only.
  The next step is a local semantic model behind the same interface. A model change
  rebuilds the graph automatically; the proposal threshold `SIMILAR` should then rise
  to about 0.75.
- Anchor renames in `HEAD` are not followed. Items whose anchor paths are all missing
  under `root` are treated as stale at recall.
- Positive credit from `check.result` (a check the item warned about now passes) is
  recorded but not credited.
- Repository content is not indexed; recall uses events and observations only.
- Team scope (a shared server, with Neo4j as the working default) is not built yet.
  `scope: team` already refuses preference observations.
