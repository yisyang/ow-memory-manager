# owm — OpenWish memory manager

`owm` is the reference memory provider for OpenWish. It speaks the `ow-memory/1`
contract (`open-wish/docs/memory-contract.md`): OW sends it outcome events
and observations, asks it for recall, and can forget, export and promote what it
learns. It makes no model calls and keeps all data on the machine.

Status: v0.1, local scope only. The storage choice is recorded in
`open-wish/docs/proposals/memory-graph-db-evaluation.md`.

## Use

```bash
uv tool install ow-memory-manager
owm model fetch      # once: the semantic embedder (30 MB, pinned); without it owm falls back to lexical
echo '{"contract": 1}' | owm ow-memory/1 handshake
echo '{"contract": 1, "project": "my-proj", "intent": "implement", "files": ["src/a.py"]}' | owm ow-memory/1 recall
```

Each call is `owm ow-memory/1 <op>`: a JSON request on stdin and a JSON response on
stdout. Exit codes are 0 for ok, 2 for an invalid request, 3 when the provider is
unavailable (project locked, extension missing), and 1 for any other failure.

| Operation | Request (besides `contract`, `project`) | Response |
|---|---|---|
| `handshake` | optional `root`, `scope` | `contract, provider, version, capabilities, model_calls, data_leaves_machine` |
| `ingest` | `events: [envelope…]` | `accepted, duplicates, rejected[{id, error}]`, and `items{event ID: item ID}` for new observations |
| `recall` | `intent, selection{changes,needs,task}, files, query, need_digests, retrieve, budget_tokens` | `items, library, retrieve_hints, related_paths, provider` |
| `feedback` | `item, verdict (helpful/misleading/wrong/merged/outdated), reason, into` (`merged` only), or `event` | `recorded, item{id,status,alpha,beta}` |
| `affected` | `changed, removed` (repository paths), `limit` (default 80) | `items[{id, kind, text, paths}]`: active notes tied to those files or naming a removed one, which that change may have made untrue |
| `forget` | `ids` / `about` (path or directory) / `change` / `all: true` | `forgotten, cascaded, erasure (done/pending)` |
| `proposals` | optional `k` (default 3) | `proposals[{id, statement, home, evidence, supersedes, confidence}]` |
| `resolve` | `proposal, outcome (promoted/rejected), destination`, or `event` | `resolved, items` |
| `export` | — | `owm-export/1` document: `events`, `tombstones`, `meta` |
| `import` | `dump` (an export) into an empty project | rebuild summary |
| `status` | — | handshake fields plus counts, store, erasure, embedder |

Any request may carry `root` (the repository's absolute path) and `scope`; owm
remembers both per project. Admin commands are also available: `owm status|export|import|rebuild|compact
--project ID`.

### Shared knowledge

```bash
echo '{"items":[{"id":"lib:tabs","text":"Check that the selected tab matches the visible panel. docs/knowledge/design.md#tabs"}]}' | owm library load
```

`library` is a reserved ID. Load replaces the machine's library with the supplied
set of notes (at most 600 characters each, ending with the note's path). Kept IDs
retain ratings; removed IDs lose them. The linked documents remain the source.
Matching ignores the path.

Recall returns up to two fitting notes in `library`, separate from the project's
`items`. Only notes meeting the active embedder's `related` threshold qualify.
They have no anchors and are ranked by similarity times their combined Beta mean
(`confidence`). OpenWish reserves their cost from its display budget.

Explicit feedback (`ow memory feedback lib:tabs helpful|misleading|wrong`) counts
once per event ID across all projects. The store keeps the project ID and verdict,
with no reason text. A project's latest `misleading` or `wrong` rating withholds
the note there until that project rates it `helpful`. Serving or closing a change
adds no rating. `forget --all` erases that project's ratings; project rebuilds and
exports operate on the project's own log.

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
  add seed mass. When the anchors reach no memory at all (new files, a fresh change),
  the query alone admits candidates that it relates to. Otherwise up to 5 items outside the anchors' reach
  are admitted with a fixed graph factor of 0.5: unlinked items (no path or need
  anchor, such as round lessons and general tool quirks) that the query relates to,
  items anchored elsewhere that it matches strongly, and, without a query, unlinked
  items of the kinds the intent weighs most. Score =
  relevance × (ppr/peak)^0.3 × utility × freshness × intent prior. Relevance takes
  the larger of embedding similarity and the share of query words matched, weighted
  by rarity across live notes. Exact phrases, matching files and a direct need or
  change match each add weight. Words only rank admitted candidates. This helps
  with nicknames and numbered trials without admitting unrelated word matches.
  Recall drops copies with identical text, keeping look-alike notes about
  distinct projects, and packs results into the budget, breaking ties by id.
  Its candidate estimate is `ceil(UTF-8 text bytes / 3) + 16` per item. OW applies
  the final budget to rendered text, including labels and citations.
- **Learning** comes from outcomes only (`projector.py` `SIGNALS`):
  - A first-pass review, or a change closed by a human or the factory, credits the
    items served to it, weighted by rank, except an item whose latest feedback since
    it was served to that change is `misleading` or `wrong`.
  - A round-lesson note with `refers` (an item id) and `outcome` (`kept` or
    `reverted`) credits or debits that lesson; it is not stored as a lesson itself.
    Ingest rejects a trial targeting anything but a round lesson, feedback on an
    unknown item, or resolution of a proposal that is no longer pending.
    Rebuild preserves credit from already accepted legacy trial results.
  - Blocked reviews and review → in-progress regressions are weak negatives.
  - A plan miss penalizes served items whose anchors overlap it.
  - Fast-forward closure credits only pitfalls and tool quirks.
  - Decay (γ = 0.97) runs per closed change, not per day. Items whose utility stays
    under 0.3 after 5 closed changes are archived.
- **Forgetting**:
  - One SQLite transaction deletes the item and derived proposals, tombstones
    observations and trial results, and scrubs feedback reasons and historical
    proposal statements. Event IDs still deduplicate retries; proposal membership
    still replays promotions on surviving items.
  - SQLite uses `secure_delete` for immediate erasure. Old stores and imported
    exports are checked for copies left by earlier forgets.
  - LadybugDB keeps deleted text in its file. `forget` therefore reports
    `erasure: pending` and starts a detached `owm compact`, which rebuilds the graph
    store. `status` then reports `done`.
- **Promotion** clusters similar observations of one kind that share an anchor, or
  that both have none, across at least k occasions (changes; a lesson noted outside
  any change counts as its own), with mean utility ≥ 0.65 and nothing contested.
  `resolve … promoted` turns the members into one pointer to the destination. A
  rejection holds until the cluster spans more changes.

## Embeddings

- `owm model fetch` installs **potion-base-8M** (model2vec, MIT, 256 dimensions) in
  `$OWM_HOME/models/`, downloading three files from a pinned Hugging Face revision and
  checking each SHA-256 before an atomic install. `--from DIR` copies them from a
  directory instead. It is the only time owm uses the network; `owm model list`
  shows what is installed.
- Inference is dependency-free: a BERT WordPiece tokenizer in Python, token rows read
  from the safetensors file through mmap, mean-pooled and normalized. Loading takes
  about 13 ms and one embedding about 0.5 ms.
- With the model installed it is the default; otherwise owm uses `hash-bow-256/1`, a
  lexical hashed bag of words. `OWM_EMBEDDER=hash` forces the fallback;
  `OWM_EMBEDDER=potion-base-8M` requires the model and fails if it is missing.
  `OWM_MODEL_DIR` moves the model root. Changing embedders rebuilds the graph.
- Each embedder declares its proposal-clustering threshold (0.4 for hash, 0.75 for
  potion) and the query similarity that admits an item outside the anchors' reach:
  0.15 / 0.3 for an unlinked item, 0.4 / 0.6 for one anchored elsewhere. A query and
  the lesson it describes score 0.72–0.81 with potion; unrelated pairs stay under 0.25. Restatements of one lesson score 0.80–0.91 with potion; distinct lessons
  about the same area score 0.22–0.42.
- On OpenWish's memory evaluation (`evals/memory/run.py`), potion recalled every
  expected lesson against 0.8 for hash, ranked the right lesson first for
  paraphrased queries, and served half the tokens.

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
uv venv -p 3.12 && uv pip install -e '.[dev]'
.venv/bin/python -m pytest -q
```

`OWM_TEST_MODEL_DIR=$OWM_HOME/models` runs it again on the semantic embedder. The
suite covers both graph stores:
- Store port.
- Engine: learning, recall, forgetting, promotion, rebuild.
- The wire contract through real subprocesses: exit codes, locking, export → import
  round trip, crash recovery, and background compaction erasing text from disk.

## Not done yet

- Embedder output is not yet checked number for number against the model2vec
  library; tests cover the tokenizer rules, pooling and semantic separation.
- Anchor renames in `HEAD` are not followed. Recall omits missing paths in the
  requesting checkout and skips items whose paths are all gone or whose promotion
  destination is missing. This does not change the anchors in other worktrees.
- Positive credit from `check.result` (a check the item warned about now passes) is
  recorded but not credited.
- Repository content is not indexed; recall uses events and observations only.
- Team scope (a shared server, with Neo4j as the working default) is not built yet.
  `scope: team` already refuses preference observations.

## Releases

The Check workflow runs the tests on Python 3.12–3.14, checks that the package
version, `owm.__version__` and any release tag agree (`scripts/check_release.py`),
builds the wheel and source archive, validates their metadata, and installs and
exercises each with uv (`scripts/smoke_dist.py`). The Release workflow publishes
those exact artifacts by Trusted Publishing: pushing a `vMAJOR.MINOR.PATCH` tag goes
to TestPyPI, and publishing a GitHub release for that tag goes to PyPI.

To release: bump `pyproject.toml` and `src/owm/__init__.py` together, push, tag the
commit and push the tag, check the TestPyPI upload, then publish the GitHub release.

## License

MIT (see `LICENSE`). The vendored LadybugDB extensions and the code they contain are
MIT, BSD-3-Clause and Apache-2.0; see `THIRD_PARTY_NOTICES.md`.
