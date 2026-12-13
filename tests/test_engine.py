"""Recall, learning, forgetting and promotion, in process, on both graph stores."""

from conftest import PROJECT, ev, history, item_ids, note
from owm.projector import item_id_for

REQ = {"contract": 1, "project": PROJECT, "intent": "implement", "files": ["src/billing/invoice.py"],
       "selection": {"needs": ["N-1"]}, "budget_tokens": 4000}


def recall(engine, **over):
    return engine.recall({**REQ, **over})


def test_ingest_is_idempotent(engine):
    events = history()
    first = engine.ingest(events)
    items = first.pop("items")
    assert first == {"accepted": len(events), "duplicates": 0, "rejected": []}
    assert sorted(items.values()) == sorted(item_ids(engine))
    again = engine.ingest(events)
    assert again == {"accepted": 0, "duplicates": len(events), "rejected": []}
    assert len(item_ids(engine)) == 4


def test_invalid_events_are_rejected_individually(engine):
    good = note("pitfall", "x happens", about=["a.py"])
    bad = [note("gossip", "nope"), note("pitfall", "y" * 1001), note("pitfall", "z", about=["../etc/passwd"]),
           {**note("pitfall", "w"), "project": "other"}, {**note("pitfall", "w"), "type": "owm.forget"}]
    out = engine.ingest([good] + bad)
    assert out["accepted"] == 1 and len(out["rejected"]) == 5
    assert out["items"] == {good["id"]: item_id_for(good["id"])}   # so `ow memory note` can print it


def test_secrets_are_redacted_before_storage(engine):
    engine.ingest([note("tool-quirk", "deploy needs api_key=SECRETSECRET123 in env", about=["deploy.sh"])])
    stored = engine.state.one("SELECT payload FROM events")["payload"]
    assert "SECRETSECRET123" not in stored
    assert "[redacted]" in engine.state.one("SELECT text FROM items")["text"]


def test_recall_is_anchor_gated_and_deterministic(engine):
    engine.ingest(history())
    a, b = recall(engine), recall(engine)
    assert a == b
    kinds = [i["kind"] for i in a["items"]]
    assert kinds[:2] == ["pitfall", "pitfall"]   # the quirk is reachable only through N-2 constraining N-1
    assert kinds[-1] == "tool-quirk"
    files_only = recall(engine, selection={})
    assert {i["kind"] for i in files_only["items"]} == {"pitfall"}   # 2 hops from the file never reach it
    assert all(i["status"] == "active" and i["estimated_tokens"] > 0 for i in a["items"])
    assert a["related_paths"][0]["path"] == "tests/test_invoice.py"
    assert a["provider"]["name"] == "owm"


def test_recall_diversity_drops_near_duplicates(engine):
    engine.ingest([note("pitfall", "Rounding happens before tax.", about=["a.py"]),
                   note("pitfall", "Rounding happens before tax.", about=["a.py"], change="C-2")])
    got = recall(engine, files=["a.py"], selection={})
    assert len(got["items"]) == 1


def test_query_only_recall(engine):
    engine.ingest(history())
    got = recall(engine, files=[], selection={}, query="login session cookie")
    assert got["items"][0]["kind"] == "tool-quirk"


def test_budget_is_respected(engine):
    engine.ingest(history())
    full = recall(engine)
    assert len(full["items"]) >= 2
    budget = full["items"][0]["estimated_tokens"]
    tight = recall(engine, budget_tokens=budget)
    assert sum(i["estimated_tokens"] for i in tight["items"]) <= budget
    assert len(tight["items"]) == 1
    assert recall(engine, budget_tokens=0)["items"] == []


def test_retrieve_hints_never_invent_paths(engine):
    engine.ingest(history())
    got = recall(engine, retrieve=[{"path": "docs/billing.md", "category": "references"},
                                   {"path": "src/billing/invoice.py", "category": "files"},
                                   {"path": "docs/other.md", "category": "references"}])
    paths = [h["path"] for h in got["retrieve_hints"]]
    assert set(paths) == {"docs/billing.md", "src/billing/invoice.py"}


def test_outcomes_reinforce_served_items(engine):
    engine.ingest(history())
    pitfall = item_ids(engine, "pitfall")[0]
    engine.ingest([ev("recall.served", {"items": [{"id": pitfall, "rank": 0}]}, change="C-5"),
                   ev("review.recorded", {"verdict": "pass", "attempt": 1}, change="C-5"),
                   ev("change.closed", {"closed_by": "human"}, change="C-5")])
    row = engine.state.item(pitfall)
    assert row["alpha"] > 2.9 and row["beta"] == 1.0
    signals = [r["signal"] for r in engine.state.all("SELECT signal FROM credits WHERE item = ?", (pitfall,))]
    assert signals == ["review.first-pass", "change.closed"]


def test_an_item_flagged_on_a_change_earns_nothing_from_its_success(engine):
    engine.ingest(history())
    good, bad = item_ids(engine, "pitfall")[:2]
    engine.ingest([ev("recall.served", {"items": [{"id": good, "rank": 0}, {"id": bad, "rank": 0}]}, change="C-5"),
                   ev("feedback", {"item": bad, "verdict": "misleading"}),
                   ev("review.recorded", {"verdict": "pass", "attempt": 1}, change="C-5"),
                   ev("change.closed", {"closed_by": "human"}, change="C-5")])
    assert engine.state.item(good)["alpha"] > 2.9
    assert engine.state.item(bad)["alpha"] == 1.0 and engine.state.item(bad)["beta"] > 2.9   # closing decays a little
    # a flag given before the item was served to a change does not taint that change
    engine.ingest([ev("recall.served", {"items": [{"id": bad, "rank": 0}]}, change="C-6"),
                   ev("change.closed", {"closed_by": "human"}, change="C-6")])
    assert engine.state.item(bad)["alpha"] > 1.5
    # helpful after misleading on the same change restores its credit
    engine.ingest([ev("recall.served", {"items": [{"id": good, "rank": 0}]}, change="C-7"),
                   ev("feedback", {"item": good, "verdict": "misleading"}),
                   ev("feedback", {"item": good, "verdict": "helpful"})])
    assert engine.state.flagged_on("C-7", good) is False


def test_blocked_review_and_regression_are_weak_negatives(engine):
    engine.ingest(history())
    pitfall = item_ids(engine, "pitfall")[0]
    engine.ingest([ev("recall.served", {"items": [pitfall]}, change="C-5"),
                   ev("review.recorded", {"verdict": "blocked"}, change="C-5"),
                   ev("change.status", {"from": "review", "to": "in-progress"}, change="C-5"),
                   ev("review.recorded", {"verdict": "pass"}, change="C-5")])
    row = engine.state.item(pitfall)
    assert row["alpha"] == 1.0 and abs(row["beta"] - 1.6) < 1e-9   # second attempt's pass earns nothing


def test_fast_forward_credits_execution_kinds_only(engine):
    engine.ingest([note("pitfall", "p", about=["a.py"]), note("context-hint", "read docs/a.md first", about=["a.py"])])
    pitfall, hint = item_ids(engine)
    engine.ingest([ev("recall.served", {"items": [pitfall, hint]}, change="C-5"),
                   ev("change.closed", {"closed_by": "fast-forward"}, change="C-5")])
    assert engine.state.item(pitfall)["alpha"] > 1.5
    assert engine.state.item(hint)["alpha"] == 1.0


def test_feedback_wrong_contests_and_helpful_clears(engine):
    engine.ingest(history())
    pitfall = item_ids(engine, "pitfall")[0]
    out = engine.feedback({"item": pitfall, "verdict": "wrong", "reason": "tax rounds first now"})
    assert out["item"]["status"] == "contested"
    statuses = {i["id"]: i["status"] for i in recall(engine)["items"]}
    assert statuses.get(pitfall, "contested") == "contested"
    assert engine.feedback({"item": pitfall, "verdict": "helpful"})["item"]["status"] == "active"


def test_plan_miss_penalizes_served_overlapping_items(engine):
    engine.ingest(history())
    pitfall = item_ids(engine, "pitfall")[0]
    engine.ingest([ev("recall.served", {"items": [pitfall]}, change="C-5"),
                   note("plan-miss", "Design missed the tax provider", about=["src/billing/invoice.py"], change="C-5")])
    assert engine.state.item(pitfall)["beta"] == 2.0


def test_low_utility_items_are_archived_by_activity_not_time(engine):
    engine.ingest([note("pitfall", "bad advice", about=["a.py"])])
    bad = item_ids(engine)[0]
    engine.feedback({"item": bad, "verdict": "misleading"})
    engine.feedback({"item": bad, "verdict": "misleading", "reason": "again"})
    for i in range(4):
        engine.ingest([ev("change.closed", {"closed_by": "human"}, change=f"C-{i}")])
    assert not engine.state.item(bad)["archived"]
    engine.ingest([ev("change.closed", {"closed_by": "human"}, change="C-4")])
    assert engine.state.item(bad)["archived"]
    assert recall(engine, files=["a.py"], selection={})["items"] == []


def test_retired_need_makes_need_only_items_stale(engine):
    engine.ingest(history() + [note("context-hint", "N-1 wording is tricky", needs=["N-1"])])
    hint = item_ids(engine, "context-hint")[0]
    assert hint in [i["id"] for i in recall(engine)["items"]]
    engine.ingest([ev("need.snapshot", {"needs": [], "retired": ["N-1"]})])
    assert engine.state.item(hint)["stale"] == 1
    assert hint not in [i["id"] for i in recall(engine)["items"]]
    assert engine.state.item(item_ids(engine, "pitfall")[0])["stale"] == 0   # it also has a path anchor


def test_missing_anchor_paths_are_stale_at_recall(engine, tmp_path):
    root = tmp_path / "repo"
    (root / "src/billing").mkdir(parents=True)
    engine.configure({"root": str(root)})
    engine.ingest(history())
    assert recall(engine)["items"] == []
    (root / "src/billing/invoice.py").write_text("")
    assert recall(engine)["items"]


def test_disposed_change_moves_anchors_to_destinations(engine):
    engine.ingest([note("context-hint", "the retry budget is in the ADR", change="C-7")])
    hint = item_ids(engine)[0]
    engine.ingest([ev("change.disposed", {"destinations": ["docs/adr/0004.md"]}, change="C-7")])
    assert engine.state.anchors(hint) == {"path": ["docs/adr/0004.md"], "need": [], "change": []}
    assert recall(engine, files=["docs/adr/0004.md"], selection={})["items"][0]["id"] == hint


def test_forget_by_id_about_and_change(engine):
    engine.ingest(history())
    pitfalls = item_ids(engine, "pitfall")
    out = engine.forget({"ids": [pitfalls[0]]})
    assert out["forgotten"] == [pitfalls[0]]
    assert out["erasure"] == ("done" if engine.backend == "memory" else "pending")
    assert pitfalls[0] not in [i["id"] for i in recall(engine)["items"]]
    assert engine.forget({"about": "src/billing"})["forgotten"] == sorted(pitfalls[1:])
    quirk = item_ids(engine, "tool-quirk")[0]
    assert engine.forget({"change": "C-9"})["forgotten"] == [quirk]
    assert item_ids(engine) == []


def test_forget_erases_text_and_redelivery_stays_forgotten(engine, home):
    events = history()
    engine.ingest(events)
    pitfall = item_ids(engine, "pitfall")[0]
    engine.forget({"ids": [pitfall]})
    engine.compact()
    secret = b"tests that build invoices by hand"
    leaks = [p for p in home.rglob("*") if p.is_file() and secret in p.read_bytes()]
    assert leaks == []
    assert engine.status()["erasure"] == "done"
    assert engine.ingest(events)["accepted"] == 0   # the outbox resends: the tombstone keeps it forgotten
    assert pitfall not in item_ids(engine)


def test_forget_cascades_to_proposals(engine):
    engine.ingest(history())
    for pitfall in item_ids(engine, "pitfall"):
        engine.feedback({"item": pitfall, "verdict": "helpful"})
    proposal = engine.proposals({})["proposals"][0]
    out = engine.forget({"ids": [proposal["supersedes"][0]]})
    assert proposal["id"] in out["cascaded"]


def test_promotion_turns_members_into_pointers(engine):
    engine.ingest(history())
    for pitfall in item_ids(engine, "pitfall"):
        engine.feedback({"item": pitfall, "verdict": "helpful"})
    proposals = engine.proposals({})["proposals"]
    assert len(proposals) == 1
    p = proposals[0]
    assert p["home"] == "engineering-doc" and p["evidence"] == ["C-1", "C-2", "C-3"]
    assert len(p["supersedes"]) == 3
    out = engine.resolve({"proposal": p["id"], "outcome": "promoted", "destination": "docs/billing.md"})
    assert out["resolved"] and sorted(out["items"]) == sorted(p["supersedes"])
    items = [i for i in recall(engine)["items"] if i["kind"] == "pitfall"]
    assert len(items) == 1   # one pointer per destination
    assert items[0]["status"] == "pointer" and items[0]["text"] == "Promoted to docs/billing.md; read it there."
    assert engine.proposals({})["proposals"] == []


def test_round_lessons_noted_outside_changes_recur_into_a_proposal(engine):
    texts = ["Give UI and API tasks to separate workers; a shared worker stalled on context.",
             "Give UI and API tasks to separate workers again; a shared worker stalled on context.",
             "Give the UI and API tasks to separate workers; the shared worker stalled on context."]
    engine.ingest([note("round-lesson", text) for text in texts]
                  + [note("round-lesson", texts[0], about=["docs/round.md"])])   # linked: never joins them
    lessons = item_ids(engine, "round-lesson")
    engine.feedback({"item": lessons[0], "verdict": "helpful"})
    assert engine.proposals({})["proposals"] == []   # mean utility still too low
    engine.ingest([note("round-lesson", "Kept: separate workers for UI and API.", refers=lessons[2], outcome="kept")])
    proposals = engine.proposals({})["proposals"]
    assert len(proposals) == 1
    p = proposals[0]
    assert p["home"] == "round-guidance" and sorted(p["supersedes"]) == sorted(lessons[:3])
    assert p["evidence"] == sorted(lessons[:3])   # each lesson noted outside a change is its own occasion
    assert item_ids(engine, "round-lesson") == lessons   # a trial result is credit, not a new lesson
    before = engine.state.item(lessons[3])["beta"]
    engine.ingest([note("round-lesson", "Reverted: no time saved.", refers=lessons[3], outcome="reverted")])
    assert engine.state.item(lessons[3])["beta"] == before + 1.5
    bad = engine.ingest([note("round-lesson", "?", refers=lessons[3], outcome="maybe")])
    assert bad["accepted"] == 0 and "kept or reverted" in bad["rejected"][0]["error"]
    lost = engine.ingest([note("round-lesson", "Kept.", refers="m-0000000000000000", outcome="kept")])
    assert lost["accepted"] == 0 and "unknown item" in lost["rejected"][0]["error"]


def test_rejected_proposal_returns_only_with_new_evidence(engine):
    engine.ingest(history())
    for pitfall in item_ids(engine, "pitfall"):
        engine.feedback({"item": pitfall, "verdict": "helpful"})
    p = engine.proposals({})["proposals"][0]
    engine.resolve({"proposal": p["id"], "outcome": "rejected"})
    assert engine.proposals({})["proposals"] == []
    engine.ingest([note("pitfall", "Rounding happens before tax; hand-built invoice tests miss it again.",
                        about=["src/billing/invoice.py"], change="C-4")])
    newest = item_ids(engine, "pitfall")[-1]
    engine.feedback({"item": newest, "verdict": "helpful"})
    again = engine.proposals({})["proposals"]
    assert len(again) == 1 and again[0]["evidence"] == ["C-1", "C-2", "C-3", "C-4"]


def test_rebuild_reproduces_state_and_recall(engine):
    engine.ingest(history())
    pitfall = item_ids(engine, "pitfall")[0]
    engine.ingest([ev("recall.served", {"items": [pitfall]}, change="C-5"),
                   ev("review.recorded", {"verdict": "pass"}, change="C-5")])
    before = recall(engine)
    engine.rebuild()
    assert recall(engine) == before


def test_team_scope_refuses_preferences(engine):
    engine.configure({"scope": "team"})
    out = engine.ingest([note("preference", "Scott likes tables", about=["README.md"])])
    assert out["accepted"] == 0 and "local-scope" in out["rejected"][0]["error"]


def test_the_query_reaches_past_the_structural_gate_only_for_close_matches(engine):
    engine.ingest([note("pitfall", "Tax rounding happens per line before summing.", about=["src/tax.py"], change="C-1"),
                   note("tool-quirk", "Export tests need TZ=UTC.", about=["tests/test_export.py"], change="C-2")])
    fresh = engine.recall({"files": ["src/reports/new.py"], "selection": {"changes": ["C-9"]},
                           "query": "tax rounding", "budget_tokens": 500})
    assert fresh["items"] and fresh["items"][0]["text"].startswith("Tax rounding")
    unrelated = engine.recall({"files": ["src/reports/new.py"], "selection": {"changes": ["C-9"]},
                               "query": "order book depth chart", "budget_tokens": 500})
    assert unrelated["items"] == []   # the query alone admits only what it relates to
    strong = engine.recall({"files": ["tests/test_export.py"], "query": "tax rounding", "budget_tokens": 500})
    assert [i["text"] for i in strong["items"]] == ["Tax rounding happens per line before summing.",
                                                    "Export tests need TZ=UTC."]
    weak = engine.recall({"files": ["tests/test_export.py"], "query": "export timezone", "budget_tokens": 500})
    assert [i["text"] for i in weak["items"]] == ["Export tests need TZ=UTC."]   # anchored elsewhere stays out
    assert engine.recall({"files": ["src/reports/new.py"], "budget_tokens": 500})["items"] == []


def test_unlinked_lessons_reach_a_change_scoped_recall(engine):
    engine.ingest(history() + [
        note("round-lesson", "Give UI and API tasks to separate workers; a shared worker stalled twice."),
        note("tool-quirk", "The test runner needs --pool=forks under WSL or it hangs.", change="C-1")])
    texts = lambda got: [i["text"] for i in got["items"]]
    wsl = recall(engine, query="test runner hangs under WSL")
    assert "The test runner needs --pool=forks under WSL or it hangs." in texts(wsl)
    assert not any("separate workers" in t for t in texts(wsl))   # unrelated to the query
    split = recall(engine, intent="coordinate", query="separate workers for UI and API tasks")
    assert texts(split)[0].startswith("Give UI and API tasks")
    bare = engine.recall({"intent": "coordinate", "budget_tokens": 4000})
    assert [i["kind"] for i in bare["items"]] == ["round-lesson"]   # no selection, no query: what the intent weighs most
    anchored = recall(engine)
    assert {i["kind"] for i in anchored["items"]} == {"pitfall", "tool-quirk"}
    assert "The test runner needs --pool=forks under WSL or it hangs." in texts(anchored)


def test_outside_items_are_capped(engine):
    from owm.recall import OUTSIDE_MAX
    topics = ["Start the e2e suite last", "Brief workers with doc sections", "Review only the diff",
              "Pin the database image", "Batch migrations per round", "Seed the market before load tests",
              "Rotate the review model", "Cap worker sessions at 200k tokens", "Run lint before the type check"]
    engine.ingest([note("round-lesson", f"{topic}; it saved time in round {i}.") for i, topic in enumerate(topics)])
    got = engine.recall({"intent": "coordinate", "budget_tokens": 4000})
    assert len(got["items"]) == OUTSIDE_MAX
