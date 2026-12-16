"""The ow-memory/1 wire contract, through the real CLI in subprocesses."""

import json
import os
import subprocess
import sys

import pytest

from conftest import PROJECT, SRC, ev, history, owm

RECALL = {"contract": 1, "project": PROJECT, "intent": "implement", "files": ["src/billing/invoice.py"],
          "selection": {"needs": ["N-1"]}, "budget_tokens": 4000}


@pytest.fixture
def loaded(backend):
    code, out = owm("ingest", {"contract": 1, "project": PROJECT, "events": history()})
    assert code == 0 and out["accepted"] == len(history())
    return backend


def test_handshake_without_project():
    code, out = owm("handshake", {"contract": 1})
    assert code == 0
    assert out["contract"] == 1 and out["provider"] == "owm"
    assert out["model_calls"] is False and out["data_leaves_machine"] is False
    assert {"ingest", "recall", "forget", "export"} <= set(out["capabilities"])


@pytest.mark.parametrize("op,request_,code", [
    ("recall", "not json", 2),
    ("recall", "[1, 2]", 2),
    ("bogus", {"contract": 1, "project": PROJECT}, 2),
    ("recall", {"contract": 2, "project": PROJECT}, 2),
    ("recall", {"contract": 1}, 2),
    ("recall", {"contract": 1, "project": "../escape"}, 2),
    ("recall", {"contract": 1, "project": "library"}, 2),
    ("recall", {"contract": 1, "project": PROJECT, "intent": "dream"}, 2),
    ("recall", {"contract": 1, "project": PROJECT, "files": ["/etc/passwd"]}, 2),
    ("ingest", {"contract": 1, "project": PROJECT, "events": "nope"}, 2),
])
def test_invalid_requests_exit_2(op, request_, code):
    got, out = owm(op, request_)
    assert got == code and "error" in out


def test_other_contract_versions_are_refused():
    proc = subprocess.run([sys.executable, "-m", "owm.cli", "ow-memory/2", "handshake"], input="{}",
                          capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(SRC)})
    assert proc.returncode == 2


def test_busy_project_exits_3(home):
    from owm.engine import Engine
    with Engine(PROJECT):
        code, out = owm("status", {"contract": 1, "project": PROJECT})
    assert code == 3 and "busy" in out["error"]


def test_missing_extension_exits_3(tmp_path):
    code, out = owm("status", {"contract": 1, "project": PROJECT},
                    env_extra={"OWM_STORE": "ladybug", "OWM_LADYBUG_EXTENSIONS": str(tmp_path)})
    assert code == 3 and "extension" in out["error"]


def test_ingest_redelivery_and_recall(loaded):
    code, out = owm("ingest", {"contract": 1, "project": PROJECT, "events": history()[:1]})
    assert code == 0 and out["accepted"] == 0 and out["duplicates"] == 1
    code, a = owm("recall", RECALL)
    code2, b = owm("recall", RECALL)
    assert code == code2 == 0 and a == b
    first = a["items"][0]
    assert set(first) >= {"id", "kind", "text", "anchors", "evidence", "score", "confidence", "status",
                          "last_confirmed", "estimated_tokens"}
    assert first["status"] in ("active", "stale", "contested", "pointer")


def test_feedback_forget_status_round_trip(loaded):
    _, got = owm("recall", RECALL)
    item = got["items"][0]["id"]
    code, out = owm("feedback", {"contract": 1, "project": PROJECT, "item": item, "verdict": "wrong",
                                 "reason": "no longer true"})
    assert code == 0 and out["item"]["status"] == "contested"
    code, out = owm("feedback", {"contract": 1, "project": PROJECT, "item": item, "verdict": "meh"})
    assert code == 2
    code, out = owm("forget", {"contract": 1, "project": PROJECT, "ids": [item]})
    assert code == 0 and out["forgotten"] == [item]
    _, got = owm("recall", RECALL)
    assert item not in [i["id"] for i in got["items"]]
    code, status = owm("status", {"contract": 1, "project": PROJECT})
    assert code == 0 and status["forgotten_events"] == 1


def test_proposals_and_resolve(loaded):
    _, got = owm("recall", {**RECALL, "selection": {}})
    for item in got["items"]:
        owm("feedback", {"contract": 1, "project": PROJECT, "item": item["id"], "verdict": "helpful"})
    code, out = owm("proposals", {"contract": 1, "project": PROJECT})
    assert code == 0 and len(out["proposals"]) == 1
    p = out["proposals"][0]
    code, out = owm("resolve", {"contract": 1, "project": PROJECT, "proposal": p["id"], "outcome": "promoted",
                                "destination": "docs/billing.md"})
    assert code == 0 and out["resolved"]
    _, got = owm("recall", {**RECALL, "selection": {}})
    assert [i["status"] for i in got["items"]] == ["pointer"]


def test_export_import_round_trip(loaded, home):
    _, got = owm("recall", RECALL)
    owm("forget", {"contract": 1, "project": PROJECT, "ids": [got["items"][-1]["id"]]})
    owm("ingest", {"contract": 1, "project": PROJECT, "events": [
        ev("recall.served", {"items": [got["items"][0]["id"]]}, change="C-5"),
        ev("review.recorded", {"verdict": "pass", "attempt": 1}, change="C-5")]})
    code, dump = owm("export", {"contract": 1, "project": PROJECT})
    assert code == 0 and dump["format"] == "owm-export/1"
    assert "tests that build invoices by hand" not in json.dumps(dump["tombstones"])
    _, before = owm("recall", RECALL)

    other = {"OWM_HOME": str(home.parent / "elsewhere")}
    code, out = owm("import", {"contract": 1, "project": PROJECT, "dump": dump}, env_extra=other)
    assert code == 0, out
    _, after = owm("recall", RECALL, env_extra=other)
    assert after == before
    code, again = owm("export", {"contract": 1, "project": PROJECT}, env_extra=other)
    assert again["events"] == dump["events"] and again["tombstones"] == dump["tombstones"]
    code, out = owm("ingest", {"contract": 1, "project": PROJECT, "events": history()}, env_extra=other)
    assert out["accepted"] == 0   # tombstones survive the trip, so the forgotten item stays forgotten


def test_admin_commands(loaded, tmp_path):
    out_file = tmp_path / "dump.json"
    code, out = owm(["export", "--project", PROJECT, "--out", str(out_file)], None, admin=True)
    assert code == 0 and out["exported"] == len(history())
    code, out = owm(["rebuild", "--project", PROJECT], None, admin=True)
    assert code == 0 and out["erasure"] == "done"
    code, out = owm(["status", "--project", PROJECT], None, admin=True)
    assert code == 0 and out["items"]["active"] == 4


def test_ladybug_crash_mid_session_recovers(monkeypatch, home):
    """A process killed while holding the store: the next call sees the marker and rebuilds full-text search."""
    monkeypatch.setenv("OWM_STORE", "ladybug")
    script = ("import os, sys; sys.path.insert(0, %r)\n"
              "from owm.engine import Engine\n"
              "e = Engine(%r); e.store\n"
              "os._exit(9)\n") % (str(SRC), PROJECT)
    owm("ingest", {"contract": 1, "project": PROJECT, "events": history()})
    proc = subprocess.run([sys.executable, "-c", script], env={**os.environ}, timeout=60)
    assert proc.returncode == 9
    code, status = owm("status", {"contract": 1, "project": PROJECT})
    assert code == 0 and status["store"]["recovered"] is True
    code, got = owm("recall", {**RECALL, "files": [], "selection": {}, "query": "login session cookie"})
    assert code == 0 and got["items"][0]["kind"] == "tool-quirk"


def test_background_compaction_completes_erasure(monkeypatch, home):
    monkeypatch.setenv("OWM_STORE", "ladybug")
    monkeypatch.delenv("OWM_NO_BACKGROUND")
    owm("ingest", {"contract": 1, "project": PROJECT, "events": history()})
    _, got = owm("recall", RECALL)
    code, out = owm("forget", {"contract": 1, "project": PROJECT, "about": "src/billing/invoice.py"})
    assert code == 0 and out["erasure"] == "pending" and len(out["forgotten"]) == 3
    import time
    deadline = time.monotonic() + 60
    status = None
    while time.monotonic() < deadline:
        code, status = owm("status", {"contract": 1, "project": PROJECT})
        if code == 0 and status["erasure"] == "done":
            break
        time.sleep(0.5)
    assert status and status["erasure"] == "done"
    leaks = [p for p in home.rglob("*") if p.is_file() and b"Rounding" in p.read_bytes()]
    assert leaks == []


LIBRARY_LOAD = ["library", "load"]
TAB_NOTE = {"id": "lib:tabs", "text": "Check that the visible tab matches the selected tab. docs/knowledge/design.md#tabs"}
TAB_QUERY = {"query": "visible selected tab", "project": PROJECT}


def test_library_recall_has_two_places_beside_unchanged_project_items(loaded, monkeypatch, home):
    monkeypatch.setenv("OWM_EMBEDDER", "hash")
    query = {**RECALL, **TAB_QUERY}
    code, before = owm("recall", query)
    assert code == 0 and before["items"] and before["library"] == []
    assert not (home / "library").exists()

    notes = [
        {**TAB_NOTE, "id": f"lib:{anchor}", "text": TAB_NOTE["text"].replace("#tabs", f"#{anchor}")}
        for anchor in ("tabs", "tab-selection", "tab-panels")
    ]
    assert owm(LIBRARY_LOAD, {"items": notes}, admin=True) == (0, {"loaded": 3})
    code, after = owm("recall", query)
    assert code == 0 and after["items"] == before["items"]
    assert len(after["library"]) == 2
    assert after["library"] == sorted(after["library"], key=lambda item: (-item["score"], item["id"]))
    for item in after["library"]:
        assert item["kind"] == "context-hint" and item["anchors"] == {"paths": [], "needs": []}
        assert item["text"].endswith(item["evidence"][0])
    for unrelated in ("", "heliotrope photosynthesis"):
        assert owm("recall", {**query, "query": unrelated})[1]["library"] == []


def test_library_match_ignores_where_the_note_is_kept(monkeypatch):
    monkeypatch.setenv("OWM_EMBEDDER", "hash")

    def score(path):
        note = {"id": "lib:tabs", "text": f"Tabs: exactly one tab looks selected on arrival. {path}"}
        assert owm(LIBRARY_LOAD, {"items": [note]}, admin=True)[0] == 0
        return owm("recall", TAB_QUERY)[1]["library"][0]["score"]
    assert score("docs/knowledge/design.md#tabs") == score("/home/someone/work/a-long-folder/docs/knowledge/design.md#tabs")


def test_library_feedback_is_explicit_deduplicated_and_forgotten_by_project(monkeypatch, home):
    monkeypatch.setenv("OWM_STORE", "memory")
    assert owm(LIBRARY_LOAD, {"items": [TAB_NOTE]}, admin=True)[0] == 0
    other_query = {**TAB_QUERY, "project": "other"}
    initial = owm("recall", other_query)[1]["library"][0]
    served = ev("recall.served", {"items": [TAB_NOTE["id"]]}, change="C-1")
    closed = ev("change.closed", change="C-1")
    assert owm("ingest", {"project": PROJECT, "events": [served, closed]})[1]["accepted"] == 2
    assert owm("recall", other_query)[1]["library"] == [initial]

    rating = ev("feedback", {"item": TAB_NOTE["id"], "verdict": "misleading", "reason": "project-only details"})
    batch = {"project": PROJECT, "events": [rating, rating]}
    assert owm("ingest", batch) == (0, {"accepted": 1, "duplicates": 1, "rejected": []})
    assert owm("recall", TAB_QUERY)[1]["library"] == []
    debited = owm("recall", other_query)[1]["library"][0]
    assert debited["score"] < initial["score"] and debited["confidence"] == round(1 / 3, 6)
    assert b"project-only details" not in (home / "library" / "library.sqlite3").read_bytes()
    assert owm(["rebuild", "--project", PROJECT], None, admin=True)[0] == 0
    code, receipt = owm("feedback", {"project": PROJECT, "event": rating})
    assert code == 0 and receipt == {"recorded": False, "duplicate": True,
                                     "item": {"id": "lib:tabs", "status": "contested", "alpha": 1, "beta": 2}}
    assert owm("recall", other_query)[1]["library"] == [debited]

    helpful = {"item": TAB_NOTE["id"], "verdict": "helpful", "at": "2026-12-16"}
    assert owm("feedback", {**helpful, "project": PROJECT})[1]["item"]["status"] == "active"
    assert owm("feedback", {**helpful, "project": "other"})[1]["item"]["alpha"] == 3
    assert owm("recall", TAB_QUERY)[1]["library"][0]["confidence"] == 0.6
    assert owm("forget", {"project": PROJECT, "all": True})[0] == 0
    assert owm("recall", TAB_QUERY)[1]["library"] == owm("recall", other_query)[1]["library"]
    assert owm("recall", other_query)[1]["library"][0]["confidence"] == round(2 / 3, 6)


def test_library_load_replaces_notes_atomically_and_preserves_kept_ratings(monkeypatch):
    monkeypatch.setenv("OWM_STORE", "memory")
    removed = {"id": "lib:tab-layout", "text": TAB_NOTE["text"].replace("#tabs", "#tab-layout")}
    assert owm(LIBRARY_LOAD, {"items": [TAB_NOTE, removed]}, admin=True)[0] == 0
    for item in (TAB_NOTE, removed):
        assert owm("feedback", {"project": PROJECT, "item": item["id"], "verdict": "helpful"})[0] == 0

    revised = {**TAB_NOTE, "text": "Check the visible selected tab label. docs/knowledge/design.md#tabs"}
    assert owm(LIBRARY_LOAD, {"items": [revised, {**removed, "text": "x" * 601}]}, admin=True)[0] == 2
    before = {item["id"]: item for item in owm("recall", TAB_QUERY)[1]["library"]}
    assert set(before) == {"lib:tabs", "lib:tab-layout"} and before["lib:tabs"]["text"] == TAB_NOTE["text"]

    assert owm(LIBRARY_LOAD, {"items": [revised]}, admin=True)[0] == 0
    after = owm("recall", TAB_QUERY)[1]["library"]
    assert len(after) == 1 and after[0]["text"] == revised["text"] and after[0]["confidence"] == round(2 / 3, 6)
    assert owm(LIBRARY_LOAD, {"items": [revised, removed]}, admin=True)[0] == 0
    restored = {item["id"]: item for item in owm("recall", TAB_QUERY)[1]["library"]}
    assert restored[removed["id"]]["confidence"] == 0.5
    assert owm(LIBRARY_LOAD, {"items": []}, admin=True) == (0, {"loaded": 0})
    assert owm("recall", TAB_QUERY)[1]["library"] == []
