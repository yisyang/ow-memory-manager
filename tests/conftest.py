import hashlib
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
PROJECT = "proj-1"
_counter = itertools.count(1)


@pytest.fixture(params=["memory", "ladybug"])
def backend(request, monkeypatch):
    monkeypatch.setenv("OWM_STORE", request.param)
    return request.param


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("OWM_HOME", str(tmp_path / "owm"))
    monkeypatch.setenv("OWM_NO_BACKGROUND", "1")
    if os.environ.get("OWM_TEST_MODEL_DIR"):   # run the whole suite on the semantic embedder too
        monkeypatch.setenv("OWM_MODEL_DIR", os.environ["OWM_TEST_MODEL_DIR"])
    return tmp_path / "owm"


@pytest.fixture
def engine(backend):
    from owm.engine import Engine
    eng = Engine(PROJECT)
    yield eng
    eng.close()


def ev(type_, data=None, change=None, needs=None, id=None, at=None):
    n = next(_counter)
    subject = {}
    if change:
        subject["change"] = change
    if needs:
        subject["needs"] = needs
    digest = hashlib.sha256(json.dumps([type_, subject, data], sort_keys=True).encode()).hexdigest()[:16]
    return {"contract": 1, "id": id or f"e-{type_}-{digest}", "type": type_, "at": at or f"2026-12-{1 + n % 28:02d}T00:00:00Z",
            "project": PROJECT, "head": None, "subject": subject, "data": data or {}}


def note(kind, text, about=(), change=None, needs=None, **extra):
    return ev("observation", {"kind": kind, "text": text, "about": list(about), **extra}, change=change, needs=needs)


def history():
    """A small project: billing needs and files, three changes that hit the same rounding pitfall."""
    events = [ev("need.snapshot", {"needs": [
        {"id": "N-1", "digest": "d1", "currency": "current", "references": ["docs/billing.md"]},
        {"id": "N-2", "digest": "d2", "currency": "current", "references": ["docs/auth.md"],
         "relations": [{"type": "constrains", "target": "N-1"}]},
    ]})]
    texts = ["Rounding happens before tax; tests that build invoices by hand miss it.",
             "Invoice rounding happens before tax is applied; hand-built invoice tests miss it.",
             "Rounding before tax again: hand-built invoices in tests miss the rounding step."]
    for i, text in enumerate(texts, 1):
        c = f"C-{i}"
        events += [ev("task.completed", {"task": "T-1", "files": ["src/billing/invoice.py", "tests/test_invoice.py"]},
                      change=c, needs=["N-1"]),
                   note("pitfall", text, about=["src/billing/invoice.py"], change=c, needs=["N-1"])]
    events += [ev("task.completed", {"task": "T-1", "files": ["src/auth/login.py"]}, change="C-9", needs=["N-2"]),
               note("tool-quirk", "The login test harness needs a fresh session cookie per test.",
                    about=["src/auth/login.py"], change="C-9", needs=["N-2"])]
    return events


def item_ids(engine, kind=None):
    rows = engine.state.all("SELECT id FROM items" + (" WHERE kind = ?" if kind else "") + " ORDER BY seq",
                            (kind,) if kind else ())
    return [r["id"] for r in rows]


def owm(op, request, env_extra=None, admin=False):
    env = {**os.environ, "PYTHONPATH": str(SRC), **(env_extra or {})}
    argv = [sys.executable, "-m", "owm.cli"] + (op if admin else ["ow-memory/1", op])
    proc = subprocess.run(argv, input=json.dumps(request) if isinstance(request, dict) else request,
                          capture_output=True, text=True, env=env, timeout=60)
    return proc.returncode, json.loads(proc.stdout) if proc.stdout.strip() else None
