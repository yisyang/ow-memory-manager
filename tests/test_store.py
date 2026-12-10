import pytest

from owm.embed import HashEmbedder
from owm.store import open_store
from owm.store.port import Edge, Node, Ops

E = HashEmbedder()


def mem(i, text):
    return Node(i, "memory", text, tuple(E.embed(text)))


@pytest.fixture
def store(backend, tmp_path):
    s = open_store(backend, tmp_path / "g", E.dim)
    yield s
    s.close()


def seed(store):
    ops = Ops()
    ops.node(Node("f:a.py", "file", "a.py"))
    ops.node(Node("f:b.py", "file", "b.py"))
    ops.node(mem("m-1", "rounding before tax in invoices"))
    ops.node(mem("m-2", "login harness needs a fresh cookie"))
    ops.edge(Edge("m-1", "f:a.py", "ANCHORS", 1.0))
    ops.edge(Edge("m-2", "f:b.py", "ANCHORS", 1.0))
    ops.edge(Edge("f:a.py", "f:b.py", "CO_CHANGED", 0.3))
    store.apply([ops])


def test_upsert_is_idempotent_and_merges_edges(store):
    seed(store)
    seed(store)
    assert store.count() == (4, 3)
    ops = Ops()
    ops.edge(Edge("f:a.py", "f:b.py", "CO_CHANGED", 0.9))
    store.apply([ops])
    assert store.count() == (4, 3)
    assert {e.weight for e in store.neighbors(["f:a.py"]) if e.type == "CO_CHANGED"} == {0.9}


def test_neighbors_both_directions(store):
    seed(store)
    got = {(e.src, e.dst, e.type) for e in store.neighbors(["f:a.py"])}
    assert got == {("m-1", "f:a.py", "ANCHORS"), ("f:a.py", "f:b.py", "CO_CHANGED")}


def test_clear_out_and_delete(store):
    seed(store)
    store.apply([Ops(clear_out=[("m-1", ("ANCHORS",))])])
    assert not [e for e in store.neighbors(["m-1"])]
    store.apply([Ops(delete={"m-2"})])
    assert store.count() == (3, 1)
    assert [h for h, _ in store.vector_search(E.embed("fresh cookie login"), 5)] == ["m-1"]


def test_vector_and_text_search(store):
    seed(store)
    assert store.vector_search(E.embed("login harness cookie"), 1)[0][0] == "m-2"
    assert store.text_search("rounding tax", 5)[0][0] == "m-1"
    assert store.text_search("   ", 5) == []


def test_persists_across_reopen(backend, tmp_path):
    s = open_store(backend, tmp_path / "g", E.dim)
    seed(s)
    s.close()
    s = open_store(backend, tmp_path / "g", E.dim)
    try:
        assert s.count() == (4, 3)
        assert s.text_search("rounding", 5)[0][0] == "m-1"
    finally:
        s.close()


def test_ladybug_unclean_open_rebuilds_text_index(tmp_path, monkeypatch):
    monkeypatch.setenv("OWM_STORE", "ladybug")
    s = open_store("ladybug", tmp_path / "g", E.dim)
    seed(s)
    s.close()
    (tmp_path / "g" / "open.marker").write_text("12345")   # as if a process died holding the store
    s = open_store("ladybug", tmp_path / "g", E.dim)
    try:
        assert s.recovered
        assert s.text_search("rounding", 5)[0][0] == "m-1"
    finally:
        s.close()
    assert not (tmp_path / "g" / "open.marker").exists()


def test_large_batches_rebuild_the_vector_index(store):
    seed(store)
    ops = Ops()
    for i in range(150):
        ops.node(mem(f"m-x{i:03d}", f"filler note {i} about queue worker {i % 7}"))
    store.apply([ops])
    assert store.count()[0] == 154
    assert store.vector_search(E.embed("login harness needs a fresh cookie"), 1)[0][0] == "m-2"
    assert store.vector_search(E.embed("filler note 42 about queue worker 0"), 1)[0][0] == "m-x042"
