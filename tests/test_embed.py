import hashlib
import json
import math
import os
import struct
from pathlib import Path

import pytest

from owm import embed, models
from owm.errors import Unavailable

VOCAB = ["[UNK]", "tax", "round", "##ing", "per", "line", "-", ";", "cafe", "東", "京", "invoice", "date", "zone"]
ROWS = {  # a tiny 4-dimensional "model": billing words point one way, dates another
    "tax": [1, 0, 0, 0], "round": [1, 0, 0, 0], "##ing": [0.5, 0, 0, 0], "invoice": [0.9, 0.1, 0, 0],
    "date": [0, 1, 0, 0], "zone": [0, 0.9, 0.1, 0], "[UNK]": [0, 0, 0, 9],
}


def tokenizer_spec(vocab=VOCAB):
    return {"model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
                      "max_input_chars_per_word": 12, "vocab": {t: i for i, t in enumerate(vocab)}},
            "normalizer": {"type": "BertNormalizer", "clean_text": True, "handle_chinese_chars": True,
                           "strip_accents": None, "lowercase": True},
            "pre_tokenizer": {"type": "BertPreTokenizer"}}


def write_model(directory: Path, dim=4):
    directory.mkdir(parents=True, exist_ok=True)
    data = b"".join(struct.pack(f"<{dim}f", *ROWS.get(tok, [0.1] * dim)) for tok in VOCAB)
    header = json.dumps({"embeddings": {"dtype": "F32", "shape": [len(VOCAB), dim],
                                        "data_offsets": [0, len(data)]}}).encode()
    (directory / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + data)
    (directory / "tokenizer.json").write_text(json.dumps(tokenizer_spec()))
    (directory / "config.json").write_text(json.dumps({"model_type": "model2vec", "normalize": True}))
    return directory


def names(text):
    tok = embed.WordPiece(tokenizer_spec())
    inverse = {i: t for t, i in tok.vocab.items()}
    return [inverse[i] for i in tok.ids(text)]


def test_wordpiece_follows_bert_normalization_and_splitting():
    assert names("Tax rounding per-line;") == ["tax", "round", "##ing", "per", "-", "line", ";"]
    assert names("CAFÉ\t東京") == ["cafe", "東", "京"]            # accents stripped, ideographs split
    assert names("taxes") == ["[UNK]"]                              # no full tokenization: one unknown token
    assert names("tax\x00​ ") == ["tax"]                        # control and format characters dropped
    assert names("roundinground" + "x" * 10) == ["[UNK]"]          # longer than max_input_chars_per_word


def test_static_embedder_mean_pools_known_tokens(tmp_path):
    model = embed.StaticEmbedder(write_model(tmp_path / "m"), "tiny", "0" * 40)
    vec = model.embed("tax rounding")                 # tax, round, ##ing → mean [0.833, 0, 0, 0]
    assert model.dim == 4 and model.model_id == "tiny@000000000000/1"
    assert vec == pytest.approx([1, 0, 0, 0])
    assert math.isclose(sum(x * x for x in model.embed("invoice date zone")), 1.0)
    assert model.embed("taxes unknown") == [1.0, 0.0, 0.0, 0.0]   # only unknown tokens: a valid unit vector
    billing, dates = model.embed("tax invoice"), model.embed("date zone")
    assert embed.cosine(billing, model.embed("rounding")) > 0.9 > embed.cosine(billing, dates)


def test_static_embedder_rejects_a_damaged_model(tmp_path):
    directory = write_model(tmp_path / "m")
    raw = (directory / "model.safetensors").read_bytes()
    (directory / "model.safetensors").write_bytes(raw[:-8])
    with pytest.raises(Unavailable, match="truncated"):
        embed.StaticEmbedder(directory, "tiny", "0" * 40)
    (directory / "tokenizer.json").write_text(json.dumps({"model": {"type": "BPE"}}))
    with pytest.raises(Unavailable, match="unsupported tokenizer"):
        embed.StaticEmbedder(directory, "tiny", "0" * 40)


@pytest.fixture
def tiny_registry(tmp_path, monkeypatch):
    source = write_model(tmp_path / "source")
    files = {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
             for name in ("config.json", "tokenizer.json", "model.safetensors")}
    monkeypatch.setitem(models.MODELS, "tiny", {"source": "https://example.invalid/tiny", "license": "MIT",
                                                "revision": "1" * 40, "files": files})
    monkeypatch.setattr(models, "DEFAULT", "tiny")
    monkeypatch.delenv("OWM_MODEL_DIR", raising=False)
    return source


def test_fetch_verifies_digests_and_installs_atomically(tiny_registry, home, monkeypatch):
    assert models.installed("tiny") is None
    assert isinstance(embed.default_embedder(), embed.HashEmbedder)
    (tiny_registry / "config.json").write_text("{}")
    with pytest.raises(Unavailable, match="expected"):
        models.fetch("tiny", tiny_registry)
    assert models.installed("tiny") is None and not list((home / "models").iterdir())   # no partial install
    write_model(tiny_registry)
    assert models.fetch("tiny", tiny_registry)["fetched"] is True
    assert models.fetch("tiny", tiny_registry)["fetched"] is False
    chosen = embed.default_embedder()
    assert isinstance(chosen, embed.StaticEmbedder) and chosen.model_id.startswith("tiny@")
    monkeypatch.setenv("OWM_EMBEDDER", "hash")
    assert isinstance(embed.default_embedder(), embed.HashEmbedder)


def test_a_named_model_that_is_missing_is_an_error(tiny_registry, monkeypatch):
    monkeypatch.setenv("OWM_EMBEDDER", "tiny")
    with pytest.raises(Unavailable, match="owm model fetch tiny"):
        embed.default_embedder()
    with pytest.raises(Exception, match="unknown model"):
        models.model_dir("nope")


def test_changing_the_model_rebuilds_the_graph(tiny_registry, engine):
    from conftest import note
    engine.ingest([note("pitfall", "Tax rounding per line.", about=["src/tax.py"], change="C-1")])
    engine.store   # project into the hash-embedded graph
    models.fetch("tiny", tiny_registry)
    from owm.engine import Engine
    engine.close()
    with Engine("proj-1") as again:
        assert again.embedder.model_id.startswith("tiny@")
        assert again.status()["embedder"].startswith("tiny@")
        found = again.recall({"files": ["src/tax.py"], "query": "rounding", "budget_tokens": 500})
        assert [i["text"] for i in found["items"]] == ["Tax rounding per line."]
    engine.__init__("proj-1")   # let the fixture close a live engine


@pytest.mark.skipif(not os.environ.get("OWM_TEST_MODEL_DIR"), reason="set OWM_TEST_MODEL_DIR to a fetched model root")
def test_the_real_model_separates_paraphrases_from_unrelated_text():
    model = embed.default_embedder()
    assert isinstance(model, embed.StaticEmbedder)
    lesson = "The export tests need TZ=UTC; a local time zone shifts the CSV date column and fails only on CI."
    near = model.embed("spreadsheet dates move by a day depending on the machine's timezone")
    far = model.embed("fractions of a penny lost when adding up VAT")
    assert embed.cosine(model.embed(lesson), near) > embed.cosine(model.embed(lesson), far) + 0.15
