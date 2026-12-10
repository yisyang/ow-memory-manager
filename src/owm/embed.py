"""Text embeddings, dependency-free.

`StaticEmbedder` runs a model2vec static model (potion-base-8M by default): BERT
WordPiece tokens, each mapped to a row of a float32 matrix read straight from the
safetensors file through mmap, mean-pooled and normalized. It captures meaning, not
just shared words, at well under a millisecond per text. `owm model fetch` downloads
it once, pinned by revision and SHA-256; nothing is downloaded otherwise.

`HashEmbedder`, a hashed bag of words, is the fallback while no model is installed. It
captures lexical overlap only. Vectors are tagged with the embedder's model id, and a
model change rebuilds the graph store.
"""

import hashlib
import json
import math
import mmap
import os
import re
import struct
import sys
import unicodedata
from pathlib import Path

from .errors import Unavailable

TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def _unit(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:   # an empty or fully cancelling text still needs a valid unit vector
        vec = [0.0] * len(vec)
        vec[0], norm = 1.0, 1.0
    return [x / norm for x in vec]


class HashEmbedder:
    model_id = "hash-bow-256/1"
    dim = 256
    similar = 0.4    # proposal clustering threshold: lexical vectors score low even for close texts
    related = 0.15   # recall: query similarity that admits an unlinked item
    strong = 0.4     # recall: query similarity that admits an item anchored elsewhere

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        toks = tokens(text)
        for tok in toks + [a + "_" + b for a, b in zip(toks, toks[1:])]:
            h = hashlib.blake2b(tok.encode(), digest_size=8).digest()
            vec[int.from_bytes(h[:4], "little") % self.dim] += 1.0 if h[4] & 1 else -1.0
        return _unit(vec)


# ---------------------------------------------------------------- BERT WordPiece, as tokenizer.json declares it

def _is_cjk(cp: int) -> bool:
    return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x20000 <= cp <= 0x2A6DF
            or 0x2A700 <= cp <= 0x2B73F or 0x2B740 <= cp <= 0x2B81F or 0x2B820 <= cp <= 0x2CEAF
            or 0xF900 <= cp <= 0xFAFF or 0x2F800 <= cp <= 0x2FA1F)


def _is_punct(ch: str) -> bool:
    cp = ord(ch)
    return (33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126
            or unicodedata.category(ch).startswith("P"))


def normalize(text: str, lowercase: bool = True, strip_accents: bool | None = None) -> str:
    """BertNormalizer: drop control characters, pad CJK ideographs, strip accents, lowercase."""
    out = []
    for ch in text:
        cp = ord(ch)
        if cp == 0 or cp == 0xFFFD:
            continue
        cat = unicodedata.category(ch)
        if ch in "\t\n\r" or cat == "Zs":
            out.append(" ")
        elif cat in ("Cc", "Cf"):
            continue
        elif _is_cjk(cp):
            out.append(f" {ch} ")
        else:
            out.append(ch)
    text = "".join(out)
    if strip_accents or (strip_accents is None and lowercase):
        text = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
    return text.lower() if lowercase else text


def pre_tokenize(text: str) -> list[str]:
    """BertPreTokenizer: split on whitespace, and isolate every punctuation character."""
    words = []
    for chunk in text.split():
        start = 0
        for i, ch in enumerate(chunk):
            if _is_punct(ch):
                if start < i:
                    words.append(chunk[start:i])
                words.append(ch)
                start = i + 1
        if start < len(chunk):
            words.append(chunk[start:])
    return words


class WordPiece:
    def __init__(self, spec: dict):
        model = spec.get("model") or {}
        if model.get("type") != "WordPiece":
            raise Unavailable(f"unsupported tokenizer model {model.get('type')!r}")
        norm = spec.get("normalizer") or {}
        if norm.get("type") != "BertNormalizer" or (spec.get("pre_tokenizer") or {}).get("type") != "BertPreTokenizer":
            raise Unavailable("only BERT normalization and pre-tokenization are supported")
        self.vocab = model["vocab"]
        self.unk = model.get("unk_token", "[UNK]")
        self.prefix = model.get("continuing_subword_prefix", "##")
        self.max_chars = model.get("max_input_chars_per_word", 100)
        self.lowercase = norm.get("lowercase", True)
        self.strip_accents = norm.get("strip_accents")

    def ids(self, text: str) -> list[int]:
        """Token ids without special tokens; a word with no full tokenization becomes the unknown token."""
        out = []
        for word in pre_tokenize(normalize(text, self.lowercase, self.strip_accents)):
            if len(word) > self.max_chars:
                out.append(self.vocab[self.unk])
                continue
            pieces, start = [], 0
            while start < len(word):
                end = len(word)
                while end > start:
                    piece = word[start:end] if start == 0 else self.prefix + word[start:end]
                    if piece in self.vocab:
                        pieces.append(self.vocab[piece])
                        break
                    end -= 1
                if end == start:
                    pieces = [self.vocab[self.unk]]
                    break
                start = end
            out.extend(pieces)
        return out


# ---------------------------------------------------------------- static model

class StaticEmbedder:
    similar = 0.75   # proposal clustering threshold for semantic vectors
    related = 0.3    # recall: query similarity that admits an unlinked item
    strong = 0.6     # recall: query similarity that admits an item anchored elsewhere

    def __init__(self, directory: Path, name: str, revision: str):
        directory = Path(directory)
        try:
            config = json.loads((directory / "config.json").read_text())
            self.tokenizer = WordPiece(json.loads((directory / "tokenizer.json").read_text(encoding="utf-8")))
            with open(directory / "model.safetensors", "rb") as handle:
                self._map = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
            (size,) = struct.unpack_from("<Q", self._map, 0)
            tensor = json.loads(self._map[8:8 + size]).get("embeddings") or {}
        except (OSError, ValueError, KeyError, struct.error) as exc:
            raise Unavailable(f"embedding model in {directory} is unreadable: {exc}") from exc
        if tensor.get("dtype") != "F32" or len(tensor.get("shape", [])) != 2:
            raise Unavailable("model.safetensors must hold one F32 'embeddings' matrix")
        self._rows, self.dim = tensor["shape"]
        begin, end = tensor["data_offsets"]
        self._offset = 8 + size + begin
        if end - begin != self._rows * self.dim * 4 or 8 + size + end > len(self._map):
            raise Unavailable("model.safetensors is truncated")
        self._floats = (memoryview(self._map)[self._offset:self._offset + (end - begin)].cast("f")
                        if sys.byteorder == "little" else None)
        self._normalize = config.get("normalize", True)
        self.unk_id = self.tokenizer.vocab.get(self.tokenizer.unk)
        self.model_id = f"{name}@{revision[:12]}/1"

    def _row(self, token: int):
        if self._floats is not None:
            return self._floats[token * self.dim:(token + 1) * self.dim]
        return struct.unpack_from(f"<{self.dim}f", self._map, self._offset + token * self.dim * 4)

    def embed(self, text: str) -> list[float]:
        """Mean of the token rows (unknown tokens dropped), normalized as the model's config says."""
        ids = [i for i in self.tokenizer.ids(text) if i != self.unk_id and 0 <= i < self._rows]
        if not ids:
            return _unit([0.0] * self.dim)
        vec = [0.0] * self.dim
        for token in ids:
            for k, x in enumerate(self._row(token)):
                vec[k] += x
        vec = [x / len(ids) for x in vec]
        return _unit(vec) if self._normalize else vec


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def default_embedder():
    """OWM_EMBEDDER=hash forces the fallback; otherwise the installed model, if any."""
    from . import models
    choice = os.environ.get("OWM_EMBEDDER", "")
    if choice == "hash":
        return HashEmbedder()
    name = choice or models.DEFAULT
    directory = models.installed(name)
    if directory is None:
        if choice:
            raise Unavailable(f"embedding model {name} is not installed; run 'owm model fetch {name}'")
        return HashEmbedder()
    return StaticEmbedder(directory, name, models.MODELS[name]["revision"])
