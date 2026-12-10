"""Text embeddings. The default is a dependency-free hashed bag of words.

It is a placeholder for a local semantic model: it captures lexical overlap only. Vectors
are tagged with the embedder's model id, and a model change rebuilds the graph store.
"""

import hashlib
import math
import re

TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class HashEmbedder:
    model_id = "hash-bow-256/1"
    dim = 256

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        toks = tokens(text)
        for tok in toks + [a + "_" + b for a, b in zip(toks, toks[1:])]:
            h = hashlib.blake2b(tok.encode(), digest_size=8).digest()
            vec[int.from_bytes(h[:4], "little") % self.dim] += 1.0 if h[4] & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:   # an empty or fully cancelling text still needs a valid unit vector
            vec[0], norm = 1.0, 1.0
        return [x / norm for x in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def default_embedder():
    return HashEmbedder()
