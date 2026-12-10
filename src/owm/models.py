"""Embedding models owm can fetch: pinned by revision and SHA-256, installed under the data root.

Fetching is the only time owm uses the network, and only when asked (`owm model fetch`).
"""

import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

from .errors import RequestError, Unavailable
from .paths import data_root

DEFAULT = "potion-base-8M"
MODELS = {
    "potion-base-8M": {
        "source": "https://huggingface.co/minishlab/potion-base-8M",
        "license": "MIT",
        "revision": "bf8b056651a2c21b8d2565580b8569da283cab23",
        "files": {
            "config.json": "2a6ac0e9aaa356a68a5688070db78fc3a464fefe85d2f06a1905ce3718687553",
            "tokenizer.json": "e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50",
            "model.safetensors": "f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2",
        },
    },
}
MARKER = "verified"


def model_dir(name: str) -> Path:
    if name not in MODELS:
        raise RequestError(f"unknown model {name!r}; known: {', '.join(sorted(MODELS))}")
    override = os.environ.get("OWM_MODEL_DIR")
    return Path(override) / name if override else data_root() / "models" / name


def installed(name: str) -> Path | None:
    """The model's directory once a fetch verified every file, else None."""
    directory = model_dir(name)
    try:
        verified = (directory / MARKER).read_text().strip() == MODELS[name]["revision"]
    except OSError:
        return None
    return directory if verified else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(name: str = DEFAULT, source: Path | None = None) -> dict:
    """Download (or copy from `source`) the pinned files, verify each digest, then install atomically."""
    spec = MODELS.get(name) or {}
    directory = model_dir(name)
    if installed(name):
        return {"model": name, "path": str(directory), "fetched": False}
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{name}.", dir=directory.parent))
    try:
        for filename, expected in spec["files"].items():
            target = staging / filename
            if source is not None:
                shutil.copyfile(Path(source) / filename, target)
            else:
                url = f"{spec['source']}/resolve/{spec['revision']}/{filename}"
                try:
                    with urllib.request.urlopen(url, timeout=60) as response, open(target, "wb") as out:
                        shutil.copyfileobj(response, out)
                except OSError as exc:
                    raise Unavailable(f"could not download {url}: {exc}") from exc
            actual = _sha256(target)
            if actual != expected:
                raise Unavailable(f"{filename} has SHA-256 {actual}, expected {expected}; nothing installed")
        (staging / MARKER).write_text(spec["revision"] + "\n")
        if directory.exists():
            shutil.rmtree(directory)
        os.replace(staging, directory)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return {"model": name, "path": str(directory), "fetched": True, "license": spec["license"],
            "revision": spec["revision"]}
