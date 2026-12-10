import os
from pathlib import Path

from ..errors import Unavailable

BACKENDS = ("ladybug", "memory")


def backend_name() -> str:
    name = os.environ.get("OWM_STORE", "ladybug")
    if name not in BACKENDS:
        raise Unavailable(f"unknown OWM_STORE {name!r}; expected one of {BACKENDS}")
    return name


def open_store(name: str, location: Path, dim: int):
    if name == "memory":
        from .memory import MemoryStore
        return MemoryStore(location, dim)
    from .ladybug import LadybugStore
    return LadybugStore(location, dim)
