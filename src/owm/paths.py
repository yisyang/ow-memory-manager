"""Where owm keeps each project's data, and repository-relative path hygiene."""

import os
import posixpath
import re
from pathlib import Path

from .errors import RequestError

PROJECT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def data_root() -> Path:
    if os.environ.get("OWM_HOME"):
        return Path(os.environ["OWM_HOME"])
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "owm"


def project_dir(project: str) -> Path:
    if not isinstance(project, str) or not PROJECT_RE.match(project) or project in (".", ".."):
        raise RequestError(f"invalid project id: {project!r}")
    path = data_root() / project
    path.mkdir(parents=True, exist_ok=True)
    return path


def clean_path(value) -> str:
    """A repository-relative POSIX path, or RequestError. Never absolute, never escaping the root."""
    if not isinstance(value, str) or not value.strip() or len(value) > 512 or "\x00" in value:
        raise RequestError(f"invalid path: {value!r}")
    path = value.strip().replace("\\", "/")
    if path.startswith("/") or re.match(r"^[A-Za-z]:", path):
        raise RequestError(f"path must be repository-relative: {value!r}")
    path = posixpath.normpath(path)
    if path == "." or path == ".." or path.startswith("../"):
        raise RequestError(f"path escapes the repository: {value!r}")
    return path
