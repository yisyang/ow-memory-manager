"""Check package identity and version agreement before building or publishing a release."""

import argparse
import ast
from pathlib import Path
import re
import sys
import tomllib

VERSION = re.compile(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)")


def check_version(root: Path, tag: str = "") -> str:
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    if project.get("name") != "ow-memory-manager":
        raise ValueError("The published package name must be ow-memory-manager.")
    version = project.get("version", "")
    if not isinstance(version, str) or not VERSION.fullmatch(version):
        raise ValueError("Releases require a MAJOR.MINOR.PATCH version.")
    module = ast.parse((root / "src/owm/__init__.py").read_text(encoding="utf-8"))
    versions = [ast.literal_eval(node.value) for node in module.body if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets)]
    if versions != [version]:
        raise ValueError(f"pyproject.toml version {version} requires owm.__version__ {version}, found {versions}.")
    if tag and tag != f"v{version}":
        raise ValueError(f"Release tag {tag!r} must be v{version}.")
    return version


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="", help="Optional release tag, e.g. v0.2.3")
    args = parser.parse_args()
    try:
        print(check_version(Path(__file__).resolve().parents[1], args.tag))
    except (OSError, ValueError, SyntaxError, KeyError) as error:
        print(f"Release check: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
