"""Install each built distribution with uv, outside the checkout, and exercise the real `owm` executable.

    python scripts/smoke_dist.py dist --expected-version 0.2.2
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

VENDORED = ("libfts.lbug_extension", "libvector.lbug_extension", "manifest.json")
EVENT = {"contract": 1, "id": "e-smoke-1", "type": "observation", "at": "2026-01-01T00:00:00Z", "project": "smoke",
         "head": None, "subject": {"change": "C-1", "needs": ["N-1"]},
         "data": {"kind": "pitfall", "text": "Tax rounding happens per line before summing.", "about": ["src/tax.py"]}}


def call(owm, env, *args, request=None):
    result = subprocess.run([str(owm), *args], input=None if request is None else json.dumps(request),
                            capture_output=True, text=True, env=env, timeout=120)
    if result.returncode != 0:
        raise SystemExit(f"owm {' '.join(args)} exited {result.returncode}: {result.stdout}{result.stderr}")
    return json.loads(result.stdout)


def check_wheel(path: Path):
    names = zipfile.ZipFile(path).namelist()
    for name in VENDORED:
        if not any(n.startswith("owm/_vendor/ladybug/") and n.endswith(name) for n in names):
            raise SystemExit(f"{path.name} lacks vendored {name}")
    for name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        if not any(n.endswith(f".dist-info/licenses/{name}") for n in names):
            raise SystemExit(f"{path.name} lacks {name}")


def smoke(artifact: Path, version: str):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        env = {**os.environ, "UV_TOOL_DIR": str(tmp / "tools"), "UV_TOOL_BIN_DIR": str(tmp / "bin"),
               "OWM_HOME": str(tmp / "home"), "OWM_NO_BACKGROUND": "1", "OWM_EMBEDDER": "hash"}
        subprocess.run(["uv", "tool", "install", "--quiet", str(artifact)], check=True, env=env, cwd=tmp)
        owm = tmp / "bin" / "owm"
        info = call(owm, env, "ow-memory/1", "handshake", request={"contract": 1})
        if info["version"] != version or info["contract"] != 1 or info["data_leaves_machine"]:
            raise SystemExit(f"unexpected handshake {info}")
        ingest = call(owm, env, "ow-memory/1", "ingest", request={"contract": 1, "project": "smoke", "events": [EVENT]})
        if ingest["accepted"] != 1:
            raise SystemExit(f"unexpected ingest {ingest}")
        found = call(owm, env, "ow-memory/1", "recall", request={"contract": 1, "project": "smoke",
                                                                "files": ["src/tax.py"], "query": "rounding"})
        if [i["text"] for i in found["items"]] != [EVENT["data"]["text"]]:
            raise SystemExit(f"unexpected recall {found}")
        status = call(owm, env, "status", "--project", "smoke")
        if status["store"]["backend"] != "ladybug" or status["store"]["nodes"] < 1:
            raise SystemExit(f"unexpected status {status}")
        forgot = call(owm, env, "ow-memory/1", "forget", request={"contract": 1, "project": "smoke", "all": True})
        if not forgot["forgotten"]:
            raise SystemExit(f"unexpected forget {forgot}")
        models = call(owm, env, "model", "list")["models"]
        if [m["name"] for m in models] != ["potion-base-8M"]:
            raise SystemExit(f"unexpected models {models}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dist", type=Path)
    parser.add_argument("--expected-version", required=True)
    args = parser.parse_args()
    wheels = sorted(args.dist.glob("*.whl"))
    sdists = sorted(args.dist.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise SystemExit(f"expected exactly one wheel and one sdist in {args.dist}")
    check_wheel(wheels[0])
    for artifact in (wheels[0], sdists[0]):
        smoke(artifact.resolve(), args.expected_version)
        print(f"PASS {artifact.name}: uv install, handshake, ingest, recall, status, forget, model list")
    return 0


if __name__ == "__main__":
    sys.exit(main())
