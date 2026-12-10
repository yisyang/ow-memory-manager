"""Copy Ladybug's vector and fts extensions into the package, pinned by SHA-256.

owm never runs INSTALL at runtime: it loads these files by path, so installs work offline
and no unpinned binary is fetched. Run once per platform when bumping the ladybug pin:

    python scripts/vendor_ladybug_extensions.py [SOURCE_DIR]

SOURCE_DIR defaults to ~/.lbdb/extension/<major.minor>.0/<platform>, which a one-time
`INSTALL vector; INSTALL fts` on a networked machine fills.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import ladybug

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from owm.store.ladybug import EXTENSIONS, platform_key, series  # noqa: E402

source = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    Path.home() / ".lbdb" / "extension" / f"{series()}.0" / platform_key())
target = Path(__file__).resolve().parents[1] / "src" / "owm" / "_vendor" / "ladybug" / series() / platform_key()
target.mkdir(parents=True, exist_ok=True)
manifest = {"ladybug": ladybug.__version__, "files": {}}
for name in EXTENSIONS:
    src = source / name / f"lib{name}.lbug_extension"
    if not src.exists():
        src = source / f"lib{name}.lbug_extension"
    dst = target / src.name
    shutil.copyfile(src, dst)
    manifest["files"][dst.name] = hashlib.sha256(dst.read_bytes()).hexdigest()
(target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(f"vendored {sorted(manifest['files'])} into {target}")
