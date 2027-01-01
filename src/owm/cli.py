"""owm command line.

Contract:  owm ow-memory/1 <operation>   (JSON request on stdin, JSON response on stdout)
Admin:     owm status|export|import|rebuild|compact --project ID
Library:   owm library load   (JSON note set on stdin)
Models:    owm model list | owm model fetch [NAME] [--from DIR]   (the only network use)

Exit codes: 0 ok, 2 invalid request, 3 unavailable, 1 any other failure.
"""

import argparse
import json
import sys

from . import CONTRACT, library, models
from .engine import Engine, handshake_info, now
from .errors import RequestError, Unavailable

OPERATIONS = ("handshake", "ingest", "recall", "feedback", "forget", "proposals", "resolve", "export", "import",
              "status", "affected")
MAX_REQUEST = 32 * 1024 * 1024


def _read_request() -> dict:
    raw = sys.stdin.read(MAX_REQUEST + 1)
    if len(raw) > MAX_REQUEST:
        raise RequestError("request too large")
    if not raw.strip():
        return {}
    try:
        req = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RequestError(f"request is not valid JSON: {exc}") from exc
    if not isinstance(req, dict):
        raise RequestError("request must be a JSON object")
    return req


def contract_call(op: str) -> dict:
    if op not in OPERATIONS:
        raise RequestError(f"unknown operation {op!r}")
    req = _read_request()
    if req.get("contract", CONTRACT) != CONTRACT:
        raise RequestError(f"unsupported contract {req.get('contract')!r}; owm speaks {CONTRACT}")
    project = req.get("project")
    if op == "handshake" and not project:
        return handshake_info()
    if not isinstance(project, str):
        raise RequestError("project is required")
    with Engine(project) as engine:
        engine.configure(req)
        if op == "handshake":
            return handshake_info()
        if op == "ingest":
            return engine.ingest(req.get("events"))
        if op == "recall":
            return engine.recall(req)
        if op == "feedback":
            return engine.feedback(req)
        if op == "forget":
            return engine.forget(req)
        if op == "proposals":
            return engine.proposals(req)
        if op == "resolve":
            return engine.resolve(req)
        if op == "export":
            return engine.export()
        if op == "import":
            return engine.import_(req.get("dump") or req)
        if op == "affected":
            return engine.affected(req)
        return engine.status()


def model_call(args) -> dict:
    if args.model_command == "fetch":
        return models.fetch(args.name, args.source)
    return {"models": [{"name": name, "installed": models.installed(name) is not None,
                        "path": str(models.model_dir(name)), "source": spec["source"],
                        "revision": spec["revision"], "license": spec["license"]}
                       for name, spec in models.MODELS.items()]}


def admin_call(args) -> dict:
    if args.command == "model":
        return model_call(args)
    if args.command == "library":
        return library.load(_read_request().get("items"), now())
    wait = getattr(args, "wait", None) or 4.0
    with Engine(args.project, wait=wait) as engine:
        if args.command == "status":
            return engine.status()
        if args.command == "export":
            dump = engine.export()
            if args.out:
                with open(args.out, "w") as fh:
                    json.dump(dump, fh)
                return {"exported": len(dump["events"]), "to": args.out}
            return dump
        if args.command == "import":
            with (open(args.input) if args.input else sys.stdin) as fh:
                return engine.import_(json.load(fh))
        if args.command == "rebuild":
            return engine.rebuild()
        return engine.compact()


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    try:
        if argv and argv[0] == f"ow-memory/{CONTRACT}":
            if len(argv) != 2:
                raise RequestError(f"usage: owm ow-memory/{CONTRACT} <operation>")
            result = contract_call(argv[1])
        elif argv and argv[0].startswith("ow-memory/"):
            raise RequestError(f"unsupported contract {argv[0]}; owm speaks ow-memory/{CONTRACT}")
        else:
            parser = argparse.ArgumentParser(prog="owm", description=__doc__,
                                             formatter_class=argparse.RawDescriptionHelpFormatter)
            sub = parser.add_subparsers(dest="command", required=True)
            for name in ("status", "export", "import", "rebuild", "compact"):
                p = sub.add_parser(name)
                p.add_argument("--project", required=True)
                p.add_argument("--wait", type=float, help="seconds to wait for the project lock")
                if name == "export":
                    p.add_argument("--out")
                if name == "import":
                    p.add_argument("--in", dest="input")
            library_parser = sub.add_parser("library", help="load shared knowledge notes")
            library_parser.add_subparsers(dest="library_command", required=True).add_parser("load")
            model = sub.add_parser("model", help="list or fetch embedding models")
            msub = model.add_subparsers(dest="model_command", required=True)
            msub.add_parser("list")
            fetch = msub.add_parser("fetch", help="download a pinned model and verify its SHA-256 digests")
            fetch.add_argument("name", nargs="?", default=models.DEFAULT)
            fetch.add_argument("--from", dest="source", help="copy the files from a directory instead")
            result = admin_call(parser.parse_args(argv))
    except RequestError as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    except Unavailable as exc:
        print(json.dumps({"error": str(exc)}))
        return 3
    except Exception as exc:   # noqa: BLE001 - the contract reports every other failure as exit 1
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
