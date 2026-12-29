"""One stdio connection, one frozen case, only schema-checked crystal operations."""

import contextlib
import datetime
import json
import math
import re
import sys
from pathlib import Path

from guard import exclusive
from protocols import VERSION

ROOT = Path(__file__).resolve().parents[1]


def validate(obj, spec, label="arguments"):
    """Enforce the small JSON Schema subset used by the two tool libraries."""
    kind = spec["type"]
    allowed = {"array": list, "object": dict, "string": str, "integer": int, "number": (int, float)}
    if type(obj) is bool or not isinstance(obj, allowed[kind]):
        raise ValueError(f"Expected {kind} for {label}.")
    if "enum" in spec and obj not in spec["enum"]:
        raise ValueError(f"Invalid {label}. Choose a listed value for this case.")
    if kind == "object":
        fields = spec["properties"]
        if set(obj) - fields.keys() or set(spec["required"]) - obj.keys():
            raise ValueError(f"Expected {label} fields: {', '.join(fields)}.")
        for key, value in obj.items():
            validate(value, fields[key], key)
    elif kind == "array":
        if not spec.get("minItems", 0) <= len(obj) <= spec.get("maxItems", 512):
            raise ValueError(f"Invalid number of entries for {label}.")
        for item in obj:
            validate(item, spec["items"], label)
    elif kind == "string":
        if len(obj) > spec.get("maxLength", 1024) or (label == "evidence" and not obj.strip()):
            raise ValueError(f"Invalid text for {label}.")
    elif (
        not math.isfinite(obj) or obj < spec.get("minimum", -math.inf) or obj > spec.get("maximum", math.inf)
    ):
        raise ValueError(f"Out of range: {label}.")


class Server:
    def __init__(self, case, manifest):
        if manifest.get("stage") == "guest":
            from workflow import Controller as Session, interface as defs
        elif (ROOT / "seed.json").exists():
            from second import Session, defs
        elif manifest.get("hklf") == 5:
            from branches import Controller as Session, interface as defs
        else:
            from controller import Controller as Session, interface as defs
        self.session = Session(case)
        self.tools = {spec["name"]: spec for spec in defs(case)}
        self.log = ROOT / "run" / case / "calls.jsonl"

    def call(self, name, args):
        error = False
        valid = False
        try:
            if not isinstance(name, str) or name not in self.tools:
                raise ValueError("Unknown tool.")
            validate(args, self.tools[name]["inputSchema"])
            valid = True
            if self.session.lock.is_file():
                raise ValueError("Final decision already frozen. Use the local audit command.")
            with contextlib.redirect_stdout(sys.stderr):
                result = self.session.do(name, args)
            self.session.save()
            payload = json.dumps(result, allow_nan=False)
        except Exception as ex:
            error = True
            # Never disclose local paths or a traceback to the external model.
            message = (
                str(ex)[:400]
                if isinstance(ex, ValueError) and str(ROOT) not in str(ex)
                else type(ex).__name__
            )
            result = {"error": message}
            payload = json.dumps(result)
        if valid:
            record = dict(
                utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                stage="live",
                name=name,
                arguments=args,
                result=result,
                isError=error,
            )
            with self.log.open("a", encoding="utf-8") as f:
                print(json.dumps(record, allow_nan=False), file=f)
        return dict(content=[dict(type="text", text=payload)], isError=error)

    def rpc(self, method, params):
        if method == "initialize":
            return dict(
                protocolVersion=params.get("protocolVersion", "2024-11-05"),
                capabilities={"tools": {"listChanged": False}},
                serverInfo={"name": "ariadne-twins", "version": VERSION},
            )
        if method == "tools/list":
            return {"tools": list(self.tools.values())}
        if method == "tools/call":
            return self.call(params.get("name"), params.get("arguments", {}))
        if method == "resources/list":
            return {"resources": []}
        if method == "prompts/list":
            return {"prompts": []}
        if method == "ping":
            return {}
        raise LookupError("Unknown method")

    def serve(self):
        for line in sys.stdin:
            response = {"jsonrpc": "2.0", "id": None}
            try:
                query = json.loads(line)
                if not isinstance(query, dict) or not isinstance(query.get("method"), str):
                    raise ValueError("Invalid request")
                if "id" not in query:
                    continue
                response["id"] = query["id"]
                response["result"] = self.rpc(query["method"], query.get("params") or {})
            except json.JSONDecodeError:
                response["error"] = {"code": -32700, "message": "Parse error"}
            except LookupError:
                response["error"] = {"code": -32601, "message": "Unknown method"}
            except (ValueError, TypeError, AttributeError):
                response["error"] = {"code": -32600, "message": "Invalid request"}
            print(json.dumps(response, allow_nan=False), flush=True)


def main():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    case = manifest["case"]
    if not re.fullmatch(r"B[0-9]{2}", case) or sys.argv[1:] != ["live", case]:
        raise SystemExit("Supply the prepared case only.")
    with exclusive(ROOT / "run" / f"mcp_{case}.guard"):
        Server(case, manifest).serve()


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        sys.exit(str(exc))
