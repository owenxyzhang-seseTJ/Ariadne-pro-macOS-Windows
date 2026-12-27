"""Verify packaged examples and the local MCP interface without sending model requests."""
import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from build_agent_kits import REVIEW, TWINS


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(*cmd, stdin=None):
    return subprocess.run(cmd, input=stdin, text=True, check=True, stdout=subprocess.PIPE).stdout


def validate(root, tmp):
    review, twin = root / REVIEW, root / TWINS
    for name, changed, before, after in [
        ("cobalt", 2, .05149, .05093), ("zinc-twin", 11, .07747, .07189),
    ]:
        sample = review / "examples" / name
        result = json.loads(run(review / "ariadne-pro", "apply", sample / "case.json",
                                sample / "recorded.json", tmp / name))
        check(result["decision"] == "accepted" and result["changed_sites"] == changed, name)
        for key, expected in [("R1_before", before), ("R1_final", after)]:
            check(abs(result["reserved"][key] - expected) < 5.1e-6, f"{name} {key}")
        print(name, result["reserved"])

    cli = twin / "ariadne-twin"
    for mode, case, name, counts in [
        ("4", "B01", "sample", (7764, 1553, 1038)),
        ("5", "B03", "overlap", (8619, 1724, 1149)),
    ]:
        job, sample = tmp / case, twin / "example" / name
        data = json.loads(run(cli, "prepare", "--hklf", mode, "--case", case,
                              "--hkl", sample.with_suffix(".hkl"), "--meta",
                              sample.with_suffix(".json"), "--out", job))
        split = tuple(data[k] for k in ("work", "selection", "audit"))
        check(split == counts and data["crossings"] == 0, f"{case} invalid split")
        if mode == "5":
            check(data["nobs"] == 11492 and data["n_mixed"] == 3082, "HKLF 5 overlap")
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "survey", "arguments": {"case": case}}},
        ]
        lines = run(cli, "mcp", job, stdin="".join(json.dumps(r) + "\n" for r in requests))
        tools, survey = [json.loads(line)["result"] for line in lines.splitlines()]
        check(any(t["name"] == "survey" for t in tools["tools"]), "Missing survey")
        check(not survey.get("isError") and survey["content"], "Survey failed")
        check(json.loads(survey["content"][0]["text"]).get(
            "observations" if mode == "4" else "survey"), "Missing observations")
        audit = subprocess.run([cli, "audit", job], capture_output=True, text=True)
        check(audit.returncode and "Audit is available after finish" in audit.stderr,
              "Expected audit to be locked until submission")
        print(case, split, "MCP survey passed, audit locked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kits", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="ariadne kits ") as directory:
        validate(args.kits.resolve(), Path(directory))
