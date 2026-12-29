"""Verify packaged examples and the local MCP interface without sending model requests."""

import argparse
import json
import os
import sys
from zipfile import ZipFile
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from build_agent_kits import REVIEW, TWINS, WINDOWS, LAUNCHER, VERSION


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(*cmd, stdin=None):
    return subprocess.run(cmd, input=stdin, text=True, check=True, stdout=subprocess.PIPE).stdout


def check_archives(root):
    for name in (TWINS, WINDOWS, REVIEW):
        with ZipFile(root / (name + ".zip")) as archive:
            members = archive.namelist()
            check(len(members) == len(set(members)), "Repeated archive member")
            required = {"LICENSE", "LICENSE-MIT", "README.md", "requirements.txt"}
            if name != REVIEW:
                required.update(
                    {
                        "shared/routes.py",
                        "shared/mcp.py",
                        "indexed/contrast.py",
                        "indexed/new_phases.py",
                        "common/physics.py",
                        "guest/workflow.py",
                        "native/ariadne_xtal/guest.py",
                        "native/ariadne_xtal/quantum.py",
                        "native/ariadne_xtal/weak.py",
                        "native/ariadne_xtal/neighbours.py",
                    }
                )
                required.add("ariadne-twin.cmd" if name == WINDOWS else "ariadne-twin")
                script = archive.read(name + "/shared/protocols.py").decode("utf-8")
                check(f'VERSION = "{VERSION}"' in script, "Kit version mismatch")
            check(all(name + "/" + f in members for f in required), f"Incomplete kit {name}")
            for entry in members:
                path = Path(entry)
                check(path.parts[0] == name and ".." not in path.parts, "Invalid archive member")
                check(
                    not set(path.parts)
                    & {"private", "run", "logs", "node_modules", ".kimi-code", "__pycache__"}
                    and path.suffix not in {".log", ".path", ".jsonl", ".pyc", ".toml"},
                    "Unexpected member " + entry,
                )
                check(archive.read(entry) == (root / entry).read_bytes(), "Archive mismatch " + entry)
            binaries = [m for m in members if m.endswith((".so", ".pyd"))]
            check(
                len(binaries) == 1 and binaries[0].endswith(".pyd" if name == WINDOWS else ".so"),
                "Platform extension mismatch",
            )
        print(name, "archive validated")
    with ZipFile(root / "Ariadne_Kimi_Unattended_macOS_arm64.zip") as package:
        for f in [LAUNCHER, TWINS + ".zip", "Kimi_Guest.txt", "Kimi_Contrast.txt"]:
            check(package.read("Ariadne_Kimi/" + f) == (root / f).read_bytes(), "Launcher archive mismatch")


def integration(root):
    kit = root / (WINDOWS if os.name == "nt" else TWINS)
    tests = Path(__file__).resolve().parents[1] / "agents/tests"
    env = dict(
        os.environ,
        ARIADNE_TEST_KIT=str(kit),
        PYTHONPATH=str(kit / "native"),
        PYTHONUTF8="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", str(tests)], env=env, check=True
    )


def validate(root, tmp):
    review, twin = root / REVIEW, root / TWINS
    for name, changed, before, after in [
        ("cobalt", 2, 0.05149, 0.05093),
        ("zinc-twin", 11, 0.07747, 0.07189),
    ]:
        sample = review / "examples" / name
        result = json.loads(
            run(review / "ariadne-pro", "apply", sample / "case.json", sample / "recorded.json", tmp / name)
        )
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
        data = json.loads(
            run(
                cli,
                "prepare",
                "--hklf",
                mode,
                "--case",
                case,
                "--hkl",
                sample.with_suffix(".hkl"),
                "--meta",
                sample.with_suffix(".json"),
                "--out",
                job,
            )
        )
        split = tuple(data[k] for k in ("work", "selection", "audit"))
        check(split == counts and data["crossings"] == 0, f"{case} invalid split")
        if mode == "5":
            check(data["nobs"] == 11492 and data["n_mixed"] == 3082, "HKLF 5 overlap")
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "survey", "arguments": {"case": case}},
            },
        ]
        lines = run(cli, "mcp", job, stdin="".join(json.dumps(r) + "\n" for r in requests))
        tools, survey = [json.loads(line)["result"] for line in lines.splitlines()]
        check(any(t["name"] == "survey" for t in tools["tools"]), "Missing survey")
        check(not survey.get("isError") and survey["content"], "Survey failed")
        check(
            json.loads(survey["content"][0]["text"]).get("observations" if mode == "4" else "survey"),
            "Missing observations",
        )
        audit = subprocess.run([cli, "audit", job], capture_output=True, text=True)
        check(
            audit.returncode and "Audit is available after finish" in audit.stderr,
            "Expected audit to be locked until submission",
        )
        print(case, split, "MCP survey passed, audit locked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kits", type=Path)
    parser.add_argument(
        "--integration", action="store_true", help="Exercise the packaged CLI, MCP and synthetic solvers."
    )
    args = parser.parse_args()
    root = args.kits.resolve()
    check_archives(root)
    if os.name != "nt":
        os.environ.setdefault("ARIADNE_PRO_PYTHON", sys.executable)
        with TemporaryDirectory(prefix="ariadne kits ") as directory:
            validate(root, Path(directory))
    if args.integration:
        integration(root)
