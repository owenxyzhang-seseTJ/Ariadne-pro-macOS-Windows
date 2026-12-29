"""Offline end-to-end checks against the same CLI entry points used by Kimi Code."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from ariadne_xtal.io import write_reflections, write_structure

KIT = Path(os.environ.get("ARIADNE_TEST_KIT", Path(__file__).resolve().parents[1] / "twins"))
SAMPLE = KIT / "example"
sys.path.insert(0, str(KIT))
from demo import write_contrast, guest_dataset


def run(*args, requests=None, fail=False, extra=None):
    lines = None if requests is None else "".join(json.dumps(item) + "\n" for item in requests)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", ARIADNE_PRO_PYTHON=sys.executable)
    env.update(extra or {})
    if "ARIADNE_TEST_KIT" in env:
        command = [KIT / ("ariadne-twin.cmd" if os.name == "nt" else "ariadne-twin")]
    else:
        command = [sys.executable, KIT / "cli.py"]
    p = subprocess.run(
        [*command, *args], text=True, encoding="utf-8", input=lines, capture_output=True, env=env, timeout=300
    )
    if fail:
        assert p.returncode != 0, p.stdout
        return p.stderr
    assert p.returncode == 0, p.stderr
    return p.stdout


def tools(job, *calls, case="B01"):
    requests = [dict(jsonrpc="2.0", id=1, method="tools/list")]
    for i, (name, kwargs) in enumerate(calls, 2):
        args = {"case": case, **kwargs}
        requests.append(
            dict(jsonrpc="2.0", id=i, method="tools/call", params=dict(name=name, arguments=args))
        )
    lines = run("mcp", job, requests=requests).splitlines()
    assert len(lines) == len(requests)
    first, *results = [json.loads(line)["result"] for line in lines]
    values = [json.loads(value["content"][0]["text"]) for value in results]
    assert all(value["isError"] == ("error" in body) for value, body in zip(results, values))
    return {v["name"]: v for v in first["tools"]}, values


def prepare(job, name="overlap", *extra):
    return json.loads(
        run(
            "prepare",
            "--hkl",
            SAMPLE / (name + ".hkl"),
            "--meta",
            SAMPLE / (name + ".json"),
            "--out",
            job,
            *extra,
        )
    )


@pytest.mark.parametrize("example,counts", [("sample", (7764, 1553, 1038)), ("overlap", (8619, 1724, 1149))])
def test_public_partitions_and_mcp_gate(tmp_path, example, counts):
    job = tmp_path / "case with spaces"
    data = prepare(job, example)
    assert tuple(data[k] for k in ("work", "selection", "audit")) == counts
    assert data["crossings"] == 0
    if example == "overlap":
        assert data["n_mixed"] == 3082
    assert "after finish" in run("audit", job, fail=True)
    schema, results = tools(
        job,
        ("survey", {"case": "B02"}),
        ("survey", {"path": "private/audit.npz"}),
        ("audit", {}),
        ("survey", {}),
    )
    assert "audit" not in schema
    assert all("error" in value for value in results[:3])
    assert "error" not in results[-1]
    assert "audit" not in json.dumps(results[-1]).lower()
    assert len((job / "run/B01/calls.jsonl").read_text().splitlines()) == 1
    assert "new experiment" in run("prepare", "--out", job, fail=True)


def test_prepare_rejects_malformed_input_without_partial_job(tmp_path):
    out = tmp_path / "bad"
    hkl = tmp_path / "bad.hkl"
    hkl.write_text("   2   4   0  214.10    1.12   2 extra\n")
    assert "row 1" in run("prepare", "--out", out, "--meta", SAMPLE / "overlap.json", "--hkl", hkl, fail=True)
    assert not out.exists()
    hkl.write_text("2 4 0 214.10 1.12 -1\n0 0 0\n")
    assert "incomplete_group" in run(
        "prepare", "--out", out, "--meta", SAMPLE / "overlap.json", "--hkl", hkl, fail=True
    )
    assert not out.exists()


def test_independent_plans_and_controlled_search(tmp_path):
    job = tmp_path / "original"
    prepare(job)
    tools(job, ("survey", {}))
    for protocol, first, arms in [("expanded", "F", "AIDPJF"), ("complementary", "R", "R")]:
        fresh = tmp_path / protocol
        data = json.loads(run("replan", job, "--protocol", protocol, "--out", fresh))
        assert data["branches"] == arms and data["first"] == first
        assert not (fresh / "run/B01/state.json").exists()
        for filename in ["study/B01/measured.npz", "private/audit.npz"]:
            assert (job / filename).read_bytes() == (fresh / filename).read_bytes()
        schema, answers = tools(
            fresh,
            ("survey", {}),
            ("solve", dict(branch="A", evidence="Check the first branch.")),
            ("finish", dict(candidate="NONE", status="unresolved", evidence="No search yet.")),
        )
        assert "".join(schema["solve"]["inputSchema"]["properties"]["branch"]["enum"]) == arms
        assert answers[0]["remaining"]["solve"] == len(arms)
        assert "error" in answers[1] and "error" in answers[2]
        assert not (fresh / "run/B01/lock.json").exists()
    assert "P -1" in run("replan", job, "--protocol", "contrast", "--out", tmp_path / "bad", fail=True)
    assert "contrast" in run("replan", job, "--starts", "1", "--out", tmp_path / "bad", fail=True)


def test_interrupted_numerical_search_remains_open_and_retryable(tmp_path):
    job = tmp_path / "interrupted"
    prepare(job, "overlap", "--protocol", "complementary")
    result = job / "products/B01/R/complete.json"
    result.parent.mkdir(parents=True, exist_ok=True)
    solve = ("solve", dict(branch="R", evidence="Evaluate the native phase search."))
    finish = ("finish", dict(candidate="NONE", status="unresolved", evidence="No candidate available."))
    result.write_text(json.dumps(dict(case="B01", arm="R", exit=1)))
    _, attempts = tools(job, ("survey", {}), solve, finish)
    assert "retried" in attempts[1]["error"] and "Complete" in attempts[2]["error"]
    assert result.with_name("incomplete.json").is_file()
    assert json.loads(run("status", job))["status"] == "open"
    result.write_text(json.dumps(dict(case="B01", arm="R", exit=0, candidates=[], unavailable=False)))
    _, retried = tools(job, ("survey", {}), solve, finish)
    assert retried[1]["action"] == "R" and retried[2]["status"] == "unresolved"
    state = json.loads((job / "run/B01/state.json").read_text())
    assert state["search_attempts"] == ["R"] and len(state["search"]) == 1


def test_synthetic_contrast_and_locked_review(tmp_path):
    folder = tmp_path / "input"
    write_contrast(folder)
    job = tmp_path / "twin"
    data = json.loads(
        run(
            "prepare",
            "--hkl",
            folder / "twin.hkl",
            "--meta",
            folder / "twin.json",
            "--protocol",
            "contrast",
            "--out",
            job,
            "--starts",
            "48",
            "--workers",
            "2",
        )
    )
    assert data["contrast"]["cycles"] == dict(D=288, E=420, G=196)
    assert data["parse"]["zero_terminator"] == 1
    finish = (
        "finish",
        dict(candidate="M01", status="candidate", evidence="Inspected a synthetic numerical candidate."),
    )
    schema, result = tools(
        job,
        ("survey", {}),
        ("solve", dict(branch="D", evidence="Test a measured mixture.")),
        finish,
        ("inspect", dict(candidate="M01", view="all")),
        finish,
        ("survey", {}),
    )
    assert "error" not in result[1], result[1]
    assert result[1]["diagnostics"]["initial_seeds"] == [0, 47]
    assert "error" in result[2] and "error" in result[-1]
    assert result[3]["I_gt_3sigma"]["work_count"] > 0
    assert result[4]["status"] == "candidate"
    assert "frozen" in run("mcp", job, fail=True)
    audit = json.loads(run("audit", job))
    assert sorted(audit["domain_fractions"]) == pytest.approx([0.45, 0.55], abs=0.002)
    assert audit["audit_R1"] < 0.003
    review = tmp_path / "independent"
    run("review", job, "--out", review)
    schema, r = tools(
        review,
        ("survey", {}),
        ("inspect", dict(candidate="M01", view="all")),
        ("finish", dict(candidate="M01", status="unresolved", evidence="Independent review.")),
    )
    assert "solve" not in schema and "connectivity" in schema
    assert r[-1]["status"] == "unresolved"
    current = json.loads((job / "run/B01/final.json").read_text())
    current["atoms"][0]["frac"][0] += 0.02
    (job / "run/B01/final.json").write_text(json.dumps(current))
    assert "changed" in run("audit", job, fail=True)


def test_blind_guest_controller_and_audit(tmp_path):
    host, obs, config, pose = guest_dataset()
    write_structure(host, tmp_path / "host.json")
    write_reflections(obs, tmp_path / "obs.json")
    (tmp_path / "config.json").write_text(json.dumps(config))
    job = tmp_path / "guest"
    run(
        "prepare-guest",
        "--host",
        tmp_path / "host.json",
        "--observations",
        tmp_path / "obs.json",
        "--config",
        tmp_path / "config.json",
        "--out",
        job,
    )
    assert "pose" not in json.loads((job / "study/B01/input.json").read_text())
    orientation = ("orientation", dict(method="robust", site=1, scattering="iam", u_iso=0.13))
    _, r = tools(
        job,
        ("survey", {}),
        orientation,
        ("locate", dict(method="robust")),
        orientation,
    )
    assert "error" in r[1]
    centre = r[2]["candidates"][0]["pose"]["centre"]
    assert np.allclose(centre, pose["centre"], atol=0.005)
    assert "audit" not in json.dumps(r[3])
    finish = (
        "finish",
        dict(conclusion="axis_only", trial="G1", evidence="The fit supports a shared centre."),
    )
    state = job / "run/B01/state.json"
    saved = state.read_text()
    bad = json.loads(saved)
    assert bad["searched"]["robust"]["candidates"][0]["converged"]
    bad["searched"]["robust"]["candidates"][0]["converged"] = False
    state.write_text(json.dumps(bad))
    _, rejected = tools(job, finish)
    assert "converged" in rejected[0]["error"] and not (job / "run/B01/lock.json").exists()
    state.write_text(saved)
    _, accepted = tools(job, finish)
    assert accepted[0]["conclusion"] == "axis_only"
    audit = json.loads(run("audit", job))
    assert audit["parameters"]["occupancy"] == pytest.approx(0.57, abs=0.001)
    assert audit["parameters"]["host_A"] == pytest.approx(0.42, abs=0.001)
    assert audit["parameters"]["twin_fraction"] == pytest.approx(0.31, abs=0.001)
    assert audit["audit_R1"] < 1.0e-5
    assert (job / "run/B01/final.cif").is_file()


def test_packaged_demo_commands(tmp_path):
    demo = tmp_path / "demo"
    assert json.loads(run("demo", "--out", demo))["synthetic"]
    assert "new demo" in run("demo", "--out", demo, fail=True)
    values = json.loads(run("neighbours", demo / "cards.json", demo / "candidates.csv"))
    assert values["ranking"] == {"query1": [1, 2]}
    out = tmp_path / "known"
    result = json.loads(
        run("guest", demo / "host.json", demo / "observations.json", demo / "fixed_pose.json", "--out", out)
    )
    assert result["audit"]["R1"] < 1.0e-6
    assert (out / "model.cif").is_file()
