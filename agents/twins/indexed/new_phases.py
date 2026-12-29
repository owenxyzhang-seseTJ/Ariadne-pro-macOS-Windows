"""Generate coordinates on demand from anonymous indexed work observations, then refit the mixture."""

from pathlib import Path
import gemmi as g
import numpy as np
from ariadne_xtal.io import write_structure, read_structure
from orbit_seed import normalized_hkl, seed, sgname, label
from physics import dump, inventory, Z
from mixture import read, ROOT, load_mixture
from jointfit import fill_subset, fit_grouped, polish_grouped, summarize
from atomic import Atomic
from flip import Flip
from restart import Restart
from worker import pool
from protocols import external_program
import sys, subprocess, traceback, contextlib, os


def construct_native(key, path, obs, selection):
    (path / "models").mkdir(exist_ok=True)
    os.environ["ACTIVE_LAW"] = "R"
    for name, h in [("work", obs), ("selection", selection)]:
        np.savez(path / (name + ".npz"), h=h.hkl, y=h.intensity, sig=h.sigma)
    order = dict(
        case=key,
        law="single",
        minor=0.0,
        center="",
        ligand="",
        distance=0,
        strategy="dual",
        evidence="Regularized work mixtures.",
    )
    for name in ("order", "decision"):
        dump(path / (name + ".json"), order)
    sg = g.SpaceGroup(read(ROOT / "study" / key / "input.json")["sg"])
    if sg.number == 2:
        Atomic(key, 1.23).seek(36, 8101, 510)
    elif sg.number == 4:
        Flip(key, 1.35).seek(30, 6801, 730)
    else:
        Restart(key, 1.34).build(32, 9501, 400)
    return [(z["tag"], read_structure(path / "models" / (z["tag"] + ".json"))) for z in pool(path)[:3]]


def shelxt_input(path, r, h):
    a = r.meta
    sg = r.sg
    inv = sg.is_centrosymmetric()
    sym = [
        op.triplet()
        for op in sg.operations().sym_ops
        if (not inv or op.det_rot() > 0) and op.triplet() != "x,y,z"
    ]
    lat = ("PIRFABC".index(sg.centring_type()) + 1) * (1 if inv else -1)
    names = list(a["counts"])
    lines = [
        "TITL Anonymous working measurements",
        "CELL " + " ".join(map(str, [a["wavelength"], *a["cell"]])),
        "ZERR %d .001 .001 .001 .01 .01 .01" % a["Z"],
        "LATT " + str(lat),
        *["SYMM " + v for v in sym],
        "SFAC " + " ".join(names),
        "UNIT " + " ".join(str(a["counts"][e]) for e in names),
        "HKLF 4",
        "END",
    ]
    (path / "x.ins").write_text("\n".join(lines) + "\n")
    v = h.intensity
    u = h.sigma
    f = min(1.0, 8900 / max(abs(v).max(), u.max()), 900 / max(1.0, -v.min()))
    data = (
        "".join(
            f"{i:4d}{j:4d}{l:4d}{vv:8.3f}{max(0.001, ss):8.3f}\n"
            for (i, j, l), vv, ss in zip(h.hkl, v * f, u * f)
        )
        + "   0   0   0    0.00    0.00\n"
    )
    if not all(len(t) == 28 for t in data.splitlines()):
        raise ValueError("Index or intensity exceeds the HKL field width.")
    (path / "x.hkl").write_text(data)


def construct_external(branch, path, r, h, info):
    exe = external_program()
    if not exe:
        raise RuntimeError("Provide a local SHELXT executable on PATH.")
    # Previous interrupted attempts remain available for local diagnostics.
    import tempfile

    path = Path(tempfile.mkdtemp(prefix="phase-", dir=path))
    shelxt_input(path, r, h)
    flags = ["x", "-t1", "-s" + sgname(r.sg).replace("/", "_")]
    if branch == "H":
        flags += ["-q1", "-v24", "-m250", "-e0.72"]
    if branch == "T":
        flags += ["-v24", "-m220", "-i2"]
    info["flags"] = flags
    with open(path / "phasing.log", "w") as log:
        out = subprocess.run([exe, *flags], cwd=path, stdout=log, stderr=subprocess.STDOUT, timeout=900)
    info["phasing_returncode"] = out.returncode
    if out.returncode:
        raise RuntimeError("SHELXT returned an error.")
    seq = []
    used = set()
    for f in sorted(path.glob("x_*.res")):
        if label(f) != sgname(r.sg):
            continue
        for kind in ["all", "clean", "core"]:
            if kind == "core" and max(map(Z, r.meta["counts"])) < 11:
                continue
            trial = seed(f, r, kind)
            if not trial:
                continue
            sign = tuple((t.element, *np.round(t.frac, 4)) for t in trial.atoms)
            if sign not in used:
                seq.append((f.stem + "_" + kind, trial))
                used.add(sign)
    return seq


def do(key, branch):
    from protocols import settings

    if branch not in list(settings(ROOT)[1]):
        raise ValueError("Unconfigured phase intervention.")
    target = ROOT / "products" / key / branch
    if (target / "complete.json").exists():
        return
    target.mkdir(parents=True, exist_ok=True)
    path = ROOT / "run" / key / branch
    path.mkdir(exist_ok=True, parents=True)
    meta, r, s = load_mixture(key)
    if meta["id"] != key:
        raise ValueError("Inconsistent case identifier.")
    a = r.initial()
    mode = {"R": "nnls", "S": "full", "H": "nnls", "U": "clean", "T": "plain"}[branch]
    v = dict(
        case=key,
        arm=branch,
        engine="AriadneXL" if branch == "R" else "SHELXT + AriadneXL",
        proxy=mode,
        input_count=0,
        exit=0,
        errors=[],
        candidates=[],
        unavailable=False,
        raw_count=0,
    )
    with (
        open(target / "kernel.log", "a") as log,
        contextlib.redirect_stdout(log),
        contextlib.redirect_stderr(log),
    ):
        try:
            h = normalized_hkl(r, a, mode)
            v["input_count"] = len(h) if h is not None else 0
            if h is None or (
                branch == "U" and len(h) < max(60, 2 * sum(meta["counts"].values()) / len(r.sg.operations()))
            ):
                v["unavailable"] = True
                raw = []
            elif branch == "R":
                raw = construct_native(key, path, h, s.proxy("full", a))
            else:
                raw = construct_external(branch, path, r, h, v)
            v["raw_count"] = len(raw)
            for tag, m in raw:
                try:
                    b = a.copy()
                    if inventory(m) != meta["counts"]:
                        m, b = fit_grouped(m, r, b, steps=8, mode="grow", warm=True)
                        m, b = fill_subset(m, r, b, meta["counts"])
                    if inventory(m) != meta["counts"]:
                        continue
                    m, b = polish_grouped(m, r, s, b, repeat=2)
                    z = summarize(m, r, s, b)
                    uid = "C" + str(1 + len(v["candidates"]))
                    write_structure(m, target / (uid + ".json"))
                    v["candidates"].append(dict(id=uid, tag=tag, **z))
                    if (
                        z["work"] < 0.108
                        and not z["U_bounds"]
                        and not z["U_high"]
                        and not z["isolated_CN"]
                        and z["shortest_A"] > 1.10
                    ):
                        break
                except Exception as exc:
                    v["errors"].append(type(exc).__name__ + " " + str(exc)[:180])
                    traceback.print_exc()
        except Exception as exc:
            traceback.print_exc()
            v["exit"] = 1
            v["errors"].append(type(exc).__name__ + " " + str(exc)[:180])
    v["candidates"].sort(key=lambda c: c["sel"])
    v["count"] = len(v["candidates"])
    v["candidates"] = v["candidates"][:3]
    tmp = target / "complete.part"
    dump(tmp, v)
    tmp.replace(target / "complete.json")


if __name__ == "__main__":
    do(*sys.argv[1:])
