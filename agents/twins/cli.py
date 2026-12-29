"""Create a private experiment per invocation and expose only case-bound tools."""

from pathlib import Path
from collections import Counter
import argparse, os, sys, shutil, re, subprocess, json, tempfile, platform
import numpy as np, gemmi as g
from ariadne_xtal import Cell, Reflections
from ariadne_xtal.autonomy import evidence_partition
from shared.protocols import PROTOCOLS, configure, VERSION
from shared.guard import exclusive
from shared.routes import ROUTES, EFFORTS, available, read_config, select

ROOT = Path(__file__).resolve().parent


def store(p, obj):
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=True, allow_nan=False) + "\n")


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def identifier(s):
    if not re.fullmatch("B[0-9]{2}", s):
        raise ValueError("The identifier must have the form B01.")
    return s


def from_cif(path, block=None):
    cf = g.cif.read_file(str(path))
    if not block and len(cf) != 1:
        raise ValueError("Multiple data blocks. Choose one with --block.")
    b = cf[block] if block else cf.sole_block()

    def number(n):
        return float(g.cif.as_number(b.find_value(n) or "?"))

    def string(n):
        return g.cif.as_string(b.find_value(n) or "''")

    a = dict(
        cell=[
            number("_cell_" + v)
            for v in ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")
        ],
        sg=string("_space_group_name_H-M_alt") or string("_symmetry_space_group_name_H-M"),
        formula=string("_chemical_formula_sum"),
        Z=number("_cell_formula_units_Z"),
        wavelength=number("_diffrn_radiation_wavelength"),
    )
    data = string("_shelx_hkl_file")
    if not data:
        raise ValueError(
            "Embedded HKLF 4 or 5 observations not found. Supply measured HKL and a metadata JSON."
        )
    # Read the file convention and the index basis. Never use site, twin or BASF fields.
    line = re.search(r"(?im)^\s*HKLF[ \t]+([^\n\r]+)", string("_shelx_res_file"))
    if line:
        items = line[1].split()
        a["hklf"] = int(float(items[0]))
        if a["hklf"] not in (4, 5) or (len(items) > 1 and float(items[1]) != 1.0):
            raise ValueError("Require HKLF 4 or 5 with unit input scale.")
        if 2 < len(items) < 11:
            raise ValueError("Incomplete HKLF basis matrix.")
        if len(items) >= 11:
            a["basis"] = np.array(items[2:11], float).reshape(3, 3).tolist()
    return a, data


def read_data(src):
    out = []
    for linenum, line in enumerate(src.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith(("!", "#")):
            continue
        try:
            if len(line) < 28:
                raise ValueError
            h, k, l = (int(line[i : i + 4]) for i in (0, 4, 8))
            val, esd = float(line[12:20]), float(line[20:28])
        except ValueError:
            fields = line.split()
            try:
                h, k, l = map(int, fields[:3])
                val, esd = map(float, fields[3:5])
            except ValueError:
                raise ValueError("Cannot read reflection row " + str(linenum))
        if not any((h, k, l)):
            break
        if not (np.isfinite(val) and np.isfinite(esd)):
            raise ValueError("Non-finite intensity or uncertainty in row " + str(linenum))
        if esd > 0:
            out.append((h, k, l, val, esd))
    if not out:
        raise ValueError("No observations with positive standard uncertainties.")
    return np.array(out)


def formula_counts(a):
    counts = Counter()
    if "counts" in a:
        for key, v in a["counts"].items():
            if key not in ("H", "D"):
                if not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0 or int(v) != v:
                    raise ValueError("Integer counts are required.")
                counts[key] += int(v)
    else:
        f = re.sub(r"\s+", "", a["formula"])
        parts = re.findall("([A-Z][a-z]?)([.0-9]*)", f)
        if not parts or "".join(e + n for e, n in parts) != f:
            raise ValueError("Supply an explicit flat sum formula or whole-cell non-H counts.")
        for e, v in parts:
            if e in ["H", "D"]:
                continue
            n = a["Z"] * float(v or 1)
            if abs(round(n) - n) > 1.0e-5 or n <= 0:
                raise ValueError("Fractional cell content. Supply integral cell counts.")
            counts[e] += round(n)
    if not counts or any(not g.Element(x).atomic_number or g.Element(x).name != x for x in counts):
        raise ValueError("Invalid element inventory.")
    return dict(counts)


def ingest(a, raw, k, d):
    if not all(np.isfinite(v) and v > 0 for v in list(a["cell"]) + [a["wavelength"], a["Z"]]):
        raise ValueError("Please provide positive cell, wavelength and Z.")
    c = Cell(*a["cell"])
    gc = g.UnitCell(*a["cell"])
    sg = g.SpaceGroup(a["sg"])
    if not np.isfinite(gc.volume) or gc.volume <= 0:
        raise ValueError("Cell volume must be positive.")
    if (
        not isinstance(a["formula"], str)
        or not a["formula"]
        or not re.fullmatch(r"[A-Za-z0-9. ]+", a["formula"])
    ):
        raise ValueError("Supply an explicit sum formula.")
    counts = formula_counts(a)
    rot = [np.array(o.rot) // o.DEN for o in sg.operations()]
    rt = np.unique(np.array(rot + [-r for r in rot]), axis=0)
    laws = []
    G = c.reciprocal.T @ c.reciprocal

    def canon(h):
        b = h @ rt
        return b[(b @ np.array([1000000, 1000, 1])).argmin(0), np.arange(len(h))]

    for op in g.find_twin_laws(gc, sg, 1.5, True):
        T = np.array([op.apply_to_hkl(list(x)) for x in np.eye(3, dtype=int)]).T
        if not any(np.array_equal(T @ T, r.T) for r in rt):
            continue
        if any(np.array_equal(T, r.T @ np.array(t["T"])) for t in laws for r in rt):
            continue
        if not all(any(np.array_equal(T @ u.T, r.T @ T) for r in rt) for u in rt):
            raise ValueError(
                "A trial operation does not preserve Laue equivalence. Retain unmerged data for a subgroup analysis."
            )
        laws.append(
            dict(
                id="L" + str(len(laws) + 1),
                T=T.tolist(),
                metric_error=float(abs(T.T @ G @ T - G).max() / abs(G).max()),
            )
        )
    if not laws:
        raise ValueError("No non-Laue integral two-domain law at 1.5 degrees in the supplied setting.")
    if len(laws) > 3:
        raise ValueError(
            "More than three independent twin laws. A manual law survey is required for this interface."
        )
    obs = read_data(raw)
    B = np.array(a.get("basis", np.eye(3)), float)
    if B.shape != (3, 3) or not np.array_equal(B, np.rint(B)) or abs(round(np.linalg.det(B))) != 1:
        raise ValueError("Basis must be an integral unimodular 3 by 3 matrix.")
    h = obs[:, :3].astype(int) @ B.astype(int).T
    H, iv = np.unique(canon(h), axis=0, return_inverse=True)
    iv = iv.ravel()
    w = 1 / obs[:, 4] ** 2
    sumw = np.bincount(iv, w)
    y = np.bincount(iv, w * obs[:, 3]) / sumw
    s = sumw**-0.5
    ev = evidence_partition(
        Reflections(H, y, s),
        rotations=rot + [np.array(t["T"]).T for t in laws],
        seed=1729,
        close_rotations=True,
    )
    role = ev["roles"]
    kept = role != "audit"
    if not all((role == t).any() for t in ("work", "selection", "audit")):
        raise ValueError("Need enough independent orbits for three splits.")
    lookup = {tuple(p): v for p, v in zip(H, role)}
    for law in laws:
        for name, u in zip(role, canon(H @ np.array(law["T"]).T)):
            if tuple(u) in lookup and lookup[tuple(u)] != name:
                raise ValueError("Twin partners cannot cross partitions.")
    meta = dict(
        id=k,
        cell=a["cell"],
        sg=sg.xhm(),
        formula=a["formula"],
        Z=a["Z"],
        counts=counts,
        wavelength=a["wavelength"],
        laws=laws,
        n_work=int(sum(role == "work")),
        n_selection=int(sum(role == "selection")),
    )
    s0 = d / "study" / k
    s0.mkdir(parents=True)
    store(s0 / "input.json", meta)
    for use, t in [(kept, s0 / "measured.npz"), (~kept, d / "private" / "audit.npz")]:
        args = dict(h=H[use], y=y[use], sig=s[use], group=ev["component_ids"][use])
        if t.name == "measured.npz":
            args["work"] = role[use] == "work"
        np.savez_compressed(t, **args)
    obj = dict(
        case=k,
        input_rows=len(h),
        negative_raw=int(sum(obs[:, 3] < 0)),
        unique=len(H),
        work=meta["n_work"],
        selection=meta["n_selection"],
        audit=int((~kept).sum()),
        law_count=len(laws),
        split_seed=1729,
        crossings=0,
    )
    store(d / "manifest.json", obj)
    return obj


def templates(job, manifest):
    indexed = manifest.get("hklf") == 5
    dest = job / "code"
    library = "guest" if manifest.get("stage") == "guest" else ("indexed" if indexed else "code")
    shutil.copytree(ROOT / library, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for folder in ["shared"] if library == "guest" else ["common", "shared"]:
        for src in (ROOT / folder).glob("*.py"):
            if (dest / src.name).exists():
                raise ValueError("Conflicting job template " + src.name)
            shutil.copyfile(src, dest / src.name)
    prompt = manifest.get("protocol", "standard")
    if manifest.get("stage") == "review":
        prompt = "review_prompt"
    elif prompt == "complementary" and not manifest.get("external"):
        prompt = "native"
    if prompt not in ("standard", "guest"):
        shutil.copyfile(dest / (prompt + ".txt"), dest / "live.txt")


def freeze(job, info, args):
    info.update(
        configure(
            job,
            info,
            args.protocol,
            starts=args.starts,
            iterations=args.iterations,
            workers=args.workers,
            external=args.external,
        )
    )
    info["stage"] = "solve"
    store(job / "manifest.json", info)
    templates(job, info)


def create_guest(d, args):
    from guest.workflow import prepare

    if d.exists():
        raise ValueError("Use a new job directory.")
    d.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=d.parent) as tmp:
        q = Path(tmp) / "work"
        q.mkdir(mode=0o700)
        for part in ("run", "logs", "private"):
            (q / part).mkdir()
        info = prepare(q, args)
        info["kit_version"] = VERSION
        store(q / "manifest.json", info)
        templates(q, info)
        q.rename(d)
    print(json.dumps(info))


def create(d, a):
    if d.exists():
        raise FileExistsError("Use a new experiment path. Original preserved.")
    if a.cif:
        if a.hkl or a.meta:
            raise ValueError("Use either CIF or HKL with metadata.")
        meta, raw = from_cif(a.cif, a.block)
    else:
        if not a.hkl or not a.meta:
            raise ValueError("Provide --hkl and --meta.")
        meta, raw = load(a.meta), a.hkl.read_text()
    d.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=d.parent) as temp:
        temp = Path(temp) / "work"
        temp.mkdir(mode=0o700)
        for name in ["run", "logs", "private"]:
            (temp / name).mkdir()
        fmt = int(a.hklf or meta.get("hklf", 4))
        if fmt not in (4, 5) or "hklf" in meta and int(meta["hklf"]) != fmt:
            raise ValueError("Conflicting or unsupported HKLF convention.")
        if fmt == 5:
            from hkl5 import prepare

            info = prepare(meta, raw, identifier(a.case), temp, formula_counts(meta))
        else:
            info = ingest(meta, raw, identifier(a.case), temp)
        info["hklf"] = fmt
        freeze(temp, info, a)
        temp.rename(d)
    print(json.dumps(info))


def doctor():
    import ariadne_xtal, scipy, networkx, threadpoolctl
    from ariadne_xtal import _intensity_cpp

    cli = shutil.which(os.environ.get("KIMI_BINARY") or "kimi")
    models = available()
    v = None
    if cli and Path(cli).is_file() and os.access(cli, os.X_OK):
        try:
            t = subprocess.run(
                [cli, "--version"],
                capture_output=True,
                text=True,
                env=dict(
                    os.environ, KIMI_CODE_NO_AUTO_UPDATE="1", KIMI_CODE_MODEL_CATALOG_REFRESH_ON_START="0"
                ),
                timeout=25,
            )
            match = re.search(r"\d+\.\d+\.\d+", t.stdout)
            v = match[0] if t.returncode == 0 and match else "unavailable"
        except (subprocess.TimeoutExpired, OSError):
            v = "unavailable"
    print(
        json.dumps(
            dict(
                version=VERSION,
                protocols=list(PROTOCOLS),
                guest_search=True,
                ariadne_xtal=ariadne_xtal.__version__,
                native=Path(_intensity_cpp.__file__).name,
                python=platform.python_version(),
                numpy=np.__version__,
                scipy=scipy.__version__,
                gemmi=g.__version__,
                networkx=networkx.__version__,
                threadpoolctl=threadpoolctl.__version__,
                kimi_code=v,
                magpie_configured=any(k.startswith("magpie/") for k in models),
                routes=list(models),
                efforts=models,
            ),
            indent=2,
        )
    )


def check_job(d):
    p = d / "manifest.json"
    if not p.is_file():
        raise ValueError("Supply the directory created with prepare.")
    k = identifier(load(p)["case"])
    if not (d / "study" / k / "input.json").is_file():
        raise ValueError("Input not found.")
    return k, d / "run" / k


def jobenv(d):
    import ariadne_xtal

    core = Path(ariadne_xtal.__file__).resolve().parents[1]
    return dict(
        PYTHONPATH=str(d / "code") + os.pathsep + str(core),
        PYTHONUTF8="1",
        MKL_NUM_THREADS="1",
        ARIADNE_CPU_THREADS="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        OMP_WAIT_POLICY="PASSIVE",
        PYTHONDONTWRITEBYTECODE="1",
    )


def state_info(d, k, r):
    info = load(r / "state.json") if (r / "state.json").is_file() else {}
    a = load(r / "lock.json") if (r / "lock.json").is_file() else {}
    lines = (
        (r / "calls.jsonl").read_text(encoding="utf-8").splitlines() if (r / "calls.jsonl").exists() else []
    )
    return dict(
        case=k,
        protocol=load(d / "manifest.json").get("protocol", "standard"),
        attempted=info.get("search_attempts", []),
        status=a.get("status", "open"),
        decision=a.get("candidate"),
        calls=info.get("calls", 0),
        actions=[json.loads(t)["name"] for t in lines],
        searches=[z.get("strategy", z.get("branch")) for z in info.get("search", [])],
        candidates=len(info.get("trials", info.get("candidates", {}))),
        evidence=a.get("evidence"),
    )


def audit(d, k, r):
    import csv

    if not (r / "lock.json").exists():
        raise ValueError("Audit is available after finish.")
    out = state_info(d, k, r)
    z = load(r / "lock.json")
    if z["case"] != k:
        raise ValueError("Case mismatch.")
    if z["candidate"] != "NONE" and not re.fullmatch(r"[A-Z][0-9]+", z["candidate"]):
        raise ValueError("Invalid candidate in decision.")
    stats = load(d / "manifest.json")
    out.update(split=stats, decision_utc=z["utc"])
    if stats.get("stage") == "guest":
        from guest.workflow import score

        score(d, k, r, out, z, stats)
    elif z["candidate"] != "NONE" and stats.get("hklf") == 5:
        from hkl5 import score

        score(d, k, r, out, z, stats)
    elif z["candidate"] != "NONE":
        sys.path.insert(0, str(d / "code"))
        import screen, physics

        meta, c, sg, work, sel = screen.load(k)
        m = physics.read_structure(r / "final.json")
        ident = z["candidate"]
        if load(r / "final.json") != load(r / "exports" / (ident + ".json")):
            raise ValueError("Final model and locked candidate differ.")
        if physics.inventory(m) != meta["counts"]:
            raise ValueError("Whole-cell element inventory mismatch.")
        t = z["model"]
        T = np.asarray(z["T"], int)
        al = t["alpha"]
        if T.tolist() != next(q["T"] for q in meta["laws"] if q["id"] == t["law"]):
            raise ValueError("Inconsistent twin operation.")
        a = np.load(d / "private/audit.npz")
        b = np.load(d / "study" / k / "measured.npz")
        one = set(b["group"][b["work"]])
        two = set(b["group"][~b["work"]])
        three = set(a["group"])
        if one & two or one & three or two & three:
            raise ValueError("Partition overlap.")
        if [len(work), len(sel), len(a["y"])] != [stats[t] for t in ["work", "selection", "audit"]]:
            raise ValueError("Observation count mismatch.")
        f = physics.metrics(m, work, sel, T, al)
        if any(abs(f[x] - t[x]) > 1e-6 for x in ["work", "work_R1", "sel", "sel_R1", "s_F"]):
            raise ValueError("Score and frozen model disagree.")
        pred = physics.amps(m, a["h"], T, al)
        score = physics.metric_from(pred, a["y"], f["s_F"])
        out.update(
            candidate_file="run/" + k + "/final.cif",
            operation=T.tolist(),
            fraction_minor=min(al, 1.0 - al),
            cell_counts=dict(physics.inventory(m)),
            independent_sites=len(m.atoms),
            work_R1=f["work_R1"],
            work_L2=f["work"],
            selection_R1=f["sel_R1"],
            selection_L2=f["sel"],
            scale_work=f["s_F"],
            audit_R1=score["R1"],
            audit_L2=score["L2"],
            audit_orbits=len(three),
            bounded_U=f["U_bounds"],
        )
        np.savetxt(
            d / "audit_reflections.csv",
            np.column_stack((a["h"], a["y"], a["sig"], a["group"], np.sqrt(a["y"].clip(0)), pred * f["s_F"])),
            header="h,k,l,I,sigma,orbit,Fobs,Fcalc_scaled",
            comments="",
            delimiter=",",
            fmt=["%d"] * 3 + ["%.10g", "%.10g", "%d", "%.10g", "%.10g"],
        )
    with open(d / "actions.csv", "w", newline="", encoding="utf-8") as fh:

        def safe_cell(value):
            return (
                "'" + value
                if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@"))
                else value
            )

        f = csv.writer(fh)
        f.writerow(["step", "tool", "error", "target", "strategy", "evidence", "arguments"])
        for i, line in enumerate((r / "calls.jsonl").read_text(encoding="utf-8").splitlines(), 1):
            item = json.loads(line)
            a = item["arguments"]
            f.writerow(
                map(
                    safe_cell,
                    [
                        i,
                        item["name"],
                        int(item["isError"]),
                        a.get("candidate", a.get("trial", "")),
                        a.get("strategy", a.get("branch", a.get("method", ""))),
                        a.get("evidence", ""),
                        json.dumps(a, ensure_ascii=False),
                    ],
                )
            )
    store(d / "audit.json", out)
    return out


def copy_observations(source, target, k):
    target.mkdir(mode=0o700)
    for nm in ["logs", "run", "private", "diagnostics"]:
        (target / nm).mkdir()
    (target / "study" / k).mkdir(parents=True)
    for rel in [
        "private/audit.npz",
        "diagnostics/" + k + ".json",
        "study/" + k + "/input.json",
        "study/" + k + "/measured.npz",
    ]:
        shutil.copyfile(source / rel, target / rel)


def replan(d, k, out, args):
    if out.exists():
        raise ValueError("Use a fresh directory for the new experiment.")
    info = load(d / "manifest.json")
    if info.get("hklf") != 5:
        raise ValueError("Replanning requires indexed measurements.")
    for key in ("branches", "contrast", "external", "first", "budget", "stage", "kit_version", "protocol"):
        info.pop(key, None)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        q = Path(tmp) / "work"
        copy_observations(d, q, k)
        freeze(q, info, args)
        q.rename(out)
    print(json.dumps(info))


def review(d, k, r, out):
    if out.exists():
        raise ValueError("Choose an unused folder for the independent decision.")
    if load(d / "manifest.json").get("hklf") != 5 or not (r / "lock.json").is_file():
        raise ValueError("Review requires an indexed job with a frozen result.")
    lock = load(r / "lock.json")
    if lock.get("status") != "candidate" or lock["case"] != k:
        raise ValueError("Only a submitted candidate can enter independent assignment review.")
    if load(r / "final.json") != load(r / "exports" / (lock["candidate"] + ".json")):
        raise ValueError("Frozen candidate changed.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        q = Path(tmp) / "work"
        copy_observations(d, q, k)
        info = load(d / "manifest.json")
        info.update(stage="review", kit_version=VERSION)
        store(q / "manifest.json", info)
        templates(q, info)
        shutil.copyfile(r / "final.json", q / "seed_structure.json")
        store(q / "seed.json", dict(fractions=lock["model"]["fractions"]))
        subprocess.run(
            [sys.executable, str(q / "code/init_review.py"), k], env=dict(os.environ, **jobenv(q)), check=True
        )
        q.rename(out)
    print("Prepared independent review", out)


def main():
    from ariadne_xtal.cli import RESEARCH_COMMANDS, main as native_main

    if len(sys.argv) > 1 and sys.argv[1] in RESEARCH_COMMANDS:
        return native_main(sys.argv[1:])
    parser = argparse.ArgumentParser(description="Ariadne Pro • autonomous single-crystal experiments")
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("doctor")
    for name, description in RESEARCH_COMMANDS.items():
        commands.add_parser(name, help=description)
    demo = commands.add_parser("demo", help="Write synthetic twin, guest and masked-site examples.")
    demo.add_argument("--out", required=True, type=Path)
    guest = commands.add_parser("prepare-guest", help="Start a work-only N2O search in an existing host.")
    guest.add_argument("--host", type=Path, required=True)
    guest.add_argument("--observations", type=Path, required=True)
    guest.add_argument("--config", type=Path, help="Optional law, disorder and dispersion JSON.")
    guest.add_argument("--case", default="B01", type=identifier)
    guest.add_argument(
        "--grid", type=Path, action="append", help="Molecular NPZ grid. Repeat to add more grids."
    )
    guest.add_argument("--out", type=Path, required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--case", default="B01", type=identifier)
    p.add_argument("--hklf", type=int, choices=[4, 5])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--cif", type=Path)
    p.add_argument("--block")
    p.add_argument("--hkl", type=Path)
    p.add_argument("--meta", type=Path)
    fork = commands.add_parser("replan", help="Reuse the identical HKLF 5 measurement split in a fresh job.")
    fork.add_argument("job", type=Path)
    fork.add_argument("--out", type=Path, required=True)
    for item in (p, fork):
        item.add_argument("--protocol", choices=PROTOCOLS, default="standard")
        item.add_argument(
            "--external",
            action="store_true",
            help="Enable optional local SHELXT branches for complementary phasing.",
        )
        item.add_argument("--workers", type=int, help="Contrast processes (default 4).")
        item.add_argument("--starts", type=int, help="Contrast starts per block (default 864).")
        item.add_argument("--iterations", type=int, help="Override contrast iteration counts for all blocks.")
    rev = commands.add_parser("review")
    rev.add_argument("job", type=Path)
    rev.add_argument("--out", type=Path, required=True)
    for name in ["config", "mcp", "run", "status", "audit", "prompt"]:
        sub = commands.add_parser(name)
        sub.add_argument("job", type=Path)
        if name == "run":
            sub.add_argument("--route", choices=ROUTES, default=os.environ.get("KIMI_ROUTE", ROUTES[0]))
            sub.add_argument("--effort", choices=EFFORTS, default=os.environ.get("KIMI_EFFORT", "max"))
            sub.add_argument(
                "--timeout", type=int, default=18000, help="Maximum client session time in seconds."
            )
    a = parser.parse_args()
    if a.cmd == "demo":
        from demo import generate

        return generate(a.out.expanduser().resolve())
    if a.cmd == "doctor":
        return doctor()
    if a.cmd == "prepare-guest":
        return create_guest(a.out.expanduser().resolve(), a)
    if a.cmd == "prepare":
        return create(a.out.expanduser().resolve(), a)
    d = a.job.expanduser().resolve()
    k, r = check_job(d)
    if a.cmd == "replan":
        return replan(d, k, a.out.expanduser().resolve(), a)
    if a.cmd == "review":
        return review(d, k, r, a.out.expanduser().resolve())
    if a.cmd == "status":
        return print(json.dumps(state_info(d, k, r), indent=2, ensure_ascii=False))
    if a.cmd == "audit":
        return print(json.dumps(audit(d, k, r), indent=2, ensure_ascii=False))
    if a.cmd == "prompt":
        return print((d / "code/live.txt").read_text().strip() + " " + k)
    if a.cmd == "config":
        config_env = jobenv(d)
        config_env["PYTHONPATH"] = config_env["PYTHONPATH"].split(os.pathsep, 1)[-1]
        return print(
            json.dumps(
                dict(
                    mcpServers={
                        "ariadne": dict(
                            command=sys.executable,
                            args=[str(ROOT / "cli.py"), "mcp", str(d)],
                            env=config_env,
                            transport="stdio",
                            enabled=True,
                            deferred=False,
                            toolTimeoutMs=7200000,
                        )
                    }
                ),
                indent=2,
            )
        )
    if (r / "lock.json").exists():
        raise ValueError("Final decision already frozen. Use status or audit.")
    env = dict(os.environ, **jobenv(d))
    if a.cmd == "mcp":
        command = [sys.executable, str(d / "code/mcp.py"), "live", k]
        if os.name == "nt":
            sys.exit(subprocess.call(command, env=env))
        os.execve(sys.executable, command, env)
    with exclusive(d / "run/session.guard"):
        if a.timeout < 1:
            raise ValueError("The session timeout must be positive.")
        if not (d / "code/routes.py").exists():
            raise ValueError(
                "Use the original client for this pre-2.3.1 job, or replan to a new HKLF 5 directory."
            )
        select(read_config(), a.route, a.effort)
        env.update(KIMI_ROUTE=a.route, KIMI_EFFORT=a.effort, KC_LIMIT=str(a.timeout))
        state = "continuation" if (r / "state.json").exists() else "new"
        print("Starting", state, "Kimi Code experiment", k, a.route, a.effort, flush=True)
        proc = subprocess.run([sys.executable, str(d / "code/kimi.py"), "live", k], env=env, cwd=d)
        if not (r / "lock.json").exists():
            raise ValueError(
                "Session ended without a final decision. Check run/<case>/requests.jsonl. Reopen the same job with run to continue from the scientific state."
            )
        print(json.dumps(state_info(d, k, r), indent=2, ensure_ascii=False))
        if proc.returncode:
            print("The client exited after the decision was stored.", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, RuntimeError, OSError, StopIteration) as e:
        sys.exit("Ariadne Pro: " + str(e))
