"""Case-bound in situ guest experiments. Model-facing actions see work and selection only."""

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from ariadne_xtal import Reflections
from ariadne_xtal.guest import GuestModel, grouped_delta
from ariadne_xtal.guest_search import locate
from ariadne_xtal.io import read_structure, read_reflections, write_structure
from ariadne_xtal.quantum import MolecularGrid

BASE = Path(__file__).resolve().parents[1]
METHODS = ["robust", "amplitude", "floor", "intensity"]
MODES = {"axis_only": "dual", "O_plus": "plus", "O_minus": "minus", "no_guest": "empty"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def prepare(root, arguments):
    case = arguments.case
    dest = root / "study" / case
    dest.mkdir(parents=True)
    settings = read(arguments.config) if arguments.config else {}
    if set(settings) - {"law", "dispersion", "disorder"}:
        raise ValueError(
            "Supply only the twin law, dispersion and host disorder. Guest seeds are not accepted."
        )
    host = read_structure(arguments.host)
    obs = read_reflections(arguments.observations)
    if obs.batch is not None and np.any(obs.batch < 0):
        raise ValueError("Expected independent measurements. Separate indexed overlap groups first.")
    problem = GuestModel(host, obs, **settings)
    split = problem.partition()
    write_structure(host, dest / "host.json")
    save(dest / "input.json", settings)
    for use, target in [
        (split["roles"] != "audit", dest / "measured.npz"),
        (split["roles"] == "audit", root / "private/audit.npz"),
    ]:
        data = dict(
            h=obs.hkl[use], y=obs.intensity[use], sig=obs.sigma[use], group=split["component_ids"][use]
        )
        if target.name == "measured.npz":
            data["work"] = split["roles"][use] == "work"
        np.savez_compressed(target, **data)
    scattering = ["iam"]
    for i, path in enumerate(arguments.grid or [], 1):
        name = f"grid{i}"
        with np.load(path, allow_pickle=False) as file:
            grid = MolecularGrid(file["q"], file["F"])
            if grid.limit + 1.0e-10 < 2 * np.sqrt(host.cell.stol_sq(problem.h).max()):
                raise ValueError("Molecular grid does not cover the measured resolution.")
            # No density matrices, paths or unrelated metadata enter the agent job.
            np.savez_compressed(dest / (name + ".npz"), q=file["q"], F=file["F"])
        scattering.append(name)
    return dict(
        case=case,
        protocol="guest",
        stage="guest",
        split_seed=split["seed"],
        crossings=0,
        scattering=scattering,
        **split["counts"],
    )


def data_for(folder, path, scattering):
    with np.load(path, allow_pickle=False) as stored:
        data = dict(stored)
    obs = Reflections(data["h"], data["y"], data["sig"])
    grid = None if scattering == "iam" else MolecularGrid.read(folder / (scattering + ".npz"))
    model = GuestModel(read_structure(folder / "host.json"), obs, grid=grid, **read(folder / "input.json"))
    return model, data


def interface(case):
    def spec(name, description, **fields):
        props = dict(case=dict(type="string", enum=[case]), **fields)
        return dict(
            name=name,
            description=description,
            inputSchema=dict(
                type="object", properties=props, required=list(props), additionalProperties=False
            ),
        )

    method = dict(type="string", enum=METHODS)
    return [
        spec("survey", "Read work and selection counts, weighting choices and empty-host controls."),
        spec(
            "locate",
            "Search a work-only mixed-amplitude gradient map, refine rigid guest poses and check clearance.",
            method=method,
        ),
        spec(
            "orientation",
            "Test an observed site with paired and free end populations. U_iso in square angstrom.",
            method=method,
            site=dict(type="integer", minimum=1, maximum=4),
            scattering=dict(type="string", enum=read(BASE / "manifest.json")["scattering"]),
            u_iso=dict(type="number", enum=[0.08, 0.13, 0.20]),
        ),
        spec(
            "finish",
            "Freeze a tested trial. For no_guest after an empty map use NONE.",
            trial=dict(type="string"),
            conclusion=dict(type="string", enum=list(MODES)),
            evidence=dict(type="string", maxLength=800),
        ),
    ]


class Controller:
    def __init__(self, case):
        self.k = case
        self.folder = BASE / "study" / case
        self.directory = BASE / "run" / case
        self.directory.mkdir(exist_ok=True)
        self.state = self.directory / "state.json"
        self.lock = self.directory / "lock.json"
        self.data = (
            read(self.state)
            if self.state.is_file()
            else dict(calls=0, searched={}, trials={}, candidates={}, search=[])
        )
        self.model, self.input = data_for(self.folder, self.folder / "measured.npz", "iam")
        self.work = self.input["work"]
        self.selection = ~self.work
        self.groups = self.input["group"]

    def save(self):
        save(self.state, self.data)

    def survey(self):
        m = self.model
        controls = {}
        options = {"host": {}}
        if m.law is not None:
            options["untwinned"] = dict(twin_fraction=0.0)
        if m.split:
            options.update(A_only=dict(host_A=1.0), B_only=dict(host_A=0.0))
        for label, params in options.items():
            values, pred = m.fit((0.0, 0.0), "empty", self.work, weights=1.0, **params)
            controls[label] = dict(parameters=values, selection=m.metrics(pred, self.selection))
        self.data["surveyed"] = True
        return dict(
            work=int(self.work.sum()),
            selection=int(self.selection.sum()),
            controls=controls,
            searched=list(self.data["searched"]),
            trials=list(self.data["trials"]),
            scattering=read(BASE / "manifest.json")["scattering"],
            methods=METHODS,
        )

    def search(self, method):
        m = self.model
        if method not in self.data["searched"]:
            results = locate(m, self.work, method=method)
            weights = m.work_weights((0.0, 0.0), self.work, method)
            _, baseline = m.fit((0.0, 0.0), "empty", self.work, weights=weights)
            for index, entry in enumerate(results, 1):
                entry["site"] = index
                params = entry["parameters"]
                pred = m.amplitudes(params, m.pair(entry["pose"])) * params["scale"]
                entry["selection"] = m.metrics(pred, self.selection)
                entry["minus_empty"] = grouped_delta(
                    m.fo[self.selection],
                    baseline[self.selection],
                    pred[self.selection],
                    self.groups[self.selection],
                )
            self.data["searched"][method] = dict(
                empty=m.metrics(baseline, self.selection), candidates=results
            )
            self.data["search"].append({"strategy": method})
        return self.data["searched"][method]

    def compare(self, args):
        method = args["method"]
        choices = self.data["searched"].get(method, {}).get("candidates", [])
        if not 1 <= args["site"] <= len(choices):
            raise ValueError("Use a returned site from locate.")
        trial = {k: args[k] for k in ("method", "site", "scattering", "u_iso")}
        for value in self.data["trials"].values():
            if value["settings"] == trial:
                return value
        pose = dict(choices[args["site"] - 1]["pose"], u_iso=args["u_iso"])
        problem, _ = data_for(self.folder, self.folder / "measured.npz", args["scattering"])
        report, _ = problem.profile(pose, self.work, self.selection, self.groups, method=method)
        tag = "G" + str(1 + len(self.data["trials"]))
        result = dict(trial=tag, settings=trial, **report)
        self.data["trials"][tag] = result
        return result

    def finish(self, args):
        tag = args["trial"]
        mode = MODES[args["conclusion"]]
        if (
            tag == "NONE"
            and mode == "empty"
            and self.data["searched"]
            and not any(v["candidates"] for v in self.data["searched"].values())
        ):
            params, pred = self.model.fit((0.0, 0.0), "empty", self.work)
            entry = dict(
                parameters=params,
                work=self.model.metrics(pred, self.work),
                selection=self.model.metrics(pred, self.selection),
            )
            pose = None
            scattering = "iam"
        else:
            if tag not in self.data["trials"]:
                raise ValueError("Compare a site with orientation first.")
            chosen = self.data["trials"][tag]
            settings = chosen["settings"]
            sites = self.data["searched"][settings["method"]]["candidates"]
            if mode != "empty" and not sites[settings["site"] - 1]["converged"]:
                raise ValueError("Select a converged pose or try another map weighting.")
            entry = chosen["models"][mode]
            pose = chosen["pose"]
            scattering = settings["scattering"]
        final = export_model(self.model, pose, entry["parameters"])
        for ext in ("json", "cif"):
            write_structure(final, self.directory / ("final." + ext))
        decision = dict(
            case=self.k,
            candidate=tag,
            conclusion=args["conclusion"],
            status="candidate" if mode != "empty" else "no_guest",
            model=entry,
            pose=pose,
            scattering=scattering,
            evidence=args["evidence"],
            utc=datetime.now(timezone.utc).isoformat(),
        )
        save(self.lock, decision)
        return decision

    def do(self, name, args):
        if args.get("case") != self.k or self.lock.exists():
            raise ValueError("Case mismatch or closed job.")
        self.data["calls"] += 1
        if name == "survey":
            return self.survey()
        if not self.data.get("surveyed"):
            raise ValueError("Use survey first.")
        if name == "locate":
            return self.search(args["method"])
        if name == "orientation":
            return self.compare(args)
        if name == "finish":
            return self.finish(args)
        raise ValueError("Unknown action.")


def export_model(problem, pose, params):
    if pose is None:
        if params["occupancy"] != 0:
            raise ValueError("Missing guest position.")
        pose = dict(centre=[0, 0, 0], axis=[0, 0, 1], u_iso=0.0)
    return problem.structure(pose, params)


def score(root, case, run, out, lock, manifest):
    """Recompute the locked work/selection scores before opening the audit subset."""
    scattering = lock["scattering"]
    if scattering not in manifest["scattering"]:
        raise ValueError("Unrecognized molecular grid.")
    folder = root / "study" / case
    model, data = data_for(folder, folder / "measured.npz", scattering)
    pose = lock["pose"]
    params = lock["model"]["parameters"]
    if lock["candidate"] != "NONE":
        trial = read(run / "state.json")["trials"][lock["candidate"]]
        if (
            trial["pose"] != pose
            or trial["models"][MODES[lock["conclusion"]]] != lock["model"]
            or trial["settings"]["scattering"] != scattering
        ):
            raise ValueError("Trial and frozen guest model disagree.")
    if read(run / "final.json") != export_model(model, pose, params).to_dict():
        raise ValueError("Frozen guest coordinates changed.")

    def predict(problem):
        pair = problem.pair(pose) if pose is not None else (0.0, 0.0)
        return problem.amplitudes(params, pair) * params["scale"]

    predicted = predict(model)
    roles = []
    for label, mask in [("work", data["work"]), ("selection", ~data["work"])]:
        if int(mask.sum()) != manifest[label]:
            raise ValueError("Counts changed.")
        values = model.metrics(predicted, mask)
        if any(abs(v - lock["model"][label][k]) > 1.0e-7 for k, v in values.items()):
            raise ValueError("Frozen guest fit changed.")
        roles.append(set(data["group"][mask]))
        out[label + "_R1"] = values["R1"]
    audit, test = data_for(folder, root / "private/audit.npz", scattering)
    if (
        len(audit.fo) != manifest["audit"]
        or roles[0] & roles[1]
        or set(test["group"]) & (roles[0] | roles[1])
    ):
        raise ValueError("Observation partition changed.")
    pred = predict(audit)
    values = audit.metrics(pred, np.ones(len(audit.fo), bool))
    out.update(
        audit_R1=values["R1"],
        audit_L2=values["L2"],
        conclusion=lock["conclusion"],
        parameters=params,
        scattering=scattering,
        candidate_file=f"run/{case}/final.cif",
    )
    np.savetxt(
        root / "audit_reflections.csv",
        np.column_stack((test["h"], test["y"], test["sig"], test["group"], audit.fo, pred)),
        header="h,k,l,I,sigma,orbit,Fobs,Fcalc_scaled",
        comments="",
        delimiter=",",
        fmt=["%d"] * 3 + ["%.10g", "%.10g", "%d", "%.10g", "%.10g"],
    )
