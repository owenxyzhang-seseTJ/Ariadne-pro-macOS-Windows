"""Fit N2O guest occupancy and orientation in single or two-domain host crystals.

Scattering from alternative guest orientations and framework conformers is
averaged as complex amplitudes before mixing the intensities of twin domains.
The input host excludes the guest. A pose specifies the central N in fractional
coordinates and a Cartesian unit vector toward the oxygen end.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .autonomy import evidence_partition
from .io import read_reflections, read_structure, write_structure
from .model import Atom
from .quantum import DISTANCES, MolecularGrid
from .scattering import atomic_form_factor, structure_factors, validate_twin_laws
from .symmetry import operation_parts

MODES = {"plus": 1.0, "minus": 0.0, "dual": 0.5, "free": None}


def pose_vectors(centre, axis, u_iso):
    centre = np.asarray(centre, float)
    axis = np.asarray(axis, float)
    if (
        centre.shape != (3,)
        or axis.shape != (3,)
        or not np.isfinite([centre, axis]).all()
        or np.linalg.norm(axis) < 1.0e-10
        or not np.isfinite(u_iso)
        or u_iso < 0
    ):
        raise ValueError("Invalid guest centre, axis or U_iso.")
    return centre, axis / np.linalg.norm(axis), float(u_iso)


def guest_factors(host, hkl, centre, axis, u_iso, *, grid=None, dispersion=None):
    """Symmetry sum for a rigid N2O on a general position, including f' and f''."""
    centre, axis, u = pose_vectors(centre, axis, u_iso)
    h = np.asarray(hkl, float)
    if h.ndim != 2 or h.shape[1] != 3 or not np.isfinite(h).all() or not np.array_equal(h, np.rint(h)):
        raise ValueError("Expected integer reciprocal indices of shape (n,3).")
    q = h @ host.cell.reciprocal.T
    q2 = np.sum(q * q, axis=1)
    # Anisotropic molecular density uses signed axial frequencies and radial magnitude.
    result = np.zeros(len(h), complex)
    n, o = (complex(*(dispersion or {}).get(el, (0.0, 0.0))) for el in ("N", "O"))
    if not np.isfinite([n, o]).all():
        raise ValueError("Invalid anomalous scattering corrections.")
    if grid is None:
        n = n + atomic_form_factor("N", q2 / 4)
        o = o + atomic_form_factor("O", q2 / 4)
    positions = []
    delta = host.cell.to_fractional(axis)
    for op in host.operations:
        rotation, translation = operation_parts(op)
        position = rotation @ centre + translation
        if any(np.linalg.norm((position - x) - np.rint(position - x)) < 1.0e-8 for x in positions):
            raise ValueError("A guest centre on a special position requires a constrained orbit model.")
        positions.append(position)
        axial = h @ (rotation @ delta)
        n_phase = np.exp(-2j * np.pi * DISTANCES[0] * axial)
        o_phase = np.exp(2j * np.pi * DISTANCES[1] * axial)
        factor = (1 + n_phase) * n + o_phase * o
        if grid is not None:
            factor += grid(np.sqrt(np.maximum(0.0, q2 - axial**2)), axial)
        result += np.exp(2j * np.pi * (h @ position)) * factor
    return result * np.exp(-2 * np.pi**2 * u * q2)


def grouped_delta(fo, baseline, alternative, groups, *, draws=2000, seed=2789):
    """Paired ΔR1 (alternative − baseline), resampling whole measurement groups."""
    fo, baseline, alternative, groups = map(np.asarray, (fo, baseline, alternative, groups))
    if (
        fo.ndim != 1
        or any(x.shape != fo.shape for x in (baseline, alternative, groups))
        or not np.isfinite([fo, baseline, alternative]).all()
        or fo.sum() <= 0
        or np.any(fo < 0)
        or draws <= 0
    ):
        raise ValueError("Invalid paired observations, groups or resampling count.")
    _, index = np.unique(groups, return_inverse=True)
    delta = np.bincount(index.ravel(), abs(fo - alternative) - abs(fo - baseline))
    denom = np.bincount(index.ravel(), fo)
    rng = np.random.default_rng(seed)
    samples = []
    chunk = max(1, min(250, 1000000 // len(denom)))
    for start in range(0, draws, chunk):
        rows = rng.integers(0, len(denom), (min(chunk, draws - start), len(denom)))
        totals = denom[rows].sum(axis=1)
        good = totals > 0
        samples.extend((delta[rows].sum(axis=1)[good] / totals[good]).tolist())
    if not samples:
        raise ValueError("All bootstrap draws had zero observed amplitude.")
    return dict(
        delta_R1=float(delta.sum() / denom.sum()),
        ci95=np.quantile(samples, [0.025, 0.975]).tolist(),
        groups=len(denom),
        valid_draws=len(samples),
        seed=seed,
    )


class GuestModel:
    """Joint work-only scale, conformer, orientation and twin-fraction fit."""

    def __init__(self, host, obs, *, law=None, disorder=None, grid=None, dispersion=None):
        self.host = host
        self.obs = obs
        self.h = obs.hkl
        self.fo = np.sqrt(obs.intensity.clip(0))
        self.law = None
        if law is not None:
            # Use the measured index mapping, including pseudo-merohedral settings.
            laws, _ = validate_twin_laws([law], [0.5, 0.5])
            self.law = laws[1]
            if not np.array_equal(self.law @ self.law, np.eye(3)):
                raise ValueError("Require a two-domain involution on Miller indices.")
            self.h = np.vstack((obs.hkl, obs.hkl @ self.law.T))
        self.grid = grid
        self.dispersion = dispersion
        self.disorder = disorder or {}
        labels = {a.label for a in host.atoms}
        if set(self.disorder) - labels or set(self.disorder.values()) - {"1", "2", "."}:
            raise ValueError("Unknown atom label or conformer code in disorder map.")
        self.split = bool(set(self.disorder.values()) - {"."})
        if self.split and not {"1", "2"} <= set(self.disorder.values()):
            raise ValueError("Both host conformers must be specified.")
        self.parts = []
        for group in (".", "1", "2"):
            fragment = copy.copy(host)
            fragment.atoms = []
            for site in host.atoms:
                if self.disorder.get(site.label, ".") == group:
                    atom = copy.copy(site)
                    if group != ".":
                        atom.occupancy = 1.0
                    fragment.atoms.append(atom)
            self.parts.append(structure_factors(fragment, self.h))

    def pair(self, pose):
        c, v, u = pose_vectors(**pose)
        return tuple(
            guest_factors(self.host, self.h, c, v * sign, u, grid=self.grid, dispersion=self.dispersion)
            for sign in (1, -1)
        )

    def amplitudes(self, parameters, pair):
        common, a, b = self.parts
        p = parameters["plus_fraction"]
        l = parameters["host_A"]
        factors = common + l * a + (1 - l) * b + parameters["occupancy"] * (p * pair[0] + (1 - p) * pair[1])
        power = abs(factors) ** 2
        if self.law is not None:
            t = parameters["twin_fraction"]
            n = len(self.fo)
            power = (1 - t) * power[:n] + t * power[n:]
        return np.sqrt(power)

    def work_weights(self, pair, work, method="robust"):
        # Estimate once from the empty host. All assignments then use identical
        # fixed weights and never adapt to a held-out amplitude.
        if method == "amplitude":
            return np.ones(int(work.sum()))
        if method == "floor":
            values = self.fo[work]
            return (1 + (values / max(1.0e-10, np.median(values))) ** 2) ** (-0.5)
        _, baseline = self.fit(pair, "empty", work, weights=1.0)
        if method == "intensity":
            intensity = (self.fo[work] ** 2 + 2 * baseline[work] ** 2) / 3
            return np.sqrt(
                intensity
                / (self.obs.sigma[work] ** 2 + (0.12 * intensity) ** 2 + (0.01 * intensity.mean()) ** 2)
            )
        if method != "robust":
            raise ValueError("Unknown amplitude weighting method.")
        residual = abs(baseline[work] - self.fo[work])
        width = 2.5 * np.median(residual)
        if width <= np.finfo(float).eps * max(1.0, self.fo[work].max()):
            return np.ones_like(residual)
        return (1 + (residual / width) ** 2) ** (-0.25)

    def fit(self, pair, mode, work, *, weights=None, host_A=None, twin_fraction=None):
        """Use work observations for all free parameters, including the scale."""
        if mode not in (*MODES, "empty"):
            raise ValueError("Unknown orientation model.")
        work = np.asarray(work)
        if work.dtype.kind != "b" or work.shape != self.fo.shape or not self.fo[work].any():
            raise ValueError("Supply a nonempty work mask with positive signal.")
        fixed = dict(occupancy=0.0, plus_fraction=MODES.get(mode, 0.5), host_A=0.5, twin_fraction=0.0)
        free = []
        if mode != "empty":
            free.append("occupancy")
        if mode == "free":
            free.append("plus_fraction")
        for key, value, active in [
            ("host_A", host_A, self.split),
            ("twin_fraction", twin_fraction, self.law is not None),
        ]:
            if value is not None:
                if not 0 <= value <= 1:
                    raise ValueError("Fraction outside [0,1].")
                fixed[key] = float(value)
            elif active:
                free.append(key)
        fo = self.fo[work]
        if weights is None:
            weights = self.work_weights(pair, work)
        weights = np.broadcast_to(np.asarray(weights, float), fo.shape)
        if not np.isfinite(weights).all() or np.any(weights < 0) or not weights.any():
            raise ValueError("Invalid work weights.")
        w2 = weights**2

        def predict(z):
            values = {**fixed, **dict(zip(free, map(float, z)))}
            amp = self.amplitudes(values, pair)
            active = amp[work]
            norm = (active * w2) @ active
            if norm <= 0 or not np.isfinite(norm):
                raise ValueError("Zero or invalid calculated intensity on work observations.")
            values["scale"] = float((fo @ (w2 * active)) / norm)
            return values, amp * values["scale"]

        if not free:
            return predict([])
        guess = [0.45 if name == "occupancy" else 0.5 for name in free]
        result = least_squares(
            lambda z: (predict(z)[1][work] - fo) * weights,
            guess,
            bounds=(0.0, 1.0),
            ftol=1.0e-10,
            gtol=1.0e-9,
        )
        if not result.success:
            raise RuntimeError("Guest parameter optimization did not converge.")
        return predict(result.x)

    def partition(self, seed=1729):
        rotations = [operation_parts(op)[0] for op in self.host.operations]
        if self.law is not None:
            rotations.append(self.law.T)
        return evidence_partition(self.obs, rotations=rotations, seed=seed, close_rotations=True)

    def metrics(self, pred, mask):
        obs = self.fo[mask]
        if obs.sum() <= 0:
            raise ValueError("Partition has no positive amplitudes.")
        error = obs - pred[mask]
        return {
            "R1": float(abs(error).sum() / obs.sum()),
            "L2": float(np.linalg.norm(error) / np.linalg.norm(obs)),
        }

    def profile(self, pose, work, selection, groups, *, draws=2000, method="robust"):
        """Compare the matched orientations with independent refits on the same work set."""
        if np.any(work & selection) or not set(groups[work]).isdisjoint(groups[selection]):
            raise ValueError("Work and selection must contain disjoint evidence groups.")
        pair = self.pair(pose)
        weights = self.work_weights(pair, work, method)
        scores = {}
        predictions = {}
        for mode in ("empty", "dual", "plus", "minus", "free", "separate_plus", "separate_minus"):
            if mode in ("plus", "minus"):
                # A matched head-to-tail comparison holds occupancy, host disorder,
                # scale and domain fractions at the dual-orientation work optimum.
                params = {**scores["dual"]["parameters"], "plus_fraction": MODES[mode]}
                pred = self.amplitudes(params, pair) * params["scale"]
            else:
                params, pred = self.fit(pair, mode.removeprefix("separate_"), work, weights=weights)
            predictions[mode] = pred
            scores[mode] = dict(
                parameters=params, work=self.metrics(pred, work), selection=self.metrics(pred, selection)
            )

        def contrast(a, b):
            return grouped_delta(
                self.fo[selection],
                predictions[a][selection],
                predictions[b][selection],
                groups[selection],
                draws=draws,
            )

        return {
            "pose": pose,
            "weighting": method,
            "scattering": "molecular" if self.grid is not None else "IAM",
            "models": scores,
            "selection_plus_minus": contrast("minus", "plus"),
            "selection_refitted_plus_minus": contrast("separate_minus", "separate_plus"),
            "selection_dual_minus_empty": contrast("empty", "dual"),
        }, predictions

    def evaluate(self, pose, *, seed=1729, draws=2000, decision="dual"):
        """Evaluate predeclared fits. Only the chosen model and empty host access audit."""
        if decision not in MODES:
            raise ValueError("Choose plus, minus, dual or free before evaluation.")
        split = self.partition(seed)
        roles = split["roles"]
        groups = split["component_ids"]
        work, selection, audit = [roles == name for name in ("work", "selection", "audit")]
        report, predictions = self.profile(pose, work, selection, groups, draws=draws)
        for mode in ("empty", decision):
            report["models"][mode]["audit"] = self.metrics(predictions[mode], audit)
        report.update(
            seed=seed,
            counts=split["counts"],
            component_counts=split["component_counts"],
            selected=decision,
            audit_selected_minus_empty=grouped_delta(
                self.fo[audit],
                predictions["empty"][audit],
                predictions[decision][audit],
                groups[audit],
                draws=draws,
            ),
        )
        return report

    def structure(self, pose, parameters):
        """Represent the shared centre once and the two orientations as split terminals."""
        model = copy.deepcopy(self.host)
        for atom in model.atoms:
            code = self.disorder.get(atom.label, ".")
            if code != ".":
                atom.occupancy = parameters["host_A"] if code == "1" else 1 - parameters["host_A"]
        c, v, u = pose_vectors(**pose)
        occ, p = parameters["occupancy"], parameters["plus_fraction"]
        delta = self.host.cell.to_fractional(v)

        def add(label, element, position, occupancy):
            if occupancy <= 1.0e-10:
                return
            if any(a.label.casefold() == label.casefold() for a in model.atoms):
                raise ValueError("Existing atom collides with a guest label.")
            fp, fdp = (self.dispersion or {}).get(element, (0.0, 0.0))
            model.atoms.append(Atom(label, element, position, occupancy, u, f_prime=fp, f_double_prime=fdp))

        add("NG0", "N", c, occ)
        for name, sign, weight in [("A", 1, p), ("B", -1, 1 - p)]:
            add("NG" + name, "N", c - sign * DISTANCES[0] * delta, occ * weight)
            add("OG" + name, "O", c + sign * DISTANCES[1] * delta, occ * weight)
        return model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("observations", type=Path)
    parser.add_argument("config", type=Path, help="JSON pose, optional law, disorder and dispersion")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--grid", type=Path, help="N2O molecular scattering NPZ")
    parser.add_argument("--decision", choices=MODES, default="dual")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args(argv)
    try:
        if args.out.exists():
            raise ValueError("Choose a new output folder.")
        config = json.loads(args.config.read_text(encoding="utf-8"))
        pose = config.pop("pose")
        if set(config) - {"law", "disorder", "dispersion"}:
            raise ValueError("Unexpected configuration keys.")
        grid = MolecularGrid.read(args.grid) if args.grid else None
        problem = GuestModel(
            read_structure(args.host), read_reflections(args.observations), grid=grid, **config
        )
        report = problem.evaluate(pose, decision=args.decision, seed=args.seed, draws=args.draws)
        params = report["models"][args.decision]["parameters"]
        final = problem.structure(pose, params)
        report["settings"] = config
        args.out.mkdir(parents=True)
        write_structure(final, args.out / "model.cif")
        write_structure(final, args.out / "model.json")
        (args.out / "profile.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(json.dumps({"selected": args.decision, "audit": report["models"][args.decision]["audit"]}))
    except (ValueError, TypeError, RuntimeError, OSError, KeyError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
