"""Molecular scattering, electrostatic profiles and paired periodic energies.

N2O is specified in a Cartesian reference frame. The central nitrogen is
at the origin and +z points toward oxygen. Lengths are in angstrom, spatial
frequencies in inverse angstrom. Only grid generation requires PySCF.
"""

from __future__ import annotations

import argparse
from decimal import Decimal
import json
from pathlib import Path
import re

import numpy as np
from scipy.interpolate import RectBivariateSpline

HARTREE_KJ_MOL = Decimal("2625.499639")
GAS_CONSTANT = 0.008314462618
DISTANCES = (1.128, 1.184)
ENERGY = re.compile(
    r"^\s*ENERGY\|\s+Total FORCE_EVAL.*?\[a\.u\.\]\s*:\s*([+-]?\d+(?:\.\d*)?(?:[EeDd][+-]?\d+)?)\s*$", re.M
)


def cp2k_energy(path):
    """Read one completed, converged, single-point energy in hartree."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    matches = list(ENERGY.finditer(text))
    end = text.rfind("PROGRAM ENDED")
    if end < 0 or "ABORT" in text.upper() or len(matches) != 1 or text.count("ENERGY| Total FORCE_EVAL") > 1:
        raise ValueError("Expected one complete, unaborted CP2K single point.")
    entry = matches[0]
    if entry.end() > end or text.count("PROGRAM ENDED") != 1:
        raise ValueError("Unexpected CP2K termination sequence.")
    convergence = list(
        re.finditer(r"(?:SCF run|outer SCF loop)\s+(NOT\s+)?converged\b", text[: entry.start()], re.I)
    )
    if (
        not convergence
        or convergence[-1][1]
        or re.search(r"not\s+converged", text[convergence[-1].end() :], re.I)
    ):
        raise ValueError("Final SCF convergence was not established.")
    value = Decimal(entry[1].replace("d", "E").replace("D", "E"))
    if not value.is_finite():
        raise ValueError("Non-finite total energy.")
    return value


def paired_energy(plus, minus, *, guests_flipped, temperature):
    """Return E(+) − E(−) per flipped guest for a matched cell and method."""
    if isinstance(guests_flipped, bool) or not isinstance(guests_flipped, int) or guests_flipped <= 0:
        raise ValueError("Specify a positive integer number of flipped guests.")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive in kelvin.")
    if Path(plus).samefile(minus):
        raise ValueError("Supply two distinct calculations.")
    a, b = cp2k_energy(plus), cp2k_energy(minus)
    delta = float((a - b) * HARTREE_KJ_MOL / guests_flipped)
    rt = GAS_CONSTANT * temperature
    return dict(
        E_plus_Ha_cell=str(a),
        E_minus_Ha_cell=str(b),
        guests_flipped=guests_flipped,
        plus_minus_kJ_mol_guest=delta,
        temperature_K=temperature,
        RT_kJ_mol=rt,
        abs_delta_over_RT=abs(delta) / rt,
    )


class MolecularGrid:
    """Complex molecular Fourier transform for an axially symmetric guest."""

    def __init__(self, q, factors):
        q = np.asarray(q, dtype=float)
        factors = np.asarray(factors, dtype=complex)
        if (
            q.ndim != 1
            or len(q) < 4
            or q[0] != 0
            or not np.isfinite(q).all()
            or np.any(np.diff(q) <= 0)
            or factors.shape != (len(q), len(q))
            or not np.isfinite(factors).all()
            or abs(factors[0, 0] - 22) > 1.0e-5
        ):
            raise ValueError("Invalid N2O grid. Require increasing q, finite square F and F(0)=22 electrons.")
        self.limit = float(q[-1])
        self.real = RectBivariateSpline(q, q, factors.real)
        self.imag = RectBivariateSpline(q, q, factors.imag)

    @classmethod
    def read(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["q"], data["F"])

    def __call__(self, perpendicular, parallel):
        r, z = np.broadcast_arrays(np.asarray(perpendicular, dtype=float), np.asarray(parallel, dtype=float))
        if (
            not np.isfinite(r).all()
            or not np.isfinite(z).all()
            or np.any(r < 0)
            or np.any(np.maximum(r, abs(z)) > self.limit + 1.0e-10)
        ):
            raise ValueError("Molecular scattering outside the tabulated resolution range.")
        return self.real.ev(r, abs(z)) + 1j * np.sign(z) * self.imag.ev(r, abs(z))


def _molecule(basis):
    from pyscf import gto

    return gto.M(
        atom=[("N", (0, 0, -DISTANCES[0])), ("N", (0, 0, 0)), ("O", (0, 0, DISTANCES[1]))],
        unit="Angstrom",
        basis=basis,
        verbose=0,
        max_memory=1400,
    )


def calculate_grid(*, basis="def2-tzvp", xc="pbe0", qmax=1.34, points=135):
    """Generate q, F and the spin-summed density matrix for neutral N2O."""
    import pyscf
    from pyscf import dft, lib
    from pyscf.gto.ft_ao import ft_aopair

    if not np.isfinite(qmax) or qmax <= 0 or not 4 <= points <= 1024:
        raise ValueError("Supply a positive resolution and 4–1024 samples per dimension.")
    mol = _molecule(basis)
    mf = dft.RKS(mol).density_fit()
    mf.xc = xc
    mf.grids.level = 3
    mf.conv_tol = 1.0e-10
    energy = mf.kernel()
    if not mf.converged:
        raise ValueError("Molecular SCF failed to converge.")
    dm = mf.make_rdm1()

    def fourier(vectors):
        return np.concatenate(
            [
                np.einsum("kij,ji->k", ft_aopair(mol, -2 * np.pi * lib.param.BOHR * block), dm)
                for block in np.array_split(vectors, 1 + len(vectors) // 256)
            ]
        )

    q = np.linspace(0, qmax, points)
    x, z = np.meshgrid(q, q, indexing="ij")
    factors = fourier(np.column_stack([x.ravel(), np.zeros(x.size), z.ravel()])).reshape(x.shape)
    interpolator = MolecularGrid(q, factors)
    check = np.random.default_rng(923).uniform(-qmax * 0.65, qmax * 0.65, (180, 3))
    pred = interpolator(np.linalg.norm(check[:, :2], axis=1), check[:, 2])
    info = dict(
        pyscf=pyscf.__version__,
        basis=basis,
        xc=xc,
        unit="A",
        distances=DISTANCES,
        energy_Ha=float(energy),
        converged=True,
        F0=float(factors[0, 0].real),
        max_abs_check_e=float(np.max(np.abs(fourier(check) - pred))),
    )
    return dict(q=q, F=factors, dm=dm, metadata=json.dumps(info))


def potential_function(dm, basis):
    """Construct an isolated-molecule ESP evaluator in atomic units."""
    from pyscf import gto, df, lib

    mol = _molecule(basis)
    matrix = np.asarray(dm, dtype=float)
    if (
        matrix.shape != (mol.nao_nr(),) * 2
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix, matrix.T)
    ):
        raise ValueError("Inconsistent molecular density matrix.")
    electrons = float(np.sum(matrix * mol.intor("int1e_ovlp")))
    if abs(electrons - 22) > 1e-6:
        raise ValueError("Density matrix does not integrate to 22 electrons.")
    packed = lib.pack_tril(matrix + matrix.T - np.diag(matrix.diagonal()))

    def evaluate(xyz):
        points = np.asarray(xyz, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all() or not len(points):
            raise ValueError("Expected Cartesian points of shape (N, 3).")
        result = []
        for block in np.array_split(points, 1 + len(points) // 384):
            x = block / lib.param.BOHR
            distances = np.linalg.norm(x[None, :, :] - mol.atom_coords()[:, None, :], axis=2)
            nuclear = (mol.atom_charges()[:, None] / np.maximum(distances, 1.0e-7)).sum(axis=0)
            electronic = df.incore.aux_e2(mol, gto.fakemol_for_charges(x), intor="int3c2e", aosym="s2ij")
            result.append(nuclear - packed @ electronic)
        return np.concatenate(result)

    return evaluate


def potential_grid(path, *, basis=None, step=0.02):
    """Return an axisymmetric N2O potential grid from an archived or new calculation."""
    if not np.isfinite(step) or not 0.005 <= step <= 0.1:
        raise ValueError("Choose an ESP mesh spacing in 0.005–0.1 Å.")
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"])) if "metadata" in data else {}
        if meta and (not meta.get("converged") or tuple(meta["distances"]) != DISTANCES):
            raise ValueError("Require a converged N2O reference geometry.")
        if basis and meta.get("basis", basis) != basis:
            raise ValueError("Inconsistent basis for the archived density matrix.")
        basis = basis or meta.get("basis")
        if not basis:
            raise ValueError("Supply the matching basis for a legacy density matrix.")
        evaluate = potential_function(data["dm"], basis)
    r = np.linspace(0, 3.6, round(3.6 / step) + 1)
    z = np.linspace(-4.4, 4.4, round(8.8 / step) + 1)
    R, Z = np.meshgrid(r, z, indexing="ij")
    V = evaluate(np.column_stack([R.ravel(), np.zeros(R.size), Z.ravel()])).reshape(R.shape)
    return dict(r_A=r, z_A=z, V_au=V, basis=basis), evaluate


def equipotentials(r_A, z_A, V_au, *, levels=(-0.01, 0.01), evaluate=None):
    """Extract surfaces of revolution as refined meridians, with optional direct checks."""
    from skimage.measure import find_contours

    r, z, V = map(np.asarray, (r_A, z_A, V_au))
    if (
        r.ndim != 1
        or z.ndim != 1
        or min(len(r), len(z)) < 4
        or r[0] != 0
        or np.any(np.diff(r) <= 0)
        or np.any(np.diff(z) <= 0)
        or V.shape != (len(r), len(z))
        or not np.isfinite(V).all()
    ):
        raise ValueError("Invalid radial/axial potential mesh.")
    spline = RectBivariateSpline(r, z, V)
    profiles = []
    for level in levels:
        if (
            not np.isfinite(level)
            or level == 0
            or max(abs(V[-1]).max(), abs(V[:, 0]).max(), abs(V[:, -1]).max()) >= abs(level)
        ):
            raise ValueError("The grid does not enclose this equipotential.")
        curves = find_contours(V, level)
        if not curves:
            raise ValueError("Potential level absent from grid.")
        for contour in curves:
            rr = np.interp(contour[:, 0], np.arange(len(r)), r)
            zz = np.interp(contour[:, 1], np.arange(len(z)), z)
            on_axis = rr == 0
            for _ in range(2):
                dr = spline.ev(rr, zz, dx=1)
                dz = spline.ev(rr, zz, dy=1)
                dr[on_axis] = 0
                step = (spline.ev(rr, zz) - level) / np.maximum(dr**2 + dz**2, 1.0e-20)
                rr -= step * dr
                zz -= step * dz
            profile = dict(V_au=float(level), r_A=rr.tolist(), z_A=zz.tolist())
            if evaluate is not None:
                phi = np.linspace(0, 2 * np.pi, len(rr))
                xyz = np.column_stack([rr * np.cos(phi), rr * np.sin(phi), zz])
                error = float(np.max(abs(evaluate(xyz) - level)))
                if not np.isfinite(error) or error > 1e-5:
                    raise ValueError("Direct ESP check failed. Decrease the mesh spacing.")
                profile["max_error_au"] = error
            profiles.append(profile)
    return dict(
        reference="zero at infinity",
        axes="z: N to O, origin at central N",
        atoms_z_A=[-DISTANCES[0], 0, DISTANCES[1]],
        profiles=profiles,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    power = commands.add_parser("energy", help="Compare two matched CP2K single points")
    power.add_argument("plus", type=Path)
    power.add_argument("minus", type=Path)
    power.add_argument("--flipped", type=int, required=True)
    power.add_argument("--temperature", type=float, required=True)
    grid = commands.add_parser("grid", help="Generate an isolated molecular form factor")
    grid.add_argument("--basis", default="def2-tzvp")
    grid.add_argument("--xc", default="pbe0")
    grid.add_argument("--qmax", type=float, default=1.34)
    grid.add_argument("--points", type=int, default=135)
    esp = commands.add_parser("esp", help="Compute equipotential meridians from a density matrix")
    esp.add_argument("grid", type=Path)
    esp.add_argument("--basis", help="Required with legacy grids without metadata")
    esp.add_argument("--step", type=float, default=0.02)
    for cmd in [grid, esp]:
        cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "energy":
            print(
                json.dumps(
                    paired_energy(
                        args.plus, args.minus, guests_flipped=args.flipped, temperature=args.temperature
                    ),
                    indent=2,
                )
            )
        elif args.out.exists():
            parser.error("Use a new output file.")
        elif args.action == "grid":
            data = calculate_grid(basis=args.basis, xc=args.xc, qmax=args.qmax, points=args.points)
            with args.out.open("xb") as f:
                np.savez_compressed(f, **data)
            print(data["metadata"])
        else:
            mesh, evaluate = potential_grid(args.grid, basis=args.basis, step=args.step)
            result = equipotentials(mesh["r_A"], mesh["z_A"], mesh["V_au"], evaluate=evaluate)
            result["basis"] = mesh["basis"]
            with args.out.open("x", encoding="utf-8") as f:
                json.dump(result, f, indent=2, allow_nan=False)
    except (ImportError, ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
