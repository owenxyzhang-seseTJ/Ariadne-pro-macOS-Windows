"""Locate linear guests without guest coordinates, using work amplitudes only."""

from __future__ import annotations

from itertools import product
import numpy as np
from scipy.fft import fftn, next_fast_len
from scipy.ndimage import maximum_filter, map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .guest import GuestModel
from .quantum import DISTANCES
from .scattering import atomic_form_factor
from .symmetry import operation_parts, unique_sites


def _tree(cell, sites, cutoff):
    """Include periodic images reaching the unit cell even in skew settings."""
    extents = np.maximum(1, np.ceil(cutoff * np.linalg.norm(cell.reciprocal, axis=0)).astype(int))
    offsets = np.asarray(list(product(*(range(-n, n + 1) for n in extents))))
    points = np.asarray(sites).reshape(-1, 3) % 1
    return cKDTree(cell.to_cartesian((points + offsets[:, None, :]).reshape(-1, 3)))


def _work_model(problem, work):
    # Do not use selection data to size the FFT or seed the search.
    from .model import Reflections

    obs = problem.obs
    return GuestModel(
        problem.host,
        Reflections(obs.hkl[work], obs.intensity[work], obs.sigma[work]),
        law=problem.law,
        disorder=problem.disorder,
        dispersion=problem.dispersion,
    )


def difference_map(model, weights, *, size=88, u_iso=0.07):
    """Return the host-based work gradient map with the mixed-intensity derivative."""
    h = model.h
    work = np.ones(len(model.fo), bool)
    params, pred = model.fit((0.0, 0.0), "empty", work, weights=weights)
    common, a, b = model.parts
    fractions = (
        np.array([1.0])
        if model.law is None
        else np.array([1 - params["twin_fraction"], params["twin_fraction"]])
    )
    factors = common + a * params["host_A"] + b * (1 - params["host_A"])
    if params["scale"] <= 0:
        raise ValueError("No positive scale for the empty host.")
    residual = (model.fo - pred) / np.maximum(pred / params["scale"], 1.0e-5) * weights**2
    q2 = 4 * model.host.cell.stol_sq(h)
    coeff = np.repeat(fractions, len(work)) * factors * np.tile(residual, len(fractions))
    coeff *= atomic_form_factor("N", q2 / 4) * np.exp(-2 * np.pi**2 * u_iso * q2)
    ops = [operation_parts(op) for op in model.host.operations]
    limit = max(int(abs(h @ r).max()) for r, _ in ops)
    size = next_fast_len(max(size, 2 * limit + 1))
    if size > 320:
        raise ValueError("Use a coarser resolution cut for the guest-search map.")
    spectrum = np.zeros((size,) * 3, complex)
    for rotation, translation in ops:
        idx = tuple((np.rint(h @ rotation).astype(int) % size).T)
        np.add.at(spectrum, idx, coeff * np.exp(-2j * np.pi * (h @ translation)))
    density = fftn(spectrum, overwrite_x=True).real
    sd = density.std()
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("No usable host residual in the work map.")
    return density / sd, params


def _axis(elevation, azimuth):
    return np.array(
        [np.cos(elevation) * np.cos(azimuth), np.sin(elevation), np.cos(elevation) * np.sin(azimuth)]
    )


def _refine(model, weights, host_fit, c, v, u):
    cell = model.host.cell
    x = np.r_[cell.to_cartesian(c), np.arcsin(v[1]), np.arctan2(v[2], v[0])]
    work = np.ones(len(model.fo), bool)
    initial = np.r_[x, 0.42, host_fit["host_A"], host_fit["twin_fraction"]]

    def pose(z):
        axis = _axis(*z[3:5])
        return dict(
            centre=cell.to_fractional(z[:3]).tolist(),
            axis=(axis if axis[1] >= 0 else -axis).tolist(),
            u_iso=u,
        )

    def residual(z):
        params = dict(occupancy=z[5], host_A=z[6], twin_fraction=z[7], plus_fraction=0.5)
        amp = model.amplitudes(params, model.pair(pose(z)))
        scale = (amp * weights**2) @ model.fo / max((amp * weights**2) @ amp, 1.0e-12)
        return (scale * amp - model.fo) * weights

    bound = np.r_[[0.85] * 3, 1.55, 3.14]
    result = least_squares(
        residual,
        initial,
        bounds=(np.r_[x - bound, [0] * 3], np.r_[x + bound, [1] * 3]),
        max_nfev=45,
        ftol=3.0e-8,
    )
    final = pose(result.x)
    params, _ = model.fit(model.pair(final), "dual", work, weights=weights)
    return final, params, bool(result.success)


def locate(problem, work, *, method="robust", limit=4, samples=1200, size=88, clearance=2.55, u_iso=0.13):
    """Find pore maxima, screen Fibonacci directions and refine rigid N2O poses."""
    if not 1 <= limit <= 12 or samples < 8 or clearance <= 0:
        raise ValueError("Invalid seed count, orientation sample count or clearance.")
    model = _work_model(problem, work)
    host = model.host
    cell = host.cell
    mask = np.ones(len(model.fo), bool)
    weights = model.work_weights((0.0, 0.0), mask, method)
    density, host_fit = difference_map(model, weights, size=size)
    N = density.shape[0]
    maxima = np.argwhere(density == maximum_filter(density, size=5, mode="wrap"))
    sites = [
        pos
        for atom in host.atoms
        if atom.element not in ("H", "D") and atom.occupancy > 0
        for pos, _ in unique_sites(host, atom)
    ]
    obstacle = _tree(cell, sites, max(clearance, 2.6))
    seeds = []
    occupied = None
    for centre in maxima[np.argsort(-density[tuple(maxima.T)], kind="stable")] / N:
        point = cell.to_cartesian(centre)
        if obstacle.query(point)[0] < max(2.6, clearance) or (occupied and occupied.query(point)[0] < 1.25):
            continue
        seeds.append(centre)
        positions = [np.asarray(op.apply_to_xyz(c.tolist())) for op in host.operations for c in seeds]
        occupied = _tree(cell, positions, 1.25)
        if len(seeds) >= 12:
            break
    y = (np.arange(samples) + 0.5) / samples
    az = np.arange(samples) * np.pi * (3 - np.sqrt(5))
    axes = np.column_stack([np.sqrt(1 - y * y) * np.cos(az), y, np.sqrt(1 - y * y) * np.sin(az)])
    # Whole rigid-body clearance, including both end orientations.
    ends = np.array([-DISTANCES[0], 0, DISTANCES[1]])

    def clearance_at(c, v):
        coords = c + cell.to_fractional(
            np.array([-DISTANCES[1], -DISTANCES[0], 0, *DISTANCES])[:, None] * v[..., None, :]
        )
        return obstacle.query(cell.to_cartesian(coords % 1))[0].min(axis=-1)

    ranked = []
    spline = None
    for c in seeds:
        coords = c + cell.to_fractional(ends[:, None] * axes[:, None, :])
        if spline is None:
            # Use the same interpolated map for every candidate centre.
            from scipy.ndimage import spline_filter

            spline = spline_filter(density, mode="grid-wrap")
        score = map_coordinates(
            spline, (coords * N).transpose(2, 0, 1), mode="grid-wrap", prefilter=False
        ).sum(axis=1)
        score[clearance_at(c, axes) < clearance] = -np.inf
        if score.max() > 0:
            ranked.append((float(score.max()), c, axes[score.argmax()]))
    results = []
    for score, c, v in sorted(ranked, key=lambda item: -item[0]):
        # Unconstrained poses are defined on general orbits.
        try:
            pose, params, converged = _refine(model, weights, host_fit, c, v, u_iso)
        except ValueError as exc:
            if "special position" not in str(exc):
                raise
            continue
        distance = float(clearance_at(np.array(pose["centre"]), np.array(pose["axis"])))
        # Several map maxima may relax to the same site. Compare complete
        # space-group orbits and both axial signs before presenting candidates.
        repeated = False
        for previous in results:
            prior = previous["pose"]
            for op in host.operations:
                rotation, translation = operation_parts(op)
                shift = rotation @ np.asarray(pose["centre"]) + translation - prior["centre"]
                displacement = cell.to_cartesian(cell.minimum_image(shift))
                direction = cell.to_cartesian(rotation @ cell.to_fractional(pose["axis"]))
                if np.linalg.norm(displacement) < 0.05 and abs(direction @ prior["axis"]) > 0.999:
                    repeated = True
                    break
            if repeated:
                break
        if repeated:
            continue
        results.append(
            dict(pose=pose, parameters=params, seed_score=score, nearest_host_A=distance, converged=converged)
        )
        if len(results) >= limit:
            break
    return results
