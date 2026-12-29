"""Paired validation of a weak-reflection cutoff on a common holdout.

Compare two pre-fitted models, or refine a common start twice on the work
observations. The weak and strong contributions use the same full audit
denominator and therefore add to the total change in R1.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from .io import read_structure, read_reflections
from .model import Reflections
from .scattering import structure_factors
from .refinement import _reflection_keys, refine


def coverage(cell, obs, threshold=2.0):
    """Count non-positive and subthreshold observations by resolution quartile."""
    if threshold <= 0 or not np.isfinite(threshold):
        raise ValueError("Choose a positive I/sigma cutoff.")
    ratio = obs.intensity / obs.sigma
    order = np.argsort(cell.stol_sq(obs.hkl), kind="stable")
    counts = []
    for index, indices in enumerate(np.array_split(order, min(4, len(obs.hkl))), 1):
        r = ratio[indices]
        counts.append(
            dict(
                quartile=index,
                n=len(r),
                nonpositive=int((r <= 0).sum()),
                positive_subthreshold=int(((r > 0) & (r < threshold)).sum()),
                retained=int((r >= threshold).sum()),
            )
        )
    return counts


def contrasts(fo, ratio, full, cut, *, groups=None, threshold=2.0, draws=10000, seed=17026):
    """Paired ΔR1 = uncut minus cutoff. Resample whole orbits when repeated."""
    fo, ratio, full, cut = [np.asarray(a, float) for a in (fo, ratio, full, cut)]
    if (
        fo.ndim != 1
        or any(x.shape != fo.shape for x in (ratio, full, cut))
        or not np.isfinite([fo, ratio, full, cut]).all()
        or np.any(fo < 0)
        or fo.sum() <= 0
        or np.any(full < 0)
        or np.any(cut < 0)
        or draws <= 0
        or threshold <= 0
        or not np.isfinite(threshold)
    ):
        raise ValueError("Invalid amplitudes, ratios or bootstrap settings.")
    if groups is None:
        groups = np.arange(len(fo))
    if len(groups) != len(fo):
        raise ValueError("One orbit ID per audit observation is required.")
    # Preserve first-occurrence order for reproducible replay of pre-merged rows.
    lookup = {}
    index = np.array([lookup.setdefault(group, len(lookup)) for group in groups])
    denom = np.bincount(index, fo)
    delta = abs(fo - full) - abs(fo - cut)
    bands = {"weak": ratio < threshold, "strong": ratio >= threshold, "all": np.ones(len(fo), bool)}
    grouped = np.stack([np.bincount(index, delta * mask) for mask in bands.values()])
    rng = np.random.default_rng(seed)
    samples = []
    chunk = max(1, min(200, 1000000 // len(denom)))
    for first in range(0, draws, chunk):
        selected = rng.integers(0, len(denom), (min(chunk, draws - first), len(denom)))
        totals = denom[selected].sum(axis=1)
        good = totals > 0
        samples.append((grouped[:, selected].sum(axis=2)[:, good] / totals[good]).T)
    samples = np.concatenate(samples)
    if not len(samples):
        raise ValueError("No positive audit denominator in paired draws.")
    return {
        name: dict(
            n=int(mask.sum()),
            contribution=float(row.sum() / fo.sum()),
            ci95=np.quantile(samples[:, i], [0.025, 0.975]).tolist(),
            valid_draws=len(samples),
        )
        for i, ((name, mask), row) in enumerate(zip(bands.items(), grouped))
    }


def compare(work, audit, uncut, cut=None, *, threshold=2.0, draws=10000):
    """Fit both scales on their own work data, never on the held-out measurements."""
    if cut is not None and (
        uncut.cell != cut.cell
        or {op.triplet() for op in uncut.operations} != {op.triplet() for op in cut.operations}
    ):
        raise ValueError("Use the same unit cell and space-group setting for both models.")
    if work.free_flags is not None and work.free_flags.any():
        raise ValueError("Separate the flagged observations from work before fitting.")
    work_keys = set(_reflection_keys(uncut, work.hkl))
    audit_keys = _reflection_keys(uncut, audit.hkl)
    if work_keys.intersection(audit_keys):
        raise ValueError("Work and audit share a symmetry or Friedel orbit.")
    report = dict(
        coverage=coverage(uncut.cell, work, threshold),
        threshold=threshold,
        protocol="paired_refinement" if cut is None else "pre_fitted",
        audit_orbits=len(set(audit_keys)),
    )
    keep = work.intensity >= threshold * work.sigma
    if not keep.any():
        raise ValueError("The cutoff removes every work observation.")
    fo = np.sqrt(audit.intensity.clip(0))
    predictions = []
    for label, model, mask in [
        ("uncut", uncut, np.ones(len(work.hkl), bool)),
        ("cut", cut if cut is not None else uncut, keep),
    ]:
        subset = Reflections(work.hkl[mask], work.intensity[mask], work.sigma[mask])
        if cut is None:
            result = refine(copy.deepcopy(model), subset)
            if not result.success:
                raise RuntimeError(f"{label} work refinement did not converge.")
            model = result.structure
        calc = abs(structure_factors(model, subset.hkl))
        obs = np.sqrt(subset.intensity.clip(0))
        if calc @ calc <= 0 or obs @ calc <= 0 or not fo.sum():
            raise ValueError("Insufficient scattering for paired comparison.")
        scale = float((obs @ calc) / (calc @ calc))
        pred = scale * abs(structure_factors(model, audit.hkl))
        report[label] = dict(
            work=int(mask.sum()), work_scale=scale, audit_R1=float(abs(fo - pred).sum() / fo.sum())
        )
        predictions.append(pred)
    report["uncut_minus_cut"] = contrasts(
        fo, audit.intensity / audit.sigma, *predictions, groups=audit_keys, threshold=threshold, draws=draws
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "structure", type=Path, help="Common starting model, or pre-fitted uncut model with --cut-model"
    )
    parser.add_argument("--cut-model", type=Path, help="Pre-fitted result from filtered work observations")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args(argv)
    try:
        summary = compare(
            read_reflections(args.work),
            read_reflections(args.audit),
            read_structure(args.structure),
            read_structure(args.cut_model) if args.cut_model else None,
            threshold=args.threshold,
            draws=args.draws,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
