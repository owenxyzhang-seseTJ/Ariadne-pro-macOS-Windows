"""End-to-end regression for P1 twin assembly and orbit-separated validation."""
import json
import sys

import numpy as np
import pytest

from ariadne_xtal import twin_search
from ariadne_xtal.io import write_reflections
from ariadne_xtal.model import Atom, Cell, Reflections, Structure
from ariadne_xtal.scattering import calculated_intensities


def test_twin_search_recovers_domain_mixture(tmp_path, monkeypatch):
    cell = Cell(9, 10, 11)
    crystal = Structure(cell, [
        Atom("Fe1", "Fe", [.12, .23, .34]), Atom("O1", "O", [.31, .51, .14]),
        Atom("Cl1", "Cl", [.85, .36, .62]), Atom("N1", "N", [.25, .19, .41]),
    ])
    law = np.diag([1, -1, -1])
    h = np.array(list(np.ndindex((13, 13, 13)))) - 6
    h = h[np.any(h != 0, axis=1)]
    intensity = calculated_intensities(crystal, h, scale=1.5, twin_laws=[law],
                                       twin_fractions=[.63, .37])
    source, out = tmp_path / "input.json", tmp_path / "fit"
    write_reflections(Reflections(h, intensity, np.full(len(h), 5.)), source)
    monkeypatch.setattr(sys, "argv", [
        "twin_search", str(source), "--cell", "9", "10", "11", "90", "90", "90",
        "--law", *map(str, law.ravel()), "--elements", "Fe", "Cl", "N", "O",
        "--wavelength", "0.71073", "--out", str(out),
    ])
    assert twin_search.main() == 0
    fit = json.loads((out / "fit.json").read_text())
    assert min(fit["fractions"]) == pytest.approx(.37, abs=1e-5)
    assert fit["audit_rmse_sigma"] < 1e-4
    assert (out / "model.cif").stat().st_size > 0
    with np.load(out / "split.npz") as split:
        assignments = dict(zip(map(tuple, split["hkl"]), split["role"]))
    assert set(assignments.values()) == {"work", "selection", "audit"}
    for v in h:
        assert assignments[tuple(v)] == assignments[tuple(-v)] == assignments[tuple(law @ v)]
