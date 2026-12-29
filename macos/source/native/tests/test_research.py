"""Numerical and evidence-separation regressions for the research commands."""

import json
from itertools import product

import numpy as np
import pytest

from ariadne_xtal import Atom, Cell, Reflections, Structure, structure_factors
from ariadne_xtal.cli import main
from ariadne_xtal.guest import GuestModel, guest_factors, grouped_delta
from ariadne_xtal.io import write_reflections, write_structure, read_structure
from ariadne_xtal.neighbours import contact_vector, rank_sites
from ariadne_xtal.quantum import MolecularGrid, cp2k_energy, equipotentials, paired_energy
from ariadne_xtal.weak import compare, coverage, contrasts


def test_masked_votes_exclude_series_and_preserve_ties(tmp_path):
    cards = []
    rows = []
    for group in ("A", "B"):
        for i in range(3):
            code = group + str(i)
            cards.append(dict(case=code, contacts=["X1 Fe3@2.100 X2@1.410", "X2 C2@1.155"]))
            for site, label in [(1, "N"), (2, "O")]:
                rows.append(dict(id=code, series=group, site=site, one="N", other="O", label=label))
    result = rank_sites(cards, rows)
    assert all(rank == [1, 2] for rank in result["ranking"].values())
    assert result["sites"][0]["features"] == [2.1, 0.4, 1.41, 0.0, 3.1, 0.0, 3.1, 0.0, 3.1, 0.0]
    assert [v["id"] for v in result["sites"][0]["neighbours"]] == ["B0", "B1", "B2", "B0", "B1"]
    assert all(other["id"][0] != row["series"] for row in result["sites"] for other in row["neighbours"])
    for row in rows[:6]:
        row["label"] = ""
    assert list(rank_sites(cards, rows)["ranking"]) == ["A0", "A1", "A2"]
    with pytest.raises(ValueError, match="five"):
        rank_sites(cards, rows[:-2])
    with pytest.raises(ValueError, match="series"):
        rank_sites(cards, [*rows, dict(rows[0], series="C")])
    with pytest.raises(ValueError, match="positive"):
        contact_vector(["Fe2@nan"])


def test_energy_validation_and_normalization(tmp_path, capsys):
    def single(energy):
        return f" *** SCF run converged in 35 steps ***\n ENERGY| Total FORCE_EVAL ( QS ) energy [a.u.]:  {energy}\n PROGRAM ENDED AT 00:00\n"

    a, b = tmp_path / "plus.out", tmp_path / "minus.out"
    a.write_text(single("-1000.0005"))
    b.write_text(single("-1000.0000"))
    result = paired_energy(a, b, guests_flipped=2, temperature=170)
    assert result["plus_minus_kJ_mol_guest"] == pytest.approx(-0.65637490975)
    assert result["abs_delta_over_RT"] == pytest.approx(0.65637490975 / (0.008314462618 * 170))
    assert main(["quantum", "energy", str(a), str(b), "--temperature", "170", "--flipped", "2"]) == 0
    assert json.loads(capsys.readouterr().out) == result
    with pytest.raises(ValueError, match="distinct"):
        paired_energy(a, a, guests_flipped=1, temperature=298)
    for text in [
        single("-1.0") * 2,
        single("-1.0") + "ABORT",
        single("-1.0").replace("PROGRAM ENDED", "INCOMPLETE"),
        single("-1.0").replace("converged", "NOT converged"),
        single("NaN"),
    ]:
        b.write_text(text)
        with pytest.raises(ValueError):
            cp2k_energy(b)


def test_form_factor_grid_and_axial_surface():
    q = np.linspace(0, 2, 31)
    x, z = np.meshgrid(q, q, indexing="ij")
    F = 22 - 2 * x**2 - z**2 + 0.15j * z
    grid = MolecularGrid(q, F)
    assert grid(0.2, -0.7) == pytest.approx(grid(0.2, 0.7).conjugate())
    with pytest.raises(ValueError, match="resolution"):
        grid(0.2, 2.5)
    with pytest.raises(ValueError, match="22"):
        MolecularGrid(q, F + 1.0)
    # A spherical Gaussian has a known radius at a given potential level.
    r = np.linspace(0, 3, 101)
    z = np.linspace(-3, 3, 201)
    v = np.exp(-(r[:, None] ** 2) - z**2)
    profiles = equipotentials(r, z, v, levels=[np.exp(-1.0)])["profiles"]
    assert len(profiles) == 1
    p = profiles[0]
    np.testing.assert_allclose(np.hypot(p["r_A"], p["z_A"]), 1.0, atol=2e-6)
    with pytest.raises(ValueError, match="enclose"):
        equipotentials(r, z, v, levels=[1e-8])


def test_guest_matches_symmetry_expanded_independent_atoms():
    host = Structure(Cell(10, 11, 12, 90, 107, 90), [], "P 1 21/c 1")
    pos = np.array([0.33, 0.45, 0.17])
    axis = np.array([0.36, 0.48, 0.80])
    h = np.array(list(product(range(-4, 5), repeat=3)))
    disp = {"N": [0.05, 0.03], "O": [0.02, 0.07]}
    f = guest_factors(host, h, pos, axis, 0.1, dispersion=disp)
    for i, (el, offset) in enumerate([("N", -1.128), ("N", 0), ("O", 1.184)]):
        fp, fpp = disp[el]
        host.atoms.append(
            Atom(
                el + str(i),
                el,
                pos + host.cell.to_fractional(offset * axis),
                u_iso=0.1,
                f_prime=fp,
                f_double_prime=fpp,
            )
        )
    np.testing.assert_allclose(f, structure_factors(host, h), atol=1e-10)
    with pytest.raises(ValueError, match="special position"):
        guest_factors(host, h, [0, 0, 0], axis, 0.1)


def test_work_only_guest_fit_and_dual_export(tmp_path):
    host = Structure(
        Cell(11, 12, 13), [Atom("Ca1", "Ca", [0.21, 0.34, 0.17]), Atom("Cl1", "Cl", [0.29, 0.19, 0.36])]
    )
    h = np.array([v for v in product(range(-5, 6), repeat=3) if v != (0, 0, 0)])
    obs = Reflections(h, np.ones(len(h)), np.ones(len(h)))
    pose = {"centre": [0.5, 0.6, 0.51], "axis": [0.36, 0.48, 0.8], "u_iso": 0.13}
    problem = GuestModel(host, obs)
    p = dict(host_A=0.5, twin_fraction=0.0, plus_fraction=0.5, occupancy=0.46)
    y = problem.amplitudes(p, problem.pair(pose)) ** 2
    problem = GuestModel(host, Reflections(h, y, obs.sigma))
    report = problem.evaluate(pose, draws=101)
    dual = report["models"]["dual"]
    assert dual["parameters"]["occupancy"] == pytest.approx(0.46, abs=1e-6)
    assert dual["audit"]["R1"] < 1.0e-7
    for name in ("plus", "minus", "separate_plus", "separate_minus", "free"):
        assert "audit" not in report["models"][name]
    for name in ("plus", "minus"):
        for key in ("scale", "occupancy", "twin_fraction", "host_A"):
            assert report["models"][name]["parameters"][key] == dual["parameters"][key]
    changed = y.copy()
    changed[problem.partition()["roles"] == "audit"] *= 4.0
    altered = GuestModel(host, Reflections(h, changed, obs.sigma)).evaluate(pose, draws=101)
    assert altered["models"]["dual"]["parameters"] == dual["parameters"]
    assert altered["models"]["dual"]["audit"]["R1"] == pytest.approx(0.5, abs=1e-6)
    assert altered["selection_plus_minus"] == report["selection_plus_minus"]
    write_structure(host, tmp_path / "host.json")
    write_reflections(problem.obs, tmp_path / "reflections.json")
    (tmp_path / "config.json").write_text(json.dumps({"pose": pose}))
    out = tmp_path / "analysis"
    assert (
        main(
            [
                "guest",
                str(tmp_path / "host.json"),
                str(tmp_path / "reflections.json"),
                str(tmp_path / "config.json"),
                "--draws",
                "101",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    model = read_structure(out / "model.json")
    np.testing.assert_allclose(abs(structure_factors(model, h)) ** 2, y, atol=2e-5)
    assert len(read_structure(out / "model.cif").atoms) == len(host.atoms) + 5
    assert len(host.atoms) == 2


def test_grouped_bootstrap_and_weak_denominator():
    f = np.array([1.0, 2.0, 3.0, 4.0])
    g = np.array([0, 0, 1, 1])
    paired = grouped_delta(f, f, f + np.array([1, 2, 0, 0]), g, draws=251)
    assert paired["groups"] == 2 and paired["delta_R1"] == pytest.approx(0.3)
    assert paired["ci95"] == pytest.approx([0.0, 1.0])
    bands = contrasts(f, [0.0, 1.99, 2.0, 3.0], f + 1, f, groups=g, draws=251)
    assert bands["weak"]["n"] == 2
    assert bands["weak"]["contribution"] == pytest.approx(0.2)
    assert bands["strong"]["contribution"] == pytest.approx(0.2)
    assert bands["all"]["contribution"] == pytest.approx(0.4)


def test_cutoff_preserves_signed_intensities_and_blocks_friedel_leakage():
    host = Structure(Cell(10, 10, 10), [Atom("C1", "C", [0.31, 0.19, 0.06])])
    h = np.array([[i, 0, 0] for i in range(1, 13)])
    obs = Reflections(
        h, np.array([-1.0, 0.0, 0.2, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 9.0, 10.0, 11.0]), np.ones(len(h))
    )
    counts = coverage(host.cell, obs)
    assert sum(t["nonpositive"] for t in counts) == 2
    assert sum(t["retained"] for t in counts) == 8
    with pytest.raises(ValueError, match="Friedel"):
        compare(obs, Reflections(-h, obs.intensity, obs.sigma), host, host)
    audit = Reflections(h[:, [1, 0, 2]], obs.intensity, obs.sigma)
    result = compare(obs, audit, host, host, draws=199)
    assert result["uncut"]["work"] == 12
    assert result["cut"]["work"] == 8
    assert result["uncut_minus_cut"]["all"]["contribution"] == pytest.approx(
        result["uncut"]["audit_R1"] - result["cut"]["audit_R1"]
    )
