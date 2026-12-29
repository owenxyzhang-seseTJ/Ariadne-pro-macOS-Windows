"""Generate synthetic data without network access or a model configuration."""

from itertools import product
import json

import numpy as np
from ariadne_xtal import Atom, Cell, Structure, calculated_intensities


def write_contrast(directory):
    directory.mkdir(parents=True, exist_ok=True)
    cell = [7.8, 8.1, 8.1, 87, 90, 90]
    atoms = [
        Atom(name + "1", name, xyz, u_iso=0.025)
        for name, xyz in [
            ("Fe", [0.115, 0.228, 0.273]),
            ("Cl", [0.338, 0.321, 0.407]),
            ("O", [0.554, 0.645, 0.366]),
        ]
    ]
    crystal = Structure(Cell(*cell), atoms, "P -1", 0.71073)
    hkl = np.array([h for h in product(range(-6, 7), repeat=3) if h > (0, 0, 0)])
    partner = hkl[:, [0, 2, 1]]
    first = calculated_intensities(crystal, hkl)
    second = calculated_intensities(crystal, partner)
    rows = []
    for i, (h, k, ia, ib) in enumerate(zip(hkl, partner, first, second)):
        # Signed domain numbers describe contributors to one recorded intensity.
        if i % 4 == 0:
            entries = [(h, 1, 0.55 * ia), (k, 2, 0.45 * ib)]
        else:
            entries = [(h, -1, 0.55 * ia + 0.45 * ib), (k, 2, 0.55 * ia + 0.45 * ib)]
        for (x, y, z), d, obs in entries:
            rows.append(f"{x:4d}{y:4d}{z:4d}{obs:8.2f}{1.0:8.2f}{d:4d}")
    (directory / "twin.hkl").write_text("\n".join(rows + ["   0   0   0"]) + "\n")
    (directory / "twin.json").write_text(
        json.dumps(
            {"sg": "P -1", "cell": cell, "formula": "Fe Cl O", "Z": 2, "wavelength": 0.71073, "hklf": 5}
        )
    )


def guest_dataset():
    """A disordered, twinned host plus a partially occupied linear molecule."""
    import copy
    from ariadne_xtal import Reflections

    host = Structure(
        Cell(11, 12, 13),
        [
            Atom("Fe1", "Fe", [0.15, 0.11, 0.08]),
            Atom("Cl1", "Cl", [0.29, 0.21, 0.07]),
            Atom("C1", "C", [0.07, 0.16, 0.24]),
            Atom("C2", "C", [0.08, 0.19, 0.22]),
            Atom("O1", "O", [0.81, 0.15, 0.08]),
            Atom("N1", "N", [0.49, 0.82, 0.93]),
        ],
        "P 1",
    )
    config = {"law": [[-1, 0, 0], [0, 1, 0], [0, 0, -1]], "disorder": {"C1": "1", "C2": "2"}}
    pose = dict(centre=[0.53, 0.49, 0.505], axis=[0.36, 0.48, 0.8], u_iso=0.13)
    hkl = np.array([h for h in product(range(-7, 8), repeat=3) if h > (0, 0, 0)])
    # Generate physical atom sites directly, independently of the guest fitter.
    crystal = copy.deepcopy(host)
    crystal.atoms[2].occupancy = 0.42
    crystal.atoms[3].occupancy = 0.58
    centre = np.array(pose["centre"])
    step = host.cell.to_fractional(pose["axis"])
    crystal.atoms.append(Atom("N0", "N", centre, 0.57, 0.13))
    for name, sign in [("A", 1), ("B", -1)]:
        crystal.atoms.append(Atom("N" + name, "N", centre - sign * 1.128 * step, 0.285, 0.13))
        crystal.atoms.append(Atom("O" + name, "O", centre + sign * 1.184 * step, 0.285, 0.13))
    power = calculated_intensities(crystal, hkl, twin_laws=[config["law"]], twin_fractions=[0.69, 0.31])
    return host, Reflections(hkl, power, np.ones(len(hkl))), config, pose


def generate(dest):
    import csv
    from ariadne_xtal.io import write_reflections, write_structure

    if dest.exists():
        raise ValueError("Choose a new demo folder.")
    dest.mkdir(parents=True)
    write_contrast(dest)
    host, obs, settings, pose = guest_dataset()
    write_structure(host, dest / "host.json")
    write_reflections(obs, dest / "observations.json")
    (dest / "host_settings.json").write_text(json.dumps(settings, indent=2))
    (dest / "fixed_pose.json").write_text(json.dumps(dict(settings, pose=pose), indent=2))
    cards = []
    with (dest / "candidates.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "series", "site", "one", "other", "label"])
        for group in ("train", "query"):
            for i in range(3 if group == "train" else 1):
                case = f"{group}{i + 1}"
                cards.append(
                    dict(
                        case=case, contacts=[f"X1 C2@{1.17 + 0.01 * i:.3f}", f"X2 Fe3@{2.10 + 0.01 * i:.3f}"]
                    )
                )
                for j, element in enumerate(("N", "O"), 1):
                    writer.writerow([case, group, j, "N", "O", element if group == "train" else ""])
    (dest / "cards.json").write_text(json.dumps(cards, indent=2))
    print(
        json.dumps(
            {
                "synthetic": True,
                "directory": str(dest),
                "guest_occupancy": 0.57,
                "twin_fractions": [0.55, 0.45],
            }
        )
    )
