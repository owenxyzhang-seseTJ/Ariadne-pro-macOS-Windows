"""Ariadne k-NN: rank masked light-atom sites using independent crystal series.

The standard Euclidean 5-NN rule operates on contact cards. Distances and
metal indicators are interleaved. Training order resolves distance ties,
and the supplied site order resolves equal votes.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re

import gemmi
import numpy as np


def contact_vector(entries):
    """Encode up to five ordered 'atom@distance' contacts, with distances in Å."""
    vector = []
    for token in entries[:5]:
        atom, _, raw = token.partition("@")
        match = re.fullmatch(r"([A-Z][a-z]?)[0-9]*", atom)
        if not match or not raw:
            raise ValueError("Expected contacts such as C3@1.452 or X1@1.263.")
        symbol = match[1]
        element = gemmi.Element(symbol)
        if symbol != "X" and (not element.atomic_number or element.name != symbol):
            raise ValueError(f"Unknown contact element: {symbol}")
        distance = float(raw)
        if not np.isfinite(distance) or distance <= 0:
            raise ValueError("Contact distances must be finite and positive.")
        vector.extend([distance, 0.4 if symbol != "X" and element.is_metal else 0.0])
    return vector + [3.1, 0.0] * (5 - len(vector) // 2)


def features(cards):
    """Read anonymized contact cards. X indices are one-based candidate IDs."""
    result = {}
    seen = set()
    for card in cards:
        case = card["case"]
        if not case or case in seen:
            raise ValueError("Expected one contact card per case.")
        seen.add(case)
        for line in card["contacts"]:
            if not line.strip():
                continue
            name, *entries = line.split()
            if not re.fullmatch(r"X[1-9][0-9]*", name):
                continue
            key = case, int(name[1:])
            if key in result:
                raise ValueError(f"Duplicate site {key}")
            result[key] = contact_vector(entries)
    return result


def rank_sites(cards, rows):
    """Perform leave-one-series-out voting. With unlabelled rows, rank only series containing queries.

    Each row gives id, series, site, one, other, and an optional training label.
    The two possible identities are explicit element symbols. No target, residual
    or reference coordinates are used to construct the query feature vectors.
    """
    rows = list(rows)
    if not rows:
        raise ValueError("Supply candidate rows.")
    vectors = features(cards)
    identities = {}
    keys = []
    labels = []
    groups = []
    for row in rows:
        case = row["id"]
        group, one, other = row["series"], row["one"], row["other"]
        if not case or not group or one == other or not {one, other} <= {"C", "N", "O", "F"}:
            raise ValueError("Use two distinct light elements and nonempty id and series.")
        spec = (group, one, other)
        if identities.setdefault(case, spec) != spec:
            raise ValueError("Inconsistent series or identities for a crystal.")
        key = (case, int(row["site"]))
        if key not in vectors:
            raise ValueError(f"Missing masked contacts for site {key}")
        label = row.get("label") or ""
        if label and label not in (one, other):
            raise ValueError(f"Invalid label at {key}")
        labels.append(label)
        groups.append(group)
        keys.append(key)
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate candidate row.")
    matrix = np.array([vectors[key] for key in keys], dtype=float)
    details = []
    by_case = {}
    groups = np.asarray(groups)
    labels = np.asarray(labels)
    predict_only = set(groups[labels == ""])
    for index, (case, site) in enumerate(keys):
        group, one, other = identities[case]
        if predict_only and group not in predict_only:
            continue
        available = np.flatnonzero((groups != group) & np.isin(labels, (one, other)))
        if len(available) < 5:
            raise ValueError(f"Need five eligible out-of-series neighbours for {case}.")
        distance = np.linalg.norm(matrix[available] - matrix[index], axis=1)
        order = np.argsort(distance, kind="stable")[:5]
        neighbours = available[order]
        votes = int(np.sum(labels[neighbours] == one))
        details.append(
            dict(
                id=case,
                site=site,
                series=group,
                features=matrix[index].tolist(),
                neighbours=[
                    dict(id=keys[j][0], site=keys[j][1], label=str(labels[j]), distance=float(d))
                    for j, d in zip(neighbours, distance[order])
                ],
                minority_votes=votes,
            )
        )
        by_case.setdefault(case, []).append((site, votes))
    ranking = {
        case: [site for site, _ in sorted(values, key=lambda t: -t[1])] for case, values in by_case.items()
    }
    return {"ranking": ranking, "sites": details}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cards", type=Path, help="Contact cards in JSON")
    parser.add_argument("candidates", type=Path, help="CSV columns id,series,site,one,other,label")
    parser.add_argument("--out", type=Path, help="New JSON file; default is standard output")
    args = parser.parse_args(argv)
    try:
        with args.candidates.open(encoding="utf-8-sig", newline="") as f:
            result = rank_sites(json.loads(args.cards.read_text(encoding="utf-8")), csv.DictReader(f))
        text = json.dumps(result, indent=2, allow_nan=False)
        if args.out:
            with args.out.open("x", encoding="utf-8") as f:
                print(text, file=f)
        else:
            print(text)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
