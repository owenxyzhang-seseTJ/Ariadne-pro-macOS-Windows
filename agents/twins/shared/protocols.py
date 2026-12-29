"""Versioned search plans frozen into each independent twin job."""

from dataclasses import dataclass
from pathlib import Path
import json
import os
import shutil

VERSION = "2.3.1"


@dataclass(frozen=True)
class Protocol:
    arms: str
    budget: int
    script: str
    description: str
    first: str = ""

    def available(self, external):
        return "R" if self.first == "R" and not external else self.arms


DIRECT = (
    "A terminal indices, I isolated spots, D deconvolved direct search, "
    "P heavy substructure, J projection onto measured sums, "
    "F floating origin or charge flipping."
)
PROTOCOLS = {
    "standard": Protocol("AIDPJF", 3, "search5.py", DIRECT),
    "expanded": Protocol("AIDPJF", 6, "search5.py", DIRECT, "F"),
    "complementary": Protocol(
        "RSHUT",
        5,
        "new_phases.py",
        "R native phasing on regularized non-negative work estimates. "
        "Optional local SHELXT starting coordinates from S multiplicative estimates, "
        "H regularized estimates, U isolated spots or T terminal indices.",
        "R",
    ),
    "contrast": Protocol(
        "DEG",
        3,
        "contrast.py",
        "D estimate reciprocal pseudosymmetry from work intensities, then relax the "
        "constraint while projecting mixed amplitudes. E and G use disjoint seed blocks.",
        "D",
    ),
}


def external_program():
    configured = os.environ.get("ARIADNE_SHELXT")
    return shutil.which(configured or "shelxt")


def configure(directory, manifest, protocol, *, starts=None, iterations=None, workers=None, external=False):
    """Validate all experimental parameters before a job becomes visible."""
    indexed = manifest.get("hklf") == 5
    if protocol != "standard" and not indexed:
        raise ValueError("Only HKLF 5 supports additional search protocols.")
    if external and protocol != "complementary":
        raise ValueError("--external requires the complementary protocol.")
    if external and not external_program():
        raise ValueError("Set ARIADNE_SHELXT or put your local SHELXT executable on PATH.")
    if protocol != "contrast" and any(x is not None for x in (starts, iterations, workers)):
        raise ValueError("--starts, --iterations and --workers apply to contrast only.")
    result = {"protocol": protocol, "kit_version": VERSION}
    if not indexed:
        return result
    plan = PROTOCOLS[protocol]
    arms = plan.available(external)
    result.update(branches=arms, budget=min(plan.budget, len(arms)), first=plan.first, external=external)
    if protocol == "contrast":
        import gemmi

        meta = json.loads((directory / "study" / manifest["case"] / "input.json").read_text())
        if (
            meta["domains"] != 2
            or gemmi.SpaceGroup(meta["sg"]).number != 2
            or any(n % 2 for n in meta["counts"].values())
        ):
            raise ValueError("Contrast requires two domains, P -1 and even whole-cell element counts.")
        for key, value, limit in (
            ("starts", starts, 864),
            ("iterations", iterations, 5000),
            ("workers", workers, 64),
        ):
            if value is not None and not 1 <= value <= limit:
                raise ValueError(f"{key} must be in 1..{limit}.")
        result["contrast"] = {
            "starts": starts or 864,
            "workers": workers or 4,
            "cycles": {k: iterations or v for k, v in zip("DEG", (288, 420, 196))},
        }
    return result


def settings(base):
    manifest = json.loads((Path(base) / "manifest.json").read_text())
    plan = PROTOCOLS[manifest.get("protocol", "standard")]
    arms = plan.available(manifest.get("external", False))
    return plan, arms, min(len(arms), plan.budget)
