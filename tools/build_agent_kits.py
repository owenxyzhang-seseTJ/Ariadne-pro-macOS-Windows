"""Package the review tools and both platform builds of the autonomous solver."""

import argparse
from runpy import run_path
import subprocess
from functools import lru_cache
from pathlib import Path
from shutil import copy2
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
REVIEW = "AriadnePro_Agent_macOS_arm64"
VERSION = run_path(str(ROOT / "agents/twins/shared/protocols.py"))["VERSION"]
TWINS = f"Ariadne_Pro_Twins_{VERSION}_macOS_arm64"
WINDOWS = f"Ariadne_Pro_Twins_{VERSION}_Windows_x64"
LAUNCHER = f"Ariadne_Kimi_{VERSION}.command"


@lru_cache(maxsize=1)
def tracked():
    if not (ROOT / ".git").exists():
        return None
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    return set(paths.decode("utf-8").split("\0"))


def copy(src, dst):
    source = ROOT / src
    relative = source.relative_to(ROOT)
    if source.is_symlink() or not source.resolve().is_relative_to(ROOT):
        raise ValueError(f"Unexpected linked input {relative}")
    if tracked() is not None and relative.as_posix() not in tracked():
        raise ValueError(f"Untracked build input {relative}. Build from a clean checkout.")
    dst.parent.mkdir(parents=True, exist_ok=True)
    copy2(source, dst)


def bundle(src, dst, patterns):
    for pattern in patterns:
        paths = sorted(p for p in (ROOT / src).glob(pattern) if p.is_file())
        if not paths:
            raise FileNotFoundError(f"Missing {src}/{pattern}")
        for p in paths:
            copy(p, dst / p.relative_to(ROOT / src))


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    review, twins, windows = out / REVIEW, out / TWINS, out / WINDOWS
    shared = [
        "cli.py",
        "hkl5.py",
        "demo.py",
        "example/overlap.hkl",
        "example/overlap.json",
        "example/sample.hkl",
        "example/sample.json",
        "example/SOURCE.md",
        "docs/agent.md",
        "client/package.json",
        "code/*.py",
        "code/agent.md",
        "code/live.txt",
        "indexed/*.py",
        "indexed/agent.md",
        "indexed/*.txt",
        "common/*.py",
        "shared/*.py",
        "guest/agent.md",
        "guest/live.txt",
        "guest/workflow.py",
    ]
    core = "macos/source/native/src"
    for name, target, paths in [
        (
            "review",
            review,
            [
                "ariadne-pro",
                "lib/*.py",
                "prompts/0*.txt",
                "examples/cobalt/request.json",
                *[
                    f"examples/{case}/{filename}"
                    for case in ("cobalt", "zinc-twin")
                    for filename in (
                        "case.json",
                        "observations.json",
                        "recorded.json",
                        "reserved.json",
                        "trial.cif",
                    )
                ],
            ],
        ),
        ("twins", twins, ["ariadne-twin", *shared]),
        ("twins", windows, ["ariadne-twin.cmd", *shared]),
    ]:
        platform = "windows" if target == windows else "macos"
        installer = "install_windows.ps1" if target == windows else "install.command"
        bundle("agents/" + name, target, paths + [installer, "PROMPT.txt", "requirements.txt", "README.md"])
        bundle(".", target, ["LICENSE", "LICENSE-MIT", "NOTICE.md", "LICENSING.md"])
        bundle(platform + "/source/licenses", target / "licenses", ["*.txt"])
        native = target / (core if name == "review" else "native")
        binary = (
            "_intensity_cpp.cp312-win_amd64.pyd"
            if target == windows
            else "_intensity_cpp.cpython-312-darwin.so"
        )
        bundle(
            platform + "/source/native/src",
            native,
            ["ariadne_xtal/*.py", "ariadne_xtal/cpp/*.cpp", "ariadne_xtal/" + binary],
        )
    bundle(
        ".",
        review,
        [
            "macos/ariadne-pro-env",
            "macos/source/python/src/**/*.py",
            "macos/source/experts/*.json",
            "macos/source/patches/DIALS-LICENSE",
            "macos/source/patches/dials-3.30.1-ariadne.patch",
            "macos/source/skills/ariadne-reduction/SKILL.md",
            "macos/source/skills/ariadne-reduction/scripts/*.py",
            "macos/source/skills/solve-single-crystal/**/*.md",
            "macos/source/skills/solve-single-crystal/agents/*.yaml",
            "macos/source/skills/solve-single-crystal/scripts/*.sh",
            "macos/source/skills/solve-single-crystal/scripts/*.py",
        ],
    )
    copy("RESOLUTION.zh-CN.md", review / "docs/RESOLUTION.zh-CN.md")
    copy("agents/" + LAUNCHER, out / LAUNCHER)
    for directory in (review, twins, windows):
        with ZipFile(out / (directory.name + ".zip"), "w", ZIP_DEFLATED) as archive:
            for path in sorted(directory.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(out))
    prompts = []
    for name, template, case in [
        ("HKLF4", "code/live.txt", "B01"),
        ("HKLF5", "indexed/live.txt", "B03"),
        ("Review", "indexed/review_prompt.txt", "B03"),
        ("Expanded", "indexed/expanded.txt", "B03"),
        ("ComplementaryNative", "indexed/native.txt", "B03"),
        ("Contrast", "indexed/contrast.txt", "B01"),
        ("Guest", "guest/live.txt", "B01"),
    ]:
        dest = out / f"Kimi_{name}.txt"
        text = (twins / template).read_text(encoding="utf-8").strip()
        dest.write_text(f"{text} {case}\n", encoding="utf-8")
        prompts.append(dest)
    with ZipFile(out / "Ariadne_Kimi_Unattended_macOS_arm64.zip", "w", ZIP_DEFLATED) as archive:
        for path in [
            out / LAUNCHER,
            out / (TWINS + ".zip"),
            twins / "README.md",
            twins / "PROMPT.txt",
            *prompts,
        ]:
            archive.write(path, "Ariadne_Kimi/" + path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist/agents")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new --out directory. Existing kits are preserved.")
    build(args.out)
    print(args.out.resolve())
