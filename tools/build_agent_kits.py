"""Assemble the macOS review and autonomous twin kits from the shared engine."""
import argparse
from pathlib import Path
from shutil import copy2
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
REVIEW = "AriadnePro_Agent_macOS_arm64"
TWINS = "Ariadne_Pro_Twins_2.2_macOS_arm64"
LAUNCHER = "Ariadne_Kimi_2.2.command"


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    copy2(ROOT / src, dst)


def bundle(src, dst, patterns):
    for pattern in patterns:
        paths = sorted(p for p in (ROOT / src).glob(pattern) if p.is_file())
        if not paths:
            raise FileNotFoundError(f"Missing {src}/{pattern}")
        for p in paths:
            copy(p, dst / p.relative_to(ROOT / src))


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    review, twins = out / REVIEW, out / TWINS
    core = "macos/source/native/src"
    for name, target, paths in [
        ("review", review, ["ariadne-pro", "lib/*.py", "examples/*/*.cif",
                            "examples/*/*.json", "prompts/0*.txt"]),
        ("twins", twins, ["ariadne-twin", "cli.py", "hkl5.py", "example/*.hkl",
                          "example/*.json", "example/SOURCE.md", "docs/agent.md",
                          "client/package.json", "code/*.py", "code/agent.md", "code/live.txt",
                          "indexed/*.py", "indexed/agent.md", "indexed/*.txt"]),
    ]:
        bundle("agents/" + name, target, paths + ["install.command", "PROMPT.txt",
                                                "requirements.txt", "README.md"])
        bundle(".", target, ["LICENSE", "LICENSE-MIT", "NOTICE.md", "LICENSING.md"])
        bundle("macos/source/licenses", target / "licenses", ["*.txt"])
        native = target / (core if name == "review" else "native")
        bundle(core, native, ["ariadne_xtal/*.py", "ariadne_xtal/cpp/*.cpp",
                              "ariadne_xtal/_intensity_cpp.cpython-312-darwin.so"])
    bundle(".", review, ["macos/ariadne-pro-env", "macos/source/python/src/**/*.py",
                         "macos/source/experts/*.json", "macos/source/patches/DIALS-LICENSE",
                         "macos/source/patches/dials-3.30.1-ariadne.patch",
                         "macos/source/skills/ariadne-reduction/SKILL.md",
                         "macos/source/skills/ariadne-reduction/scripts/*.py",
                         "macos/source/skills/solve-single-crystal/**/*.md",
                         "macos/source/skills/solve-single-crystal/agents/*.yaml",
                         "macos/source/skills/solve-single-crystal/scripts/*.sh",
                         "macos/source/skills/solve-single-crystal/scripts/*.py"])
    copy("RESOLUTION.zh-CN.md", review / "docs/RESOLUTION.zh-CN.md")
    copy("agents/" + LAUNCHER, out / LAUNCHER)
    for directory in (review, twins):
        with ZipFile(out / (directory.name + ".zip"), "w", ZIP_DEFLATED) as archive:
            for path in sorted(directory.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(out))
    prompts = []
    for name, template, case in [
        ("HKLF4", "code/live.txt", "B01"),
        ("HKLF5", "indexed/live.txt", "B03"),
        ("Review", "indexed/review_prompt.txt", "B03"),
    ]:
        dest = out / f"Kimi_{name}.txt"
        text = (twins / template).read_text(encoding="utf-8").strip()
        dest.write_text(f"{text} {case}\n", encoding="utf-8")
        prompts.append(dest)
    with ZipFile(out / "Ariadne_Kimi_Unattended_macOS_arm64.zip", "w", ZIP_DEFLATED) as archive:
        for path in [out / LAUNCHER, out / (TWINS + ".zip"), twins / "README.md", twins / "PROMPT.txt", *prompts]:
            archive.write(path, "Ariadne_Kimi/" + path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist/agents")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new --out directory. Existing kits are preserved.")
    build(args.out)
    print(args.out.resolve())
