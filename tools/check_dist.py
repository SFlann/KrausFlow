"""Check one release directory against this checkout. Requires Python 3.11+."""

import argparse
import re
import tarfile
from email import policy
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

import tomllib

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
VERSION = PROJECT["version"]
STEM = f"krausflow-{VERSION}"
LICENSE = (ROOT / "LICENSE").read_bytes()
BINDING = (ROOT / "python/krausflow/__init__.py").read_bytes()
PLATFORMS = {
    "linux": r"manylinux[\d_]+_x86_64",
    "macos": r"macosx_\d+_\d+_arm64",
    "windows": r"win_amd64",
}


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def check_metadata(raw, filename):
    metadata = BytesParser(policy=policy.default).parsebytes(raw)
    expected = {
        "Name": "krausflow",
        "Version": VERSION,
        "License-Expression": "MIT",
        "License-File": "LICENSE",
        "Requires-Python": PROJECT["requires-python"],
    }
    for key, value in expected.items():
        require(metadata[key] == value, f"{filename}: unexpected {key} = {metadata[key]!r}")
    description = (ROOT / PROJECT["readme"]).read_bytes().strip()
    require(
        metadata.get_payload(decode=True).strip() == description, f"{filename}: stale description"
    )


def check_source(path):
    # Only the core, bindings and their tests belong in a source release.
    files = {
        ".gitignore",
        "LICENSE",
        "README.md",
        "pyproject.toml",
        "Project.toml",
        "CMakeLists.txt",
        "docs/pypi.md",
        "deps/build.jl",
        "python/krausflow/__init__.py",
    }
    for pattern in (
        "include/krausflow/*.h*",
        "src/*.cpp",
        "src/*.jl",
        "test/*.jl",
        "tests/*.py",
        "tests/*.cpp",
    ):
        files.update(p.relative_to(ROOT).as_posix() for p in ROOT.glob(pattern))
    with tarfile.open(path) as archive:
        members = {entry.name for entry in archive if entry.isfile()}
        expected = {f"{STEM}/{name}" for name in files | {"PKG-INFO"}}
        require(members == expected, f"Unexpected source contents: {members ^ expected}")
        for name in files:
            data = archive.extractfile(f"{STEM}/{name}").read()
            require(data == (ROOT / name).read_bytes(), f"Stale source file: {name}")
        check_metadata(archive.extractfile(f"{STEM}/PKG-INFO").read(), path.name)


def check_wheel(path):
    name, version, python, abi, tags = path.stem.split("-")
    require((name, version, python) == ("krausflow", VERSION, abi), f"Wrong build: {path}")
    info = f"{STEM}.dist-info"
    with ZipFile(path) as wheel:
        check_metadata(wheel.read(f"{info}/METADATA"), path.name)
        require(wheel.read(f"{info}/licenses/LICENSE") == LICENSE, f"{path}: wrong licence")
        require(wheel.read("krausflow/__init__.py") == BINDING, f"{path}: stale Python code")
        modules = [p for p in wheel.namelist() if p.startswith("krausflow/_native.")]
        require(
            len(modules) == 1 and modules[0].endswith((".so", ".pyd")), f"{path}: missing extension"
        )
        for member in wheel.namelist():
            require(
                member.startswith((f"{info}/", "krausflow/", "krausflow.libs/")),
                f"{path}: unexpected {member}",
            )
    for system, pattern in PLATFORMS.items():
        if any(re.fullmatch(pattern, tag) for tag in tags.split(".")):
            return python, system
    return python, tags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--full-matrix", action="store_true", help="require every release wheel")
    args = parser.parse_args()
    require(f'__version__ = "{VERSION}"'.encode() in BINDING, "Python version mismatch")
    julia = tomllib.loads((ROOT / "Project.toml").read_text())
    require(julia["version"] == re.sub(r"a(\d+)$", r"-alpha.\1", VERSION), "Julia version mismatch")
    source = args.directory / f"{STEM}.tar.gz"
    wheels = sorted(args.directory.glob("*.whl"))
    require(wheels and source.is_file(), "Expected one source archive and at least one wheel")
    require(
        set(args.directory.iterdir()) == {source, *wheels}, "Unexpected files in release directory"
    )
    check_source(source)
    actual = [check_wheel(path) for path in wheels]
    if args.full_matrix:
        expected = {(f"cp3{minor}", system) for minor in range(10, 15) for system in PLATFORMS}
        require(sorted(actual) == sorted(expected), f"Wrong wheel matrix: {actual}")
    print(f"Verified {source.name} and {len(wheels)} wheel(s)")


if __name__ == "__main__":
    main()
