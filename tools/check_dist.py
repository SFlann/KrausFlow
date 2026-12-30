"""Check one release directory against this checkout. Requires Python 3.11+."""

import argparse
import hashlib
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
# The reviewed delvewheel 1.13.4 bootstrap adds krausflow.libs to the DLL search path.
# A different loader needs review before we accept it in a release.
WINDOWS_LOADER_SHA256 = "1b12c3bd9c317c9bd523ecfa02ac869cbbb3cfc836d944cd7072e32d59f8c145"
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
        "tests/*.hpp",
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


def check_binding(wheel, info, tags):
    """Compare the original Python bytes, including after Windows DLL repair."""
    data = wheel.read("krausflow/__init__.py")
    files = set(wheel.namelist())
    libraries = {p for p in files if p.startswith("krausflow.libs/") and not p.endswith("/")}
    if tags == "win_amd64" and f"{info}/DELVEWHEEL" in files:
        require(
            len(libraries) == 1
            and re.fullmatch(r"krausflow\.libs/msvcp140-[a-f0-9]{32}\.dll", next(iter(libraries))),
            f"{wheel.filename}: expected one bundled MSVC runtime",
        )
        before, start, tail = data.partition(b"\n# start delvewheel patch\n")
        loader, end, after = tail.partition(b"# end delvewheel patch\n\n")
        digest = hashlib.sha256(start + loader + end).hexdigest()
        require(digest == WINDOWS_LOADER_SHA256, f"{wheel.filename}: unrecognised DLL loader")
        data = before + after
    else:
        require(not libraries, f"{wheel.filename}: unexpected bundled libraries")
    require(data == BINDING, f"{wheel.filename}: stale Python code")


def check_wheel(path):
    name, version, python, abi, tags = path.stem.split("-")
    require((name, version, python) == ("krausflow", VERSION, abi), f"Wrong build: {path}")
    info = f"{STEM}.dist-info"
    with ZipFile(path) as wheel:
        check_metadata(wheel.read(f"{info}/METADATA"), path.name)
        require(wheel.read(f"{info}/licenses/LICENSE") == LICENSE, f"{path}: wrong licence")
        check_binding(wheel, info, tags)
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
