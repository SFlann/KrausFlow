# Releasing KrausFlow

## Local rehearsal

Start from a clean checkout with an empty `dist/`, Python 3.11+ and a C++17 compiler. The default build creates a source archive, then builds a wheel from that archive.

```sh
python -m pip install build twine check-wheel-contents pytest
python -m build
python tools/check_dist.py dist
python -m twine check --strict dist/*
check-wheel-contents dist/*.whl
python -m pip install --force-reinstall dist/*.whl
python -m pytest -q tests
```

Review the [PyPI description](pypi.md), [changelog](../CHANGELOG.md) and project URLs. Check version strings in `pyproject.toml`, the Python package, `Project.toml` and the ITensor manifest. CMake tracks the numeric release and the shared library has a separate ABI version.

## One-time setup for a public release

1. Confirm the repository owner and name match the metadata. The intended repository is `SFlann/KrausFlow`. Check the availability of `krausflow` on PyPI again before release.
2. Protect the release tags in GitHub. Create a `pypi` deployment environment restricted to release tags and configure approval by a reviewer where available.
3. Follow [PyPI's first-project Trusted Publishing guide](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/). Configure the pending publisher for project `krausflow`, owner `SFlann`, repository `KrausFlow`, workflow `release.yml` and environment `pypi`. No long-lived API token is needed.

## Build and verify

Run **Tests**, then manually run **Prepare Python distributions** with **Publish** unchecked. The workflow builds all wheels from a single source archive and tests each installed wheel. It expects CPython 3.10–3.14 on Linux x86-64, macOS arm64 and Windows x86-64. Inspect the `verified-dist` artifact and the test logs. A dry run uploads artifacts only to that GitHub Actions run.

## Publish only after release approval

Create a reviewed tag matching the Python version exactly, for example `v0.2.0a2`. Pushing a tag alone does not publish. Run **Prepare Python distributions** at that tag and explicitly select **Publish**. The workflow rebuilds, tests and checks the files. Review the results before approving the environment deployment. Only the final job has permission to request a publishing identity.

Install the exact version from PyPI in a fresh environment, run both [examples](pypi.md) and check the project links. PyPI filenames cannot be reused. Prepare a new version for corrections.
