# Contributing to KrausFlow

KrausFlow samples one layer of independent local noise on a caller-owned dense state vector. Keep circuit construction, random number generation and optional framework dependencies in the caller. New integrations can start as small examples.

## Run the checks

For a local build with a C++17 compiler, CMake and Python 3.10+ in a virtual environment, run

```sh
python -m pip install '.[test]'
python -m pytest -q tests
```

With Julia 1.10+ available, `sh tools/check.sh` also builds and installs the shared library, compiles standalone consumers and replays trajectories across bindings. See [build instructions](docs/build.md) for individual suites, sanitizers and optional integrations. Reinstall the Python extension after changing native sources.

## Check Markdown and maths

The **Markdown and LaTeX** CI job compares every tracked Markdown file with GitHub’s rendering of the tested commit. It checks the equations with MathJax, verifies local links and heading anchors, and checks tables, code blocks and images. Pushes to `main` also probe external URLs. Those results are warnings because remote sites can be unavailable or block automated requests.

Use Python 3.12, Node.js 24 and an authenticated GitHub CLI from the repository root. The last command needs a clean checkout of a commit already on GitHub. The regression tests run offline after installation.

```sh
python -m pip install -r tools/docs/requirements.txt
npm ci --prefix tools/docs --ignore-scripts
python -m unittest discover -s tools/docs
python tools/docs/check.py
```

Use `$...$` for inline maths and blank lines around `$$` display blocks. Use `\lVert` and `\rVert` for norms, and `\lbrace` and `\rbrace` for set braces. A less-than sign directly before a letter can look like HTML. Use `\lt` or write out the indices. Keep display equations outside collapsible sections.

## Proposing a change

- Include a minimal reproducer for a bug. A small complex state, the local matrices and fixed draws usually suffice.
- Compare all amplitudes and outcome labels with an independent calculation. Unit norm alone cannot detect a lost phase. Cover failure behaviour when changing an in-place operation.
- For performance changes, report the baseline, input preparation, thread count and timed region. Include a case where the extra work might cost more than it saves. Follow the [benchmark protocol](benchmarks/README.md).
- Use the repository's clang-format configuration and run `ruff check` and `ruff format --check` on the Python files you change.
- Keep public contracts in the [C header](include/krausflow/damping.h) and [algorithm notes](docs/algorithm.md) in sync with the bindings.

The [release guide](docs/releasing.md) covers local packaging and verification.
