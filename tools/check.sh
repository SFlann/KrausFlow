#!/bin/sh
# Run from the repository root with a built Python package in the environment.
set -eu
cmake -S . -B build/check -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PWD/build/prefix" -DCMAKE_INSTALL_LIBDIR=lib
cmake --build build/check --config Release
ctest --test-dir build/check -C Release --output-on-failure
cmake --install build/check --config Release
cmake -S examples -B build/consumer -DCMAKE_PREFIX_PATH="$PWD/build/prefix"
cmake --build build/consumer --config Release
for example in bell idle layer abi; do "./build/consumer/$example"; done
python -m pytest -q tests
python examples/bell.py
python examples/thermal.py
julia --startup-file=no --project=. deps/build.jl
julia --startup-file=no --project=. test/runtests.jl
julia --startup-file=no --project=. examples/layer.jl
julia --startup-file=no --project=. examples/bell.jl
python tests/cross_language.py
python tests/layer_parity.py
