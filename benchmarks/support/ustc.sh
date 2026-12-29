#!/bin/bash
# Usage from repository root: bash benchmarks/support/ustc.sh /path/to/QRAM-Simulator
# Run against a clean pinned checkout. Build only the CPU sources needed by the test.
set -euo pipefail
root=$PWD
rev=5846296f98abab2cfd758000f8413493aed1a9d4
test "$(git -C "$1" rev-parse HEAD)" = "$rev"
temp=$(mktemp -d)
echo "Temporary build in $temp" >&2
git -C "$1" archive HEAD Common QRAM ThirdParty Experiments/QRAM/QubitPaper | tar -xf - -C "$temp"
cd "$temp"
flags=(-std=c++17 -O3 -DNDEBUG -DFMT_UNICODE=0 -ICommon/include -IQRAM/include -IThirdParty -IThirdParty/argparse -IThirdParty/fmt/include -IThirdParty/eigen-3.4.0 -I"$root/include")
if [[ $(uname) == Darwin ]]; then
  # On Darwin size_t and uint64_t are distinct. Generalize an unrelated
  # random-memory helper's vector element type in the disposable copy only.
  sed -i '' 's/inline void random_memory(std::vector<size_t>\& memory, size_t memory_size)/template<class Element> inline void random_memory(std::vector<Element>\& memory, size_t memory_size)/' Common/include/basic.h
  omp=${LIBOMP_PREFIX:-/opt/homebrew/opt/libomp}
  flags+=(-Xpreprocessor -fopenmp -I"$omp/include" -Wno-deprecated-declarations)
  link=(-L"$omp/lib" -lomp -Wl,-dead_strip)
else
  flags+=(-fopenmp -ffunction-sections -fdata-sections)
  link=(-Wl,--gc-sections)
fi
export OMP_NUM_THREADS=1
cxx=${CXX:-c++}
for src in QRAM/src/{qram_branch_qubit,qram_circuit_qubit,time_step}.cpp Common/src/{logger,error_handler}.cpp ThirdParty/fmt/src/{format,os}.cc; do
  "$cxx" "${flags[@]}" -c "$src"
done
"$cxx" "${flags[@]}" Experiments/QRAM/QubitPaper/JointDampingTest.cpp ./*.o "${link[@]}" -o upstream-test
./upstream-test >&2
"$cxx" "${flags[@]}" "$root/benchmarks/ustc.cpp" "$root/src/damping.cpp" ./*.o "${link[@]}" -o comparison
./comparison
