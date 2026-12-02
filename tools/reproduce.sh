#!/usr/bin/env bash
# Build, test, run every chapter and regenerate all plots. Results are fully
# reproducible: every Monte Carlo run uses a fixed seed and a portable RNG.
set -euo pipefail
cd "$(dirname "$0")/.."
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc 2>/dev/null || echo 4)"
(cd build && ctest --output-on-failure)
for ch in 01 02 03 04 05 06; do
  ./build/ch${ch} results
done
python3 tools/plot_all.py results docs/img
