#!/usr/bin/env bash
# Configure, build, test, validate, benchmark, and analyze.
#
# Environment:
#   BENCHMARK_REPEATS=3          repeat each benchmark command N times
#   VALIDATION_POINTS=4000       points used by executable validation
#   VALIDATION_MAX_ITERS=25      iteration cap used by executable validation

set -euo pipefail

BUILD_DIR="${1:-build}"
RESULTS_DIR="${2:-results}"

cmake -S . -B "${BUILD_DIR}"
cmake --build "${BUILD_DIR}"
ctest --test-dir "${BUILD_DIR}" --output-on-failure

./tests/validate_executables.sh "${BUILD_DIR}"

mkdir -p "${RESULTS_DIR}"
./scripts/run_benchmarks.sh "${BUILD_DIR}" > "${RESULTS_DIR}/benchmark_results.csv"
./scripts/analyze_benchmarks.py "${RESULTS_DIR}/benchmark_results.csv" "${RESULTS_DIR}"

echo "Results written to ${RESULTS_DIR}/benchmark_results.csv"
echo "Summary written to ${RESULTS_DIR}/benchmark_summary.csv"
echo "Dashboard written to ${RESULTS_DIR}/benchmark_dashboard.html"
