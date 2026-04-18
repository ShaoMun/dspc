#!/usr/bin/env bash
# validate_executables.sh <build-dir>
#
# Runs correctness and schema checks against every executable available in the
# build directory. Sequential is the reference baseline for quality checks.

set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <build-dir>" >&2
  exit 1
fi

BUILD_DIR="$1"
POINTS="${VALIDATION_POINTS:-4000}"
DIMS="${VALIDATION_DIMS:-4}"
CLUSTERS="${VALIDATION_CLUSTERS:-4}"
MAX_ITERS="${VALIDATION_MAX_ITERS:-25}"
SEED="${VALIDATION_SEED:-12345}"
INIT_MODE="${VALIDATION_INIT:-kmeans++}"

HEADER="implementation,label,dataset_mode,points,dims,clusters,max_iterations,actual_iterations,elapsed_seconds,seed,workers,parallel_runtime,compute_seconds,comm_seconds,points_per_second,wcss,centroid_shift,converged,init_mode,schedule_mode,partition_mode,sync_mode,centroid_cache_mode,block_size,points_per_thread"

check_csv_row() {
  local name="$1"
  local row="$2"
  local baseline_wcss="$3"

  python3 - "$name" "$row" "$baseline_wcss" <<'PY'
import csv
import math
import sys

name = sys.argv[1]
row_text = sys.argv[2]
baseline_wcss = float(sys.argv[3])
header = "implementation,label,dataset_mode,points,dims,clusters,max_iterations,actual_iterations,elapsed_seconds,seed,workers,parallel_runtime,compute_seconds,comm_seconds,points_per_second,wcss,centroid_shift,converged,init_mode,schedule_mode,partition_mode,sync_mode,centroid_cache_mode,block_size,points_per_thread".split(",")
rows = list(csv.DictReader([",".join(header), row_text]))
if len(rows) != 1:
    raise SystemExit(f"{name}: expected one CSV row")
row = rows[0]

points = int(row["points"])
dims = int(row["dims"])
clusters = int(row["clusters"])
max_iterations = int(row["max_iterations"])
actual_iterations = int(row["actual_iterations"])
elapsed_seconds = float(row["elapsed_seconds"])
compute_seconds = float(row["compute_seconds"])
points_per_second = float(row["points_per_second"])
wcss = float(row["wcss"])
centroid_shift = float(row["centroid_shift"])

if points <= 0:
    raise SystemExit(f"{name}: points must be positive")
if dims <= 0:
    raise SystemExit(f"{name}: dims must be positive")
if clusters <= 0:
    raise SystemExit(f"{name}: clusters must be positive")
if actual_iterations <= 0 or actual_iterations > max_iterations:
    raise SystemExit(f"{name}: actual_iterations out of range")
if elapsed_seconds <= 0.0:
    raise SystemExit(f"{name}: elapsed_seconds must be positive")
if compute_seconds <= 0.0:
    raise SystemExit(f"{name}: compute_seconds must be positive")
if points_per_second <= 0.0:
    raise SystemExit(f"{name}: points_per_second must be positive")
if wcss < 0.0:
    raise SystemExit(f"{name}: wcss must be non-negative")
if centroid_shift < 0.0:
    raise SystemExit(f"{name}: centroid_shift must be non-negative")
if row["dataset_mode"] not in {"synthetic", "file"}:
    raise SystemExit(f"{name}: unexpected dataset_mode {row['dataset_mode']}")
if row["init_mode"] not in {"random", "kmeans++"}:
    raise SystemExit(f"{name}: unexpected init_mode {row['init_mode']}")
if row["converged"] not in {"true", "false"}:
    raise SystemExit(f"{name}: converged must be true or false")

relative_diff = abs(wcss - baseline_wcss) / max(1.0, baseline_wcss)
if relative_diff > 0.10:
    raise SystemExit(f"{name}: WCSS drift too large versus sequential baseline ({relative_diff:.4f})")
PY
}

extract_wcss() {
  local row="$1"
  python3 - "$row" <<'PY'
import csv
import sys

header = "implementation,label,dataset_mode,points,dims,clusters,max_iterations,actual_iterations,elapsed_seconds,seed,workers,parallel_runtime,compute_seconds,comm_seconds,points_per_second,wcss,centroid_shift,converged,init_mode,schedule_mode,partition_mode,sync_mode,centroid_cache_mode,block_size,points_per_thread".split(",")
rows = list(csv.DictReader([",".join(header), sys.argv[1]]))
print(rows[0]["wcss"])
PY
}

run_and_capture() {
  "$@" \
    --dataset synthetic \
    --points "${POINTS}" \
    --dims "${DIMS}" \
    --clusters "${CLUSTERS}" \
    --max-iters "${MAX_ITERS}" \
    --seed "${SEED}" \
    --init "${INIT_MODE}" \
    --csv
}

echo "validating sequential baseline" >&2
BASELINE_ROW="$(run_and_capture "${BUILD_DIR}/kmeans_sequential")"
BASELINE_WCSS="$(extract_wcss "${BASELINE_ROW}")"
check_csv_row "sequential baseline" "${BASELINE_ROW}" "${BASELINE_WCSS}"

if [[ -x "${BUILD_DIR}/kmeans_openmp" ]]; then
  echo "validating openmp static" >&2
  ROW="$(run_and_capture "${BUILD_DIR}/kmeans_openmp" --threads 2 --omp-schedule static)"
  check_csv_row "openmp static" "${ROW}" "${BASELINE_WCSS}"

  echo "validating openmp dynamic" >&2
  ROW="$(run_and_capture "${BUILD_DIR}/kmeans_openmp" --threads 2 --omp-schedule dynamic --omp-chunk-size 32)"
  check_csv_row "openmp dynamic" "${ROW}" "${BASELINE_WCSS}"
fi

if [[ -x "${BUILD_DIR}/kmeans_mpi" ]] && command -v mpirun >/dev/null 2>&1; then
  echo "validating mpi allreduce" >&2
  ROW="$(run_and_capture mpirun -np 2 "${BUILD_DIR}/kmeans_mpi" --partition-mode contiguous --mpi-sync allreduce)"
  check_csv_row "mpi allreduce" "${ROW}" "${BASELINE_WCSS}"

  echo "validating mpi reduce-bcast" >&2
  ROW="$(run_and_capture mpirun -np 2 "${BUILD_DIR}/kmeans_mpi" --partition-mode cyclic --mpi-sync reduce-bcast)"
  check_csv_row "mpi reduce-bcast" "${ROW}" "${BASELINE_WCSS}"
fi

if [[ -x "${BUILD_DIR}/kmeans_cuda" ]]; then
  echo "validating cuda" >&2
  ROW="$(run_and_capture "${BUILD_DIR}/kmeans_cuda" --block-size 128 --points-per-thread 4 --centroid-cache shared)"
  check_csv_row "cuda" "${ROW}" "${BASELINE_WCSS}"
fi

if "${BUILD_DIR}/kmeans_sequential" --clusters 0 >/tmp/kmeans_invalid.out 2>&1; then
  echo "invalid --clusters 0 should fail" >&2
  exit 1
fi

echo "Executable validation passed."
