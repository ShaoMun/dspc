#!/usr/bin/env bash
# run_benchmarks.sh <build-dir>
#
# Produces a CSV of benchmark results across all available implementations.
#
#   ./scripts/run_benchmarks.sh build > benchmark_results.csv
#   BENCHMARK_REPEATS=3 ./scripts/run_benchmarks.sh build > benchmark_results.csv

set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <build-dir>" >&2
  exit 1
fi

BUILD_DIR="$1"
SEED="${BENCHMARK_SEED:-12345}"
POINTS=(${BENCHMARK_POINTS:-20000 100000 500000})
DIMS="${BENCHMARK_DIMS:-8}"
CLUSTERS="${BENCHMARK_CLUSTERS:-8}"
MAX_ITERS="${BENCHMARK_MAX_ITERS:-50}"
TOL="${BENCHMARK_TOL:-1e-4}"
INIT_MODE="${BENCHMARK_INIT:-kmeans++}"
BENCHMARK_REPEATS="${BENCHMARK_REPEATS:-1}"

run_repeated() {
  local repeat
  for ((repeat = 1; repeat <= BENCHMARK_REPEATS; repeat += 1)); do
    "$@"
  done
}

echo "implementation,label,dataset_mode,points,dims,clusters,max_iterations,actual_iterations,elapsed_seconds,seed,workers,parallel_runtime,compute_seconds,comm_seconds,points_per_second,wcss,centroid_shift,converged,init_mode,schedule_mode,partition_mode,sync_mode,centroid_cache_mode,block_size,points_per_thread"

# ---------------------------------------------------------------------------
# Sequential baseline
# ---------------------------------------------------------------------------
for N in "${POINTS[@]}"; do
  run_repeated "${BUILD_DIR}/kmeans_sequential" \
    --dataset synthetic \
    --points "${N}" --dims "${DIMS}" --clusters "${CLUSTERS}" \
    --max-iters "${MAX_ITERS}" --tol "${TOL}" \
    --seed "${SEED}" --init "${INIT_MODE}" \
    --label "sequential-${N}" \
    --csv
done

# ---------------------------------------------------------------------------
# OpenMP schedule policies × thread counts
# ---------------------------------------------------------------------------
if [[ -x "${BUILD_DIR}/kmeans_openmp" ]]; then
  for N in "${POINTS[@]}"; do
    for SCHED in static dynamic guided; do
      for THREADS in 1 2 4 8; do
        run_repeated "${BUILD_DIR}/kmeans_openmp" \
          --dataset synthetic \
          --points "${N}" --dims "${DIMS}" --clusters "${CLUSTERS}" \
          --max-iters "${MAX_ITERS}" --tol "${TOL}" \
          --seed "${SEED}" --init "${INIT_MODE}" \
          --threads "${THREADS}" --omp-schedule "${SCHED}" \
          --label "openmp-${SCHED}-t${THREADS}-n${N}" \
          --csv
      done
    done
  done
fi

# ---------------------------------------------------------------------------
# MPI process counts × sync modes, plus a partition comparison
# ---------------------------------------------------------------------------
if [[ -x "${BUILD_DIR}/kmeans_mpi" ]] && command -v mpirun &>/dev/null; then
  for N in "${POINTS[@]}"; do
    for NP in 1 2 4 8; do
      for SYNC in allreduce reduce-bcast; do
        run_repeated mpirun -np "${NP}" "${BUILD_DIR}/kmeans_mpi" \
          --dataset synthetic \
          --points "${N}" --dims "${DIMS}" --clusters "${CLUSTERS}" \
          --max-iters "${MAX_ITERS}" --tol "${TOL}" \
          --seed "${SEED}" --init "${INIT_MODE}" \
          --partition-mode contiguous --mpi-sync "${SYNC}" \
          --label "mpi-${SYNC}-np${NP}-n${N}" \
          --csv
      done
    done

    run_repeated mpirun -np 4 "${BUILD_DIR}/kmeans_mpi" \
      --dataset synthetic \
      --points "${N}" --dims "${DIMS}" --clusters "${CLUSTERS}" \
      --max-iters "${MAX_ITERS}" --tol "${TOL}" \
      --seed "${SEED}" --init "${INIT_MODE}" \
      --partition-mode cyclic --mpi-sync allreduce \
      --label "mpi-cyclic-n${N}" \
      --csv
  done
fi

# ---------------------------------------------------------------------------
# CUDA block sizes and cache strategies
# ---------------------------------------------------------------------------
if [[ -x "${BUILD_DIR}/kmeans_cuda" ]]; then
  for N in "${POINTS[@]}"; do
    for BLOCK_SIZE in 64 128 256 512; do
      run_repeated "${BUILD_DIR}/kmeans_cuda" \
        --dataset synthetic \
        --points "${N}" --dims "${DIMS}" --clusters "${CLUSTERS}" \
        --max-iters "${MAX_ITERS}" --tol "${TOL}" \
        --seed "${SEED}" --init "${INIT_MODE}" \
        --block-size "${BLOCK_SIZE}" --points-per-thread 4 --centroid-cache shared \
        --label "cuda-shared-bs${BLOCK_SIZE}-n${N}" \
        --csv
    done

    run_repeated "${BUILD_DIR}/kmeans_cuda" \
      --dataset synthetic \
      --points "${N}" --dims "${DIMS}" --clusters "${CLUSTERS}" \
      --max-iters "${MAX_ITERS}" --tol "${TOL}" \
      --seed "${SEED}" --init "${INIT_MODE}" \
      --block-size 256 --points-per-thread 4 --centroid-cache global \
      --label "cuda-global-bs256-n${N}" \
      --csv

    run_repeated "${BUILD_DIR}/kmeans_cuda" \
      --dataset synthetic \
      --points "${N}" --dims "${DIMS}" --clusters "${CLUSTERS}" \
      --max-iters "${MAX_ITERS}" --tol "${TOL}" \
      --seed "${SEED}" --init "${INIT_MODE}" \
      --auto-block-size --points-per-thread 4 --centroid-cache shared \
      --label "cuda-auto-bs-n${N}" \
      --csv
  done
fi
