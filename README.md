# Parallel and Distributed K-Means Clustering

K-means clustering implemented in four variants under one shared project structure:

| Implementation | Parallel model |
|---|---|
| `sequential` | Single-threaded C++17 baseline |
| `openmp` | Shared-memory CPU parallelism |
| `mpi` | Distributed-memory message passing |
| `cuda` | GPU acceleration with CUDA |

The project is organized for fair benchmarking:

- shared CLI shape
- shared output schema
- same synthetic dataset generator or file-loader entry point
- same centroid initialization modes
- same convergence rule
- common benchmark and analysis scripts

The project uses a shared benchmarking-oriented structure, but the algorithm, data structures, metrics, tests, and backend mappings are all specific to K-means clustering.

## Build Requirements

- CMake 3.20+
- C++17 compiler
- Optional: OpenMP-capable compiler, MPI toolchain, NVIDIA CUDA toolkit

### macOS Notes

Apple Clang does not ship OpenMP by default. The `sequential` target is the primary local validation target unless `libomp` is installed. CUDA requires an NVIDIA GPU environment.

## Configure and Build

```bash
cmake -S . -B build
cmake --build build

# Enable optional implementations when the toolchains are available:
cmake -S . -B build -DENABLE_OPENMP=ON -DENABLE_MPI=ON -DENABLE_CUDA=ON
cmake --build build
```

Unavailable toolchains are detected automatically and their targets are skipped.

## Run Tests

```bash
ctest --test-dir build --output-on-failure
./tests/validate_executables.sh build
```

The smoke test validates deterministic synthetic data generation, deterministic k-means++ initialization, basic sequential result invariants, and WCSS monotonicity across extra Lloyd iterations.

The executable validation script runs each available implementation with the same synthetic workload and checks:

- CSV shape
- iteration bounds
- positive timing fields
- non-negative WCSS and centroid shift
- reasonable WCSS agreement with the sequential baseline

## Command Line Interface

All executables accept the same core options. Backend-specific options are parsed everywhere and ignored when not used.

### Core Options

| Flag | Default | Description |
|---|---|---|
| `--points N` | 100000 | Synthetic point count |
| `--dims D` | 2 | Feature dimensions |
| `--clusters K` | 8 | Number of centroids |
| `--max-iters N` | 50 | Maximum Lloyd iterations |
| `--tol X` | `1e-4` | Convergence tolerance on centroid shift |
| `--seed N` | 12345 | Random seed |
| `--dataset MODE` | `synthetic` | `synthetic` or `file` |
| `--input PATH` | — | CSV path for `--dataset file` |
| `--init MODE` | `kmeans++` | `random` or `kmeans++` |
| `--blob-stddev X` | 0.60 | Synthetic Gaussian spread |
| `--label TEXT` | implementation name | CSV/text tag |
| `--csv` | off | Emit one CSV row |

### OpenMP Options

| Flag | Default | Description |
|---|---|---|
| `--threads N` | runtime default | Requested thread count |
| `--omp-schedule TYPE` | `static` | `static`, `dynamic`, or `guided` |
| `--omp-chunk-size N` | 0 | Runtime chunk size |

### MPI Options

| Flag | Default | Description |
|---|---|---|
| `--partition-mode MODE` | `contiguous` | `contiguous` or `cyclic` point distribution |
| `--mpi-sync MODE` | `allreduce` | `allreduce` or `reduce-bcast` |

### CUDA Options

| Flag | Default | Description |
|---|---|---|
| `--block-size N` | 256 | Threads per block |
| `--points-per-thread N` | 4 | Points processed by each GPU thread |
| `--auto-block-size` | off | Query occupancy API for block size |
| `--centroid-cache MODE` | `shared` | `shared` or `global` centroid reads |

## Example Commands

### Sequential

```bash
./build/kmeans_sequential --points 100000 --dims 8 --clusters 8 --max-iters 50
```

### OpenMP

```bash
./build/kmeans_openmp \
  --points 100000 --dims 8 --clusters 8 --max-iters 50 \
  --threads 8 --omp-schedule dynamic --omp-chunk-size 64
```

### MPI

```bash
mpirun -np 4 ./build/kmeans_mpi \
  --points 100000 --dims 8 --clusters 8 --max-iters 50 \
  --partition-mode contiguous --mpi-sync allreduce
```

### CUDA

```bash
./build/kmeans_cuda \
  --points 100000 --dims 8 --clusters 8 --max-iters 50 \
  --block-size 256 --points-per-thread 4 --centroid-cache shared
```

## Output Format

### Human-readable

```text
implementation:    openmp
label:             openmp-static-t8
dataset_mode:      synthetic
points:            100000
dims:              8
clusters:          8
max_iterations:    50
actual_iterations: 14
elapsed_seconds:   0.087731
seed:              12345
workers:           8
parallel_runtime:  true
compute_seconds:   0.087731
wcss:              47321.140632
centroid_shift:    0.000072
converged:         true
init_mode:         kmeans++
schedule_mode:     static
```

### CSV

```text
implementation,label,dataset_mode,points,dims,clusters,max_iterations,actual_iterations,
elapsed_seconds,seed,workers,parallel_runtime,
compute_seconds,comm_seconds,points_per_second,wcss,centroid_shift,converged,
init_mode,schedule_mode,partition_mode,sync_mode,centroid_cache_mode,block_size,points_per_thread
```

Timing policy:

- dataset loading or synthetic generation is not included in the benchmark timer
- centroid initialization is also excluded from timed benchmarking
- the timed region focuses on iterative Lloyd updates
- `comm_seconds` captures iterative MPI collective time or iterative CUDA transfer time

This keeps the comparison focused on clustering performance rather than setup cost.

## Benchmarking

```bash
./scripts/run_benchmarks.sh build > benchmark_results.csv

# Recommended report workflow:
BENCHMARK_REPEATS=3 ./scripts/run_all.sh build results
```

Default benchmark coverage:

- Sequential baseline across multiple point counts
- OpenMP schedule policies across thread counts
- MPI synchronization modes across process counts, plus a partition comparison
- CUDA block-size sweeps, cache-mode comparison, and auto block-size

The analysis script writes:

- `results/benchmark_results.csv`
- `results/benchmark_summary.csv`
- `results/benchmark_dashboard.html`

The summary adds:

- repeat count
- elapsed-time mean and standard deviation
- throughput mean
- speedup versus sequential
- parallel efficiency
- WCSS drift versus sequential

## Report Guidance

For the assignment write-up, report at least:

- hardware and software environment
- dataset configuration: points, dimensions, clusters, initialization mode
- convergence settings: max iterations and tolerance
- elapsed time, speedup, efficiency, and throughput
- WCSS and any quality consistency observations
- strong-scaling comparisons for OpenMP and MPI
- CUDA transfer overhead versus kernel time
- any limitations such as memory pressure at large dataset sizes

## Practical Notes

- `--dataset synthetic` is the intended default for benchmarking reproducibility
- `--dataset file --input data.csv` allows direct CSV experimentation
- empty clusters keep their previous centroid instead of random reseeding, which keeps backend behavior deterministic and comparable
