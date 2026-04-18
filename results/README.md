# Results Folder

Use this folder for generated benchmark evidence and screenshots for the report.

Recommended workflow:

```bash
BENCHMARK_REPEATS=3 ./scripts/run_all.sh build results
```

Generated files:

- `benchmark_results.csv`: raw benchmark rows from the executables
- `benchmark_summary.csv`: aggregated rows with repeat statistics, speedup, efficiency, and WCSS drift
- `benchmark_dashboard.html`: self-contained visual summary for screenshots and discussion

Record the test environment in the report:

- CPU model and core/thread count
- RAM
- GPU model and CUDA version, if CUDA is tested
- MPI implementation and version, if MPI is tested
- compiler version
- operating system

Sequential is the correctness and speedup baseline. The parallel evaluation should focus on OpenMP, MPI, and CUDA behavior relative to that baseline.
