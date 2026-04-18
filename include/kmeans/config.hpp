#pragma once

#include <cstdint>
#include <string>

namespace kmeans {

struct KMeansOptions {
    // Core workload.
    std::uint64_t points = 100000;
    int dims = 2;
    int clusters = 8;
    int max_iterations = 50;
    double tolerance = 1.0e-4;
    std::uint64_t seed = 12345;
    bool csv = false;
    std::string label;

    // Dataset and initialization.
    std::string dataset_mode = "synthetic";  // "synthetic" | "file"
    std::string input_path;
    std::string init_mode = "kmeans++";      // "random" | "kmeans++"
    double blob_stddev = 0.60;

    // OpenMP.
    int threads = 0;                         // 0 = runtime default
    std::string omp_schedule = "static";     // "static" | "dynamic" | "guided"
    int omp_chunk_size = 0;                  // 0 = runtime default

    // MPI.
    std::string partition_mode = "contiguous";  // "contiguous" | "cyclic"
    std::string mpi_sync = "allreduce";         // "allreduce" | "reduce-bcast"

    // CUDA.
    int block_size = 256;
    int points_per_thread = 4;
    bool auto_block_size = false;
    std::string centroid_cache = "shared";   // "shared" | "global"
};

struct KMeansResult {
    std::string implementation;
    std::string label;
    std::string dataset_mode;

    std::uint64_t points = 0;
    int dims = 0;
    int clusters = 0;
    int max_iterations = 0;
    int actual_iterations = 0;

    double elapsed_seconds = 0.0;
    std::uint64_t seed = 0;
    std::uint64_t workers = 1;
    bool used_parallel_runtime = false;

    double compute_seconds = 0.0;
    double comm_seconds = 0.0;
    double points_per_second = 0.0;

    double wcss = 0.0;
    double centroid_shift = 0.0;
    bool converged = false;

    std::string init_mode;
    std::string schedule_mode;
    std::string partition_mode;
    std::string sync_mode;
    std::string centroid_cache_mode;
    int block_size = 0;
    int points_per_thread = 0;
};

}  // namespace kmeans
