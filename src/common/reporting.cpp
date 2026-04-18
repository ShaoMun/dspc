#include "kmeans/reporting.hpp"

#include <iomanip>
#include <iostream>

namespace kmeans {

void print_result(const KMeansResult& result, bool csv) {
    if (csv) {
        std::cout << std::fixed << std::setprecision(8)
                  << result.implementation << ','
                  << result.label << ','
                  << result.dataset_mode << ','
                  << result.points << ','
                  << result.dims << ','
                  << result.clusters << ','
                  << result.max_iterations << ','
                  << result.actual_iterations << ','
                  << result.elapsed_seconds << ','
                  << result.seed << ','
                  << result.workers << ','
                  << (result.used_parallel_runtime ? "true" : "false") << ','
                  << result.compute_seconds << ','
                  << result.comm_seconds << ','
                  << result.points_per_second << ','
                  << result.wcss << ','
                  << result.centroid_shift << ','
                  << (result.converged ? "true" : "false") << ','
                  << result.init_mode << ','
                  << result.schedule_mode << ','
                  << result.partition_mode << ','
                  << result.sync_mode << ','
                  << result.centroid_cache_mode << ','
                  << result.block_size << ','
                  << result.points_per_thread << '\n';
        return;
    }

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "implementation:    " << result.implementation << '\n';
    std::cout << "label:             " << result.label << '\n';
    std::cout << "dataset_mode:      " << result.dataset_mode << '\n';
    std::cout << "points:            " << result.points << '\n';
    std::cout << "dims:              " << result.dims << '\n';
    std::cout << "clusters:          " << result.clusters << '\n';
    std::cout << "max_iterations:    " << result.max_iterations << '\n';
    std::cout << "actual_iterations: " << result.actual_iterations << '\n';
    std::cout << "elapsed_seconds:   " << result.elapsed_seconds << '\n';
    std::cout << "seed:              " << result.seed << '\n';
    std::cout << "workers:           " << result.workers << '\n';
    std::cout << "parallel_runtime:  " << (result.used_parallel_runtime ? "true" : "false") << '\n';
    std::cout << "compute_seconds:   " << result.compute_seconds << '\n';
    if (result.comm_seconds > 0.0) {
        std::cout << "comm_seconds:      " << result.comm_seconds << '\n';
    }
    if (result.points_per_second > 0.0) {
        std::cout << std::setprecision(0)
                  << "points_per_sec:    " << result.points_per_second << '\n'
                  << std::setprecision(6);
    }
    std::cout << "wcss:              " << result.wcss << '\n';
    std::cout << "centroid_shift:    " << result.centroid_shift << '\n';
    std::cout << "converged:         " << (result.converged ? "true" : "false") << '\n';
    std::cout << "init_mode:         " << result.init_mode << '\n';
    if (!result.schedule_mode.empty()) {
        std::cout << "schedule_mode:     " << result.schedule_mode << '\n';
    }
    if (!result.partition_mode.empty()) {
        std::cout << "partition_mode:    " << result.partition_mode << '\n';
    }
    if (!result.sync_mode.empty()) {
        std::cout << "sync_mode:         " << result.sync_mode << '\n';
    }
    if (!result.centroid_cache_mode.empty()) {
        std::cout << "centroid_cache:    " << result.centroid_cache_mode << '\n';
    }
    if (result.block_size > 0) {
        std::cout << "block_size:        " << result.block_size << '\n';
    }
    if (result.points_per_thread > 0) {
        std::cout << "points_per_thread: " << result.points_per_thread << '\n';
    }
}

}  // namespace kmeans
