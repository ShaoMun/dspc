#include <algorithm>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

#include "kmeans/cli.hpp"
#include "kmeans/kmeans.hpp"
#include "kmeans/reporting.hpp"
#include "kmeans/timer.hpp"

namespace {

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + " failed: " + cudaGetErrorString(status));
    }
}

#if __CUDA_ARCH__ < 600
__device__ double atomic_add_double(double* address, double value) {
    unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(address);
    unsigned long long int old = *address_as_ull;
    unsigned long long int assumed;
    do {
        assumed = old;
        old = atomicCAS(
            address_as_ull,
            assumed,
            __double_as_longlong(value + __longlong_as_double(static_cast<long long>(assumed))));
    } while (assumed != old);
    return __longlong_as_double(static_cast<long long>(old));
}
#else
__device__ inline double atomic_add_double(double* address, double value) {
    return atomicAdd(address, value);
}
#endif

int round_down_pow2(int n) {
    if (n <= 1) {
        return 1;
    }
    int power = 1;
    while (power * 2 <= n) {
        power *= 2;
    }
    return power;
}

__global__ void assign_accumulate_kernel(const double* points,
                                         const double* centroids,
                                         int* labels,
                                         std::uint64_t total_points,
                                         int dims,
                                         int clusters,
                                         int points_per_thread,
                                         bool use_shared_cache,
                                         double* sums,
                                         unsigned long long* counts,
                                         unsigned long long* changed,
                                         double* wcss) {
    extern __shared__ double shared_centroids[];
    if (use_shared_cache) {
        for (int index = threadIdx.x; index < clusters * dims; index += blockDim.x) {
            shared_centroids[index] = centroids[index];
        }
        __syncthreads();
    }

    const std::uint64_t worker_id =
        static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
        static_cast<std::uint64_t>(threadIdx.x);
    const std::uint64_t start_point = worker_id * static_cast<std::uint64_t>(points_per_thread);
    const double* centroid_data = use_shared_cache ? shared_centroids : centroids;

    for (int offset = 0; offset < points_per_thread; ++offset) {
        const std::uint64_t point_index = start_point + static_cast<std::uint64_t>(offset);
        if (point_index >= total_points) {
            return;
        }

        const double* point = points + point_index * static_cast<std::uint64_t>(dims);
        int best_cluster = 0;
        double best_distance_sq = 0.0;

        for (int dim = 0; dim < dims; ++dim) {
            const double delta = point[dim] - centroid_data[dim];
            best_distance_sq += delta * delta;
        }

        for (int cluster = 1; cluster < clusters; ++cluster) {
            double dist_sq = 0.0;
            const double* centroid = centroid_data + cluster * dims;
            for (int dim = 0; dim < dims; ++dim) {
                const double delta = point[dim] - centroid[dim];
                dist_sq += delta * delta;
            }
            if (dist_sq < best_distance_sq) {
                best_distance_sq = dist_sq;
                best_cluster = cluster;
            }
        }

        const int old_label = labels[point_index];
        if (old_label != best_cluster) {
            atomicAdd(changed, 1ULL);
            labels[point_index] = best_cluster;
        }

        atomic_add_double(wcss, best_distance_sq);
        atomicAdd(counts + best_cluster, 1ULL);
        for (int dim = 0; dim < dims; ++dim) {
            atomic_add_double(
                sums + static_cast<std::size_t>(best_cluster) * static_cast<std::size_t>(dims) +
                    static_cast<std::size_t>(dim),
                point[dim]);
        }
    }
}

__global__ void update_centroids_kernel(const double* old_centroids,
                                        const double* sums,
                                        const unsigned long long* counts,
                                        double* next_centroids,
                                        int total_values,
                                        int clusters,
                                        int dims) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total_values) {
        return;
    }

    const int cluster = index / dims;
    const int dim = index % dims;
    if (cluster >= clusters) {
        return;
    }

    const unsigned long long count = counts[cluster];
    const int centroid_index = cluster * dims + dim;
    next_centroids[centroid_index] =
        (count > 0ULL) ? sums[centroid_index] / static_cast<double>(count) : old_centroids[centroid_index];
}

kmeans::KMeansResult run_cuda_impl(const kmeans::KMeansOptions& options) {
    kmeans::PreparedProblem problem = kmeans::prepare_problem(options);
    const kmeans::Dataset& dataset = problem.dataset;

    kmeans::KMeansResult result = kmeans::make_base_result(options, "cuda", dataset);

    int block_size = options.block_size;
    const bool prefer_shared_cache = (options.centroid_cache == "shared");

    if (options.auto_block_size) {
        int min_grid_size = 0;
        int suggested_block_size = 0;
        const std::size_t dynamic_smem =
            prefer_shared_cache
                ? static_cast<std::size_t>(options.clusters) * static_cast<std::size_t>(dataset.dims) * sizeof(double)
                : 0U;
        check_cuda(
            cudaOccupancyMaxPotentialBlockSize(
                &min_grid_size,
                &suggested_block_size,
                assign_accumulate_kernel,
                dynamic_smem,
                0),
            "cudaOccupancyMaxPotentialBlockSize");
        block_size = suggested_block_size;
    }

    block_size = round_down_pow2(block_size);
    if (block_size < 1) {
        block_size = 1;
    }

    result.block_size = block_size;
    result.points_per_thread = options.points_per_thread;

    const std::uint64_t logical_workers =
        (dataset.points + static_cast<std::uint64_t>(options.points_per_thread) - 1ULL) /
        static_cast<std::uint64_t>(options.points_per_thread);
    result.workers = logical_workers;
    result.used_parallel_runtime = true;

    const int grid_size = static_cast<int>(
        (logical_workers + static_cast<std::uint64_t>(block_size) - 1ULL) /
        static_cast<std::uint64_t>(block_size));
    const int update_threads = 256;
    const int update_blocks = static_cast<int>(
        ((static_cast<std::size_t>(options.clusters) * static_cast<std::size_t>(dataset.dims)) +
         static_cast<std::size_t>(update_threads) - 1U) /
        static_cast<std::size_t>(update_threads));

    const std::size_t points_bytes = dataset.values.size() * sizeof(double);
    const std::size_t centroid_bytes =
        static_cast<std::size_t>(options.clusters) * static_cast<std::size_t>(dataset.dims) * sizeof(double);
    const std::size_t counts_bytes = static_cast<std::size_t>(options.clusters) * sizeof(unsigned long long);

    const bool use_shared_cache =
        prefer_shared_cache && centroid_bytes <= static_cast<std::size_t>(48 * 1024);
    const std::size_t dynamic_smem_bytes = use_shared_cache ? centroid_bytes : 0U;

    double* d_points = nullptr;
    double* d_centroids = nullptr;
    double* d_next_centroids = nullptr;
    double* d_sums = nullptr;
    double* d_wcss = nullptr;
    int* d_labels = nullptr;
    unsigned long long* d_counts = nullptr;
    unsigned long long* d_changed = nullptr;

    check_cuda(cudaMalloc(&d_points, points_bytes), "cudaMalloc(d_points)");
    check_cuda(cudaMalloc(&d_centroids, centroid_bytes), "cudaMalloc(d_centroids)");
    check_cuda(cudaMalloc(&d_next_centroids, centroid_bytes), "cudaMalloc(d_next_centroids)");
    check_cuda(cudaMalloc(&d_sums, centroid_bytes), "cudaMalloc(d_sums)");
    check_cuda(cudaMalloc(&d_wcss, sizeof(double)), "cudaMalloc(d_wcss)");
    check_cuda(cudaMalloc(&d_labels, dataset.points * sizeof(int)), "cudaMalloc(d_labels)");
    check_cuda(cudaMalloc(&d_counts, counts_bytes), "cudaMalloc(d_counts)");
    check_cuda(cudaMalloc(&d_changed, sizeof(unsigned long long)), "cudaMalloc(d_changed)");

    std::vector<double> host_centroids = problem.initial_centroids;
    std::vector<double> next_centroids(host_centroids.size());

    check_cuda(cudaMemcpy(d_points, dataset.values.data(), points_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(points)");
    check_cuda(cudaMemcpy(d_centroids, host_centroids.data(), centroid_bytes, cudaMemcpyHostToDevice),
               "cudaMemcpy(centroids)");
    check_cuda(cudaMemset(d_labels, 0xFF, dataset.points * sizeof(int)), "cudaMemset(labels)");

    kmeans::ScopedTimer total_timer;

    for (int iteration = 1; iteration <= options.max_iterations; ++iteration) {
        check_cuda(cudaMemset(d_sums, 0, centroid_bytes), "cudaMemset(sums)");
        check_cuda(cudaMemset(d_counts, 0, counts_bytes), "cudaMemset(counts)");
        check_cuda(cudaMemset(d_changed, 0, sizeof(unsigned long long)), "cudaMemset(changed)");
        check_cuda(cudaMemset(d_wcss, 0, sizeof(double)), "cudaMemset(wcss)");

        kmeans::ScopedTimer compute_timer;
        assign_accumulate_kernel<<<grid_size, block_size, dynamic_smem_bytes>>>(
            d_points,
            d_centroids,
            d_labels,
            dataset.points,
            dataset.dims,
            options.clusters,
            options.points_per_thread,
            use_shared_cache,
            d_sums,
            d_counts,
            d_changed,
            d_wcss);
        check_cuda(cudaGetLastError(), "assign_accumulate_kernel");

        update_centroids_kernel<<<update_blocks, update_threads>>>(
            d_centroids,
            d_sums,
            d_counts,
            d_next_centroids,
            static_cast<int>(host_centroids.size()),
            options.clusters,
            dataset.dims);
        check_cuda(cudaGetLastError(), "update_centroids_kernel");
        check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
        result.compute_seconds += compute_timer.elapsed_seconds();

        kmeans::ScopedTimer iter_comm_timer;
        unsigned long long host_changed = 0;
        double host_wcss = 0.0;
        check_cuda(cudaMemcpy(next_centroids.data(), d_next_centroids, centroid_bytes, cudaMemcpyDeviceToHost),
                   "cudaMemcpy(next_centroids)");
        check_cuda(cudaMemcpy(&host_changed, d_changed, sizeof(unsigned long long), cudaMemcpyDeviceToHost),
                   "cudaMemcpy(changed)");
        check_cuda(cudaMemcpy(&host_wcss, d_wcss, sizeof(double), cudaMemcpyDeviceToHost),
                   "cudaMemcpy(wcss)");
        result.comm_seconds += iter_comm_timer.elapsed_seconds();

        const double shift = kmeans::compute_centroid_shift(host_centroids, next_centroids);
        host_centroids = next_centroids;

        result.actual_iterations = iteration;
        result.wcss = host_wcss;
        result.centroid_shift = shift;
        result.converged = (host_changed == 0ULL) || (shift <= options.tolerance);

        std::swap(d_centroids, d_next_centroids);
        if (result.converged) {
            break;
        }
    }

    result.elapsed_seconds = total_timer.elapsed_seconds();
    result.points_per_second =
        kmeans::effective_points_per_second(result.points, result.actual_iterations, result.elapsed_seconds);

    check_cuda(cudaFree(d_points), "cudaFree(d_points)");
    check_cuda(cudaFree(d_centroids), "cudaFree(d_centroids)");
    check_cuda(cudaFree(d_next_centroids), "cudaFree(d_next_centroids)");
    check_cuda(cudaFree(d_sums), "cudaFree(d_sums)");
    check_cuda(cudaFree(d_wcss), "cudaFree(d_wcss)");
    check_cuda(cudaFree(d_labels), "cudaFree(d_labels)");
    check_cuda(cudaFree(d_counts), "cudaFree(d_counts)");
    check_cuda(cudaFree(d_changed), "cudaFree(d_changed)");

    return result;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const kmeans::KMeansOptions options = kmeans::parse_args(argc, argv, "cuda");
        const kmeans::KMeansResult result = run_cuda_impl(options);
        kmeans::print_result(result, options.csv);
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << '\n';
        return 1;
    }
}
