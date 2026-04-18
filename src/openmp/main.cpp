#include <algorithm>
#include <cstdint>
#include <exception>
#include <iostream>
#include <vector>

#include <omp.h>

#include "kmeans/cli.hpp"
#include "kmeans/kmeans.hpp"
#include "kmeans/reporting.hpp"
#include "kmeans/timer.hpp"

namespace {



kmeans::KMeansResult run_openmp_impl(const kmeans::KMeansOptions& options) {
    kmeans::PreparedProblem problem = kmeans::prepare_problem(options);
    const kmeans::Dataset& dataset = problem.dataset;

    kmeans::KMeansResult result = kmeans::make_base_result(options, "openmp", dataset);

    if (options.threads > 0) {
        omp_set_num_threads(options.threads);
    }
    

    const int workers = omp_get_max_threads();
    result.workers = static_cast<std::uint64_t>(workers);
    result.used_parallel_runtime = (workers > 1);

    std::vector<double> centroids = problem.initial_centroids;
    std::vector<int> labels(static_cast<std::size_t>(dataset.points), -1);

    const std::size_t centroid_count =
        static_cast<std::size_t>(options.clusters) * static_cast<std::size_t>(dataset.dims);
    std::vector<double> thread_sums(static_cast<std::size_t>(workers) * centroid_count);
    std::vector<std::uint64_t> thread_counts(
        static_cast<std::size_t>(workers) * static_cast<std::size_t>(options.clusters));
    std::vector<double> thread_wcss(static_cast<std::size_t>(workers));
    std::vector<std::uint64_t> thread_changed(static_cast<std::size_t>(workers));

    kmeans::ScopedTimer timer;

    for (int iteration = 1; iteration <= options.max_iterations; ++iteration) {
        std::fill(thread_sums.begin(), thread_sums.end(), 0.0);
        std::fill(thread_counts.begin(), thread_counts.end(), 0);
        std::fill(thread_wcss.begin(), thread_wcss.end(), 0.0);
        std::fill(thread_changed.begin(), thread_changed.end(), 0);

        #pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            double* local_sums = thread_sums.data() + static_cast<std::size_t>(tid) * centroid_count;
            std::uint64_t* local_counts =
                thread_counts.data() + static_cast<std::size_t>(tid) * static_cast<std::size_t>(options.clusters);
            double local_wcss = 0.0;
            std::uint64_t local_changed = 0;

            #pragma omp for schedule(dynamic)
            for (std::int64_t point_index = 0; point_index < static_cast<std::int64_t>(dataset.points); ++point_index) {
                double best_distance_sq = 0.0;
                const double* point = dataset.point(static_cast<std::uint64_t>(point_index));
                const int best_cluster = kmeans::find_nearest_centroid(
                    point, centroids.data(), options.clusters, dataset.dims, best_distance_sq);

                const std::size_t label_index = static_cast<std::size_t>(point_index);
                if (labels[label_index] != best_cluster) {
                    ++local_changed;
                    labels[label_index] = best_cluster;
                }

                local_wcss += best_distance_sq;
                local_counts[static_cast<std::size_t>(best_cluster)] += 1;
                for (int dim = 0; dim < dataset.dims; ++dim) {
                    local_sums[static_cast<std::size_t>(best_cluster) * static_cast<std::size_t>(dataset.dims) +
                               static_cast<std::size_t>(dim)] += point[dim];
                }
            }

            thread_wcss[static_cast<std::size_t>(tid)] = local_wcss;
            thread_changed[static_cast<std::size_t>(tid)] = local_changed;
        }

        std::vector<double> sums(centroid_count, 0.0);
        std::vector<std::uint64_t> counts(static_cast<std::size_t>(options.clusters), 0);
        double wcss = 0.0;
        std::uint64_t changed = 0;

        for (int tid = 0; tid < workers; ++tid) {
            wcss += thread_wcss[static_cast<std::size_t>(tid)];
            changed += thread_changed[static_cast<std::size_t>(tid)];

            const double* local_sums = thread_sums.data() + static_cast<std::size_t>(tid) * centroid_count;
            const std::uint64_t* local_counts =
                thread_counts.data() + static_cast<std::size_t>(tid) * static_cast<std::size_t>(options.clusters);

            for (std::size_t i = 0; i < centroid_count; ++i) {
                sums[i] += local_sums[i];
            }
            for (int cluster = 0; cluster < options.clusters; ++cluster) {
                counts[static_cast<std::size_t>(cluster)] += local_counts[static_cast<std::size_t>(cluster)];
            }
        }

        const std::vector<double> next_centroids =
            kmeans::build_next_centroids(centroids, sums, counts, options.clusters, dataset.dims);
        const double shift = kmeans::compute_centroid_shift(centroids, next_centroids);

        centroids = next_centroids;
        result.actual_iterations = iteration;
        result.wcss = wcss;
        result.centroid_shift = shift;
        result.converged = (changed == 0) || (shift <= options.tolerance);

        if (result.converged) {
            break;
        }
    }

    result.elapsed_seconds = timer.elapsed_seconds();
    result.compute_seconds = result.elapsed_seconds;
    result.points_per_second =
        kmeans::effective_points_per_second(result.points, result.actual_iterations, result.elapsed_seconds);

    return result;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const kmeans::KMeansOptions options = kmeans::parse_args(argc, argv, "openmp");
        const kmeans::KMeansResult result = run_openmp_impl(options);
        kmeans::print_result(result, options.csv);
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << '\n';
        return 1;
    }
}
