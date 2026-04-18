#include "kmeans/kmeans.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_set>

#include "kmeans/timer.hpp"

namespace kmeans {
namespace {

double squared_distance(const double* a, const double* b, int dims) {
    double sum = 0.0;
    for (int dim = 0; dim < dims; ++dim) {
        const double delta = a[dim] - b[dim];
        sum += delta * delta;
    }
    return sum;
}

std::vector<std::uint64_t> sample_unique_indices(std::uint64_t total,
                                                 int sample_count,
                                                 std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<std::uint64_t> dist(0, total - 1);
    std::unordered_set<std::uint64_t> chosen;
    chosen.reserve(static_cast<std::size_t>(sample_count) * 2U);

    while (static_cast<int>(chosen.size()) < sample_count) {
        chosen.insert(dist(rng));
    }

    std::vector<std::uint64_t> indices(chosen.begin(), chosen.end());
    std::sort(indices.begin(), indices.end());
    return indices;
}

}  // namespace

std::uint64_t mix_seed(std::uint64_t base_seed, std::uint64_t stream_id) {
    std::uint64_t z = base_seed + 0x9e3779b97f4a7c15ULL + (stream_id << 6U) + (stream_id >> 2U);
    z ^= z >> 30U;
    z *= 0xbf58476d1ce4e5b9ULL;
    z ^= z >> 27U;
    z *= 0x94d049bb133111ebULL;
    z ^= z >> 31U;
    return z;
}

PreparedProblem prepare_problem(const KMeansOptions& options) {
    PreparedProblem problem;
    problem.dataset = load_or_generate_dataset(options);
    if (problem.dataset.points == 0) {
        throw std::runtime_error("dataset must contain at least one point");
    }
    if (options.clusters > problem.dataset.points) {
        throw std::runtime_error("number of clusters cannot exceed the number of points");
    }
    problem.initial_centroids = initialize_centroids(problem.dataset, options);
    return problem;
}

std::vector<double> initialize_centroids(const Dataset& dataset, const KMeansOptions& options) {
    const int dims = dataset.dims;
    std::vector<double> centroids(static_cast<std::size_t>(options.clusters) * static_cast<std::size_t>(dims));

    if (options.init_mode == "random") {
        const std::vector<std::uint64_t> indices =
            sample_unique_indices(dataset.points, options.clusters, mix_seed(options.seed, 17));
        for (int cluster = 0; cluster < options.clusters; ++cluster) {
            const double* src = dataset.point(indices[static_cast<std::size_t>(cluster)]);
            std::copy(src, src + dims, centroids.begin() + static_cast<std::size_t>(cluster) * static_cast<std::size_t>(dims));
        }
        return centroids;
    }

    std::mt19937_64 rng(mix_seed(options.seed, 31));
    std::uniform_int_distribution<std::uint64_t> first_pick(0, dataset.points - 1);
    std::vector<double> min_dist_sq(static_cast<std::size_t>(dataset.points), std::numeric_limits<double>::max());

    std::uint64_t selected_index = first_pick(rng);
    std::copy(dataset.point(selected_index),
              dataset.point(selected_index) + dims,
              centroids.begin());

    for (int centroid_index = 1; centroid_index < options.clusters; ++centroid_index) {
        double total_weight = 0.0;

        for (std::uint64_t point_index = 0; point_index < dataset.points; ++point_index) {
            const double dist_sq = squared_distance(
                dataset.point(point_index),
                centroids.data() + static_cast<std::size_t>(centroid_index - 1) * static_cast<std::size_t>(dims),
                dims);
            min_dist_sq[static_cast<std::size_t>(point_index)] =
                std::min(min_dist_sq[static_cast<std::size_t>(point_index)], dist_sq);
            total_weight += min_dist_sq[static_cast<std::size_t>(point_index)];
        }

        if (total_weight <= 0.0) {
            const std::vector<std::uint64_t> indices =
                sample_unique_indices(dataset.points, options.clusters, mix_seed(options.seed, 71));
            const double* src = dataset.point(indices[static_cast<std::size_t>(centroid_index)]);
            std::copy(src,
                      src + dims,
                      centroids.begin() + static_cast<std::size_t>(centroid_index) * static_cast<std::size_t>(dims));
            continue;
        }

        std::uniform_real_distribution<double> pick_dist(0.0, total_weight);
        const double target = pick_dist(rng);

        double prefix = 0.0;
        std::uint64_t chosen = dataset.points - 1;
        for (std::uint64_t point_index = 0; point_index < dataset.points; ++point_index) {
            prefix += min_dist_sq[static_cast<std::size_t>(point_index)];
            if (prefix >= target) {
                chosen = point_index;
                break;
            }
        }

        std::copy(dataset.point(chosen),
                  dataset.point(chosen) + dims,
                  centroids.begin() + static_cast<std::size_t>(centroid_index) * static_cast<std::size_t>(dims));
    }

    return centroids;
}

KMeansResult make_base_result(const KMeansOptions& options,
                              const std::string& implementation_name,
                              const Dataset& dataset) {
    KMeansResult result;
    result.implementation = implementation_name;
    result.label = options.label.empty() ? implementation_name : options.label;
    result.dataset_mode = options.dataset_mode;
    result.points = dataset.points;
    result.dims = dataset.dims;
    result.clusters = options.clusters;
    result.max_iterations = options.max_iterations;
    result.seed = options.seed;
    result.init_mode = options.init_mode;
    result.schedule_mode = (implementation_name == "openmp") ? options.omp_schedule : "";
    result.partition_mode = (implementation_name == "mpi") ? options.partition_mode : "";
    result.sync_mode = (implementation_name == "mpi") ? options.mpi_sync : "";
    result.centroid_cache_mode = (implementation_name == "cuda") ? options.centroid_cache : "";
    result.block_size = (implementation_name == "cuda") ? options.block_size : 0;
    result.points_per_thread = (implementation_name == "cuda") ? options.points_per_thread : 0;
    return result;
}

int find_nearest_centroid(const double* point,
                          const double* centroids,
                          int clusters,
                          int dims,
                          double& best_distance_sq) {
    int best_cluster = 0;
    best_distance_sq = squared_distance(point, centroids, dims);

    for (int cluster = 1; cluster < clusters; ++cluster) {
        const double dist_sq = squared_distance(
            point,
            centroids + static_cast<std::size_t>(cluster) * static_cast<std::size_t>(dims),
            dims);
        if (dist_sq < best_distance_sq) {
            best_distance_sq = dist_sq;
            best_cluster = cluster;
        }
    }

    return best_cluster;
}

std::vector<double> build_next_centroids(const std::vector<double>& old_centroids,
                                         const std::vector<double>& sums,
                                         const std::vector<std::uint64_t>& counts,
                                         int clusters,
                                         int dims) {
    std::vector<double> next_centroids(old_centroids);
    for (int cluster = 0; cluster < clusters; ++cluster) {
        const std::uint64_t count = counts[static_cast<std::size_t>(cluster)];
        if (count == 0) {
            continue;
        }

        for (int dim = 0; dim < dims; ++dim) {
            const std::size_t index =
                static_cast<std::size_t>(cluster) * static_cast<std::size_t>(dims) +
                static_cast<std::size_t>(dim);
            next_centroids[index] = sums[index] / static_cast<double>(count);
        }
    }
    return next_centroids;
}

double compute_centroid_shift(const std::vector<double>& old_centroids,
                              const std::vector<double>& new_centroids) {
    if (old_centroids.size() != new_centroids.size()) {
        throw std::runtime_error("centroid vectors must have equal size");
    }

    double sum_sq = 0.0;
    for (std::size_t i = 0; i < old_centroids.size(); ++i) {
        const double delta = new_centroids[i] - old_centroids[i];
        sum_sq += delta * delta;
    }
    return std::sqrt(sum_sq);
}

double effective_points_per_second(std::uint64_t points, int actual_iterations, double elapsed_seconds) {
    if (elapsed_seconds <= 0.0 || actual_iterations <= 0) {
        return 0.0;
    }
    return (static_cast<double>(points) * static_cast<double>(actual_iterations)) / elapsed_seconds;
}

KMeansResult run_sequential(const KMeansOptions& options) {
    PreparedProblem problem = prepare_problem(options);
    const Dataset& dataset = problem.dataset;

    KMeansResult result = make_base_result(options, "sequential", dataset);
    result.workers = 1;

    std::vector<double> centroids = problem.initial_centroids;
    std::vector<double> sums(static_cast<std::size_t>(options.clusters) * static_cast<std::size_t>(dataset.dims));
    std::vector<std::uint64_t> counts(static_cast<std::size_t>(options.clusters));
    std::vector<int> labels(static_cast<std::size_t>(dataset.points), -1);

    ScopedTimer timer;

    for (int iteration = 1; iteration <= options.max_iterations; ++iteration) {
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);

        std::uint64_t changed = 0;
        double wcss = 0.0;

        for (std::uint64_t point_index = 0; point_index < dataset.points; ++point_index) {
            double best_distance_sq = 0.0;
            const double* point = dataset.point(point_index);
            const int best_cluster = find_nearest_centroid(
                point, centroids.data(), options.clusters, dataset.dims, best_distance_sq);

            const std::size_t label_index = static_cast<std::size_t>(point_index);
            if (labels[label_index] != best_cluster) {
                ++changed;
                labels[label_index] = best_cluster;
            }

            wcss += best_distance_sq;
            counts[static_cast<std::size_t>(best_cluster)] += 1;
            for (int dim = 0; dim < dataset.dims; ++dim) {
                sums[static_cast<std::size_t>(best_cluster) * static_cast<std::size_t>(dataset.dims) +
                     static_cast<std::size_t>(dim)] += point[dim];
            }
        }

        const std::vector<double> next_centroids =
            build_next_centroids(centroids, sums, counts, options.clusters, dataset.dims);
        const double shift = compute_centroid_shift(centroids, next_centroids);

        result.actual_iterations = iteration;
        result.wcss = wcss;
        result.centroid_shift = shift;
        result.converged = (changed == 0) || (shift <= options.tolerance);

        centroids = next_centroids;
        if (result.converged) {
            break;
        }
    }

    result.elapsed_seconds = timer.elapsed_seconds();
    result.compute_seconds = result.elapsed_seconds;
    result.points_per_second =
        effective_points_per_second(result.points, result.actual_iterations, result.elapsed_seconds);

    return result;
}

}  // namespace kmeans
