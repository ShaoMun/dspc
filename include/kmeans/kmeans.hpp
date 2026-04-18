#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "kmeans/config.hpp"
#include "kmeans/dataset.hpp"

namespace kmeans {

struct PreparedProblem {
    Dataset dataset;
    std::vector<double> initial_centroids;
};

std::uint64_t mix_seed(std::uint64_t base_seed, std::uint64_t stream_id);

PreparedProblem prepare_problem(const KMeansOptions& options);
std::vector<double> initialize_centroids(const Dataset& dataset, const KMeansOptions& options);
KMeansResult make_base_result(const KMeansOptions& options,
                              const std::string& implementation_name,
                              const Dataset& dataset);

int find_nearest_centroid(const double* point,
                          const double* centroids,
                          int clusters,
                          int dims,
                          double& best_distance_sq);

std::vector<double> build_next_centroids(const std::vector<double>& old_centroids,
                                         const std::vector<double>& sums,
                                         const std::vector<std::uint64_t>& counts,
                                         int clusters,
                                         int dims);

double compute_centroid_shift(const std::vector<double>& old_centroids,
                              const std::vector<double>& new_centroids);

double effective_points_per_second(std::uint64_t points, int actual_iterations, double elapsed_seconds);

KMeansResult run_sequential(const KMeansOptions& options);

}  // namespace kmeans
