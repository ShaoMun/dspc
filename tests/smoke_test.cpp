#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

#include "kmeans/dataset.hpp"
#include "kmeans/kmeans.hpp"

namespace {

void assert_true(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void test_synthetic_dataset_determinism() {
    kmeans::KMeansOptions options;
    options.points = 128;
    options.dims = 3;
    options.clusters = 4;
    options.seed = 20260416;

    const kmeans::Dataset a = kmeans::generate_synthetic_dataset(options);
    const kmeans::Dataset b = kmeans::generate_synthetic_dataset(options);

    assert_true(a.points == b.points, "synthetic dataset point count should be deterministic");
    assert_true(a.dims == b.dims, "synthetic dataset dimensionality should be deterministic");
    assert_true(a.values == b.values, "synthetic dataset values should be deterministic");

    options.seed += 1;
    const kmeans::Dataset c = kmeans::generate_synthetic_dataset(options);
    assert_true(a.values != c.values, "changing the seed should change synthetic dataset values");
}

void test_kmeans_plus_plus_determinism() {
    kmeans::KMeansOptions options;
    options.points = 256;
    options.dims = 4;
    options.clusters = 5;
    options.seed = 12345;
    options.init_mode = "kmeans++";

    const kmeans::Dataset dataset = kmeans::generate_synthetic_dataset(options);
    const std::vector<double> centroids_a = kmeans::initialize_centroids(dataset, options);
    const std::vector<double> centroids_b = kmeans::initialize_centroids(dataset, options);

    assert_true(centroids_a == centroids_b, "kmeans++ initialization should be deterministic for a fixed seed");
    assert_true(centroids_a.size() ==
                    static_cast<std::size_t>(options.clusters) * static_cast<std::size_t>(options.dims),
                "centroid vector should have K * D values");
}

void test_sequential_result_invariants() {
    kmeans::KMeansOptions options;
    options.points = 1024;
    options.dims = 2;
    options.clusters = 4;
    options.max_iterations = 25;
    options.seed = 777;

    const kmeans::KMeansResult result = kmeans::run_sequential(options);

    assert_true(result.actual_iterations > 0, "sequential solver should run at least one iteration");
    assert_true(result.actual_iterations <= options.max_iterations, "actual iterations must respect the cap");
    assert_true(result.elapsed_seconds > 0.0, "elapsed_seconds should be positive");
    assert_true(result.compute_seconds > 0.0, "compute_seconds should be positive");
    assert_true(result.points_per_second > 0.0, "points_per_second should be positive");
    assert_true(result.wcss >= 0.0, "WCSS must be non-negative");
    assert_true(result.centroid_shift >= 0.0, "centroid shift must be non-negative");
}

void test_wcss_non_increasing_with_more_iterations() {
    kmeans::KMeansOptions options;
    options.points = 2048;
    options.dims = 3;
    options.clusters = 6;
    options.seed = 42;
    options.init_mode = "random";

    options.max_iterations = 1;
    const kmeans::KMeansResult one_iter = kmeans::run_sequential(options);

    options.max_iterations = 2;
    const kmeans::KMeansResult two_iters = kmeans::run_sequential(options);

    const double tolerance = std::max(1.0, one_iter.wcss) * 1.0e-9;
    assert_true(two_iters.wcss <= one_iter.wcss + tolerance,
                "WCSS should not increase when allowing an extra Lloyd iteration");
}

}  // namespace

int main() {
    try {
        test_synthetic_dataset_determinism();
        test_kmeans_plus_plus_determinism();
        test_sequential_result_invariants();
        test_wcss_non_increasing_with_more_iterations();
        std::cout << "Smoke tests passed.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Smoke tests failed: " << ex.what() << '\n';
        return 1;
    }
}
