#include <algorithm>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "kmeans/cli.hpp"
#include "kmeans/dataset.hpp"
#include "kmeans/kmeans.hpp"
#include "kmeans/reporting.hpp"

#ifdef KMEANS_HAS_MPI
#include <mpi.h>

namespace {

std::vector<std::uint64_t> point_counts_by_rank(std::uint64_t total_points,
                                                int world_size,
                                                const std::string& partition_mode) {
    std::vector<std::uint64_t> counts(static_cast<std::size_t>(world_size), 0);

    if (partition_mode == "cyclic") {
        for (std::uint64_t point_index = 0; point_index < total_points; ++point_index) {
            counts[static_cast<std::size_t>(point_index % static_cast<std::uint64_t>(world_size))] += 1;
        }
        return counts;
    }

    const std::uint64_t base = total_points / static_cast<std::uint64_t>(world_size);
    const std::uint64_t remainder = total_points % static_cast<std::uint64_t>(world_size);
    for (int rank = 0; rank < world_size; ++rank) {
        counts[static_cast<std::size_t>(rank)] = base + (static_cast<std::uint64_t>(rank) < remainder ? 1ULL : 0ULL);
    }
    return counts;
}

std::vector<int> to_int_counts(const std::vector<std::uint64_t>& counts, int dims) {
    std::vector<int> values;
    values.reserve(counts.size());
    for (const std::uint64_t count : counts) {
        const std::uint64_t value_count = count * static_cast<std::uint64_t>(dims);
        if (value_count > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("MPI scatter size exceeds supported int count range");
        }
        values.push_back(static_cast<int>(value_count));
    }
    return values;
}

std::vector<int> prefix_displacements(const std::vector<int>& counts) {
    std::vector<int> displacements(counts.size(), 0);
    for (std::size_t i = 1; i < counts.size(); ++i) {
        displacements[i] = displacements[i - 1] + counts[i - 1];
    }
    return displacements;
}

std::vector<double> pack_cyclic_points(const kmeans::Dataset& dataset, int world_size) {
    std::vector<double> packed(dataset.values.size());
    std::vector<std::uint64_t> offsets(static_cast<std::size_t>(world_size), 0);
    const std::vector<std::uint64_t> counts =
        point_counts_by_rank(dataset.points, world_size, "cyclic");
    for (int rank = 1; rank < world_size; ++rank) {
        offsets[static_cast<std::size_t>(rank)] =
            offsets[static_cast<std::size_t>(rank - 1)] +
            counts[static_cast<std::size_t>(rank - 1)] * static_cast<std::uint64_t>(dataset.dims);
    }
    std::vector<std::uint64_t> cursor = offsets;

    for (std::uint64_t point_index = 0; point_index < dataset.points; ++point_index) {
        const int rank = static_cast<int>(point_index % static_cast<std::uint64_t>(world_size));
        double* dst = packed.data() + cursor[static_cast<std::size_t>(rank)];
        const double* src = dataset.point(point_index);
        std::copy(src, src + dataset.dims, dst);
        cursor[static_cast<std::size_t>(rank)] += static_cast<std::uint64_t>(dataset.dims);
    }

    return packed;
}

kmeans::KMeansResult run_mpi_impl(const kmeans::KMeansOptions& options, int rank, int world_size) {
    kmeans::Dataset full_dataset;
    std::vector<double> initial_centroids;

    if (rank == 0) {
        full_dataset = kmeans::load_or_generate_dataset(options);
        if (options.clusters > full_dataset.points) {
            throw std::runtime_error("number of clusters cannot exceed the number of points");
        }
    }

    std::uint64_t total_points = (rank == 0) ? full_dataset.points : 0ULL;
    int dims = (rank == 0) ? full_dataset.dims : options.dims;

    MPI_Bcast(&total_points, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    MPI_Bcast(&dims, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (total_points == 0) {
        throw std::runtime_error("dataset must contain at least one point");
    }

    const std::vector<std::uint64_t> point_counts =
        point_counts_by_rank(total_points, world_size, options.partition_mode);
    const std::vector<int> value_counts = to_int_counts(point_counts, dims);
    const std::vector<int> value_displs = prefix_displacements(value_counts);

    const std::uint64_t local_points = point_counts[static_cast<std::size_t>(rank)];
    kmeans::Dataset local_dataset;
    local_dataset.points = local_points;
    local_dataset.dims = dims;
    local_dataset.values.resize(static_cast<std::size_t>(local_points) * static_cast<std::size_t>(dims));

    if (rank == 0) {
        initial_centroids = kmeans::initialize_centroids(full_dataset, options);
    } else {
        initial_centroids.resize(static_cast<std::size_t>(options.clusters) * static_cast<std::size_t>(dims));
    }

    std::vector<double> packed_points;
    if (rank == 0 && options.partition_mode == "cyclic") {
        packed_points = pack_cyclic_points(full_dataset, world_size);
    }

    MPI_Scatterv(
        rank == 0
            ? (options.partition_mode == "cyclic" ? packed_points.data() : full_dataset.values.data())
            : nullptr,
        value_counts.data(),
        value_displs.data(),
        MPI_DOUBLE,
        local_dataset.values.data(),
        value_counts[static_cast<std::size_t>(rank)],
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD);

    MPI_Bcast(
        initial_centroids.data(),
        static_cast<int>(initial_centroids.size()),
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    const double total_start = MPI_Wtime();
    double local_comm_seconds = 0.0;

    kmeans::KMeansResult result;
    if (rank == 0) {
        result = kmeans::make_base_result(options, "mpi", full_dataset);
    } else {
        kmeans::Dataset metadata;
        metadata.points = total_points;
        metadata.dims = dims;
        result = kmeans::make_base_result(options, "mpi", metadata);
    }
    result.workers = static_cast<std::uint64_t>(world_size);
    result.used_parallel_runtime = (world_size > 1);

    const std::size_t centroid_count =
        static_cast<std::size_t>(options.clusters) * static_cast<std::size_t>(dims);
    std::vector<double> centroids = initial_centroids;
    std::vector<double> sums(centroid_count);
    std::vector<double> global_sums(centroid_count);
    std::vector<std::uint64_t> counts(static_cast<std::size_t>(options.clusters));
    std::vector<std::uint64_t> global_counts(static_cast<std::size_t>(options.clusters));
    std::vector<int> labels(static_cast<std::size_t>(local_points), -1);

    double local_compute_seconds = 0.0;
    double last_global_wcss = 0.0;
    double last_shift = 0.0;

    for (int iteration = 1; iteration <= options.max_iterations; ++iteration) {
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);

        const double compute_start = MPI_Wtime();
        std::uint64_t local_changed = 0;
        double local_wcss = 0.0;

        for (std::uint64_t local_index = 0; local_index < local_points; ++local_index) {
            double best_distance_sq = 0.0;
            const double* point = local_dataset.point(local_index);
            const int best_cluster = kmeans::find_nearest_centroid(
                point, centroids.data(), options.clusters, dims, best_distance_sq);

            const std::size_t label_index = static_cast<std::size_t>(local_index);
            if (labels[label_index] != best_cluster) {
                ++local_changed;
                labels[label_index] = best_cluster;
            }

            local_wcss += best_distance_sq;
            counts[static_cast<std::size_t>(best_cluster)] += 1;
            for (int dim = 0; dim < dims; ++dim) {
                sums[static_cast<std::size_t>(best_cluster) * static_cast<std::size_t>(dims) +
                     static_cast<std::size_t>(dim)] += point[dim];
            }
        }
        local_compute_seconds += MPI_Wtime() - compute_start;

        std::uint64_t global_changed = 0;
        double global_wcss = 0.0;
        double shift = 0.0;
        int converged_flag = 0;

        const double comm_start = MPI_Wtime();
        if (options.mpi_sync == "allreduce") {
            MPI_Allreduce(sums.data(), global_sums.data(), static_cast<int>(global_sums.size()),
                          MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(counts.data(), global_counts.data(), static_cast<int>(global_counts.size()),
                          MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(&local_changed, &global_changed, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(&local_wcss, &global_wcss, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

            const std::vector<double> next_centroids =
                kmeans::build_next_centroids(centroids, global_sums, global_counts, options.clusters, dims);
            shift = kmeans::compute_centroid_shift(centroids, next_centroids);
            centroids = next_centroids;
            converged_flag = ((global_changed == 0) || (shift <= options.tolerance)) ? 1 : 0;
        } else {
            MPI_Reduce(sums.data(), global_sums.data(), static_cast<int>(global_sums.size()),
                       MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
            MPI_Reduce(counts.data(), global_counts.data(), static_cast<int>(global_counts.size()),
                       MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
            MPI_Reduce(&local_changed, &global_changed, 1, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
            MPI_Reduce(&local_wcss, &global_wcss, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

            if (rank == 0) {
                const std::vector<double> next_centroids =
                    kmeans::build_next_centroids(centroids, global_sums, global_counts, options.clusters, dims);
                shift = kmeans::compute_centroid_shift(centroids, next_centroids);
                centroids = next_centroids;
                converged_flag = ((global_changed == 0) || (shift <= options.tolerance)) ? 1 : 0;
            }

            MPI_Bcast(centroids.data(), static_cast<int>(centroids.size()), MPI_DOUBLE, 0, MPI_COMM_WORLD);
            MPI_Bcast(&global_changed, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
            MPI_Bcast(&global_wcss, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            MPI_Bcast(&shift, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            MPI_Bcast(&converged_flag, 1, MPI_INT, 0, MPI_COMM_WORLD);
        }
        local_comm_seconds += MPI_Wtime() - comm_start;

        result.actual_iterations = iteration;
        result.wcss = global_wcss;
        result.centroid_shift = shift;
        result.converged = (converged_flag != 0);
        last_global_wcss = global_wcss;
        last_shift = shift;

        if (converged_flag != 0) {
            break;
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const double total_elapsed = MPI_Wtime() - total_start;

    double max_compute_seconds = 0.0;
    double max_comm_seconds = 0.0;
    MPI_Reduce(&local_compute_seconds, &max_compute_seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_comm_seconds, &max_comm_seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        result.elapsed_seconds = total_elapsed;
        result.compute_seconds = max_compute_seconds;
        result.comm_seconds = max_comm_seconds;
        result.wcss = last_global_wcss;
        result.centroid_shift = last_shift;
        result.points_per_second =
            kmeans::effective_points_per_second(result.points, result.actual_iterations, result.elapsed_seconds);
    }

    return result;
}

}  // namespace

#endif  // KMEANS_HAS_MPI

int main(int argc, char** argv) {
    try {
#ifdef KMEANS_HAS_MPI
        MPI_Init(&argc, &argv);

        int rank = 0;
        int world_size = 1;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &world_size);

        const kmeans::KMeansOptions options = kmeans::parse_args(argc, argv, "mpi");
        const kmeans::KMeansResult result = run_mpi_impl(options, rank, world_size);

        if (rank == 0) {
            kmeans::print_result(result, options.csv);
        }

        MPI_Finalize();
        return 0;
#else
        (void)argc;
        (void)argv;
        std::cerr << "error: MPI support was not enabled at build time.\n";
        return 1;
#endif
    } catch (const std::exception& ex) {
#ifdef KMEANS_HAS_MPI
        MPI_Abort(MPI_COMM_WORLD, 1);
#endif
        std::cerr << "error: " << ex.what() << '\n';
        return 1;
    }
}
