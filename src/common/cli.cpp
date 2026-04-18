#include "kmeans/cli.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace kmeans {
namespace {

std::uint64_t parse_u64(const char* value, const std::string& flag_name) {
    try {
        return static_cast<std::uint64_t>(std::stoull(value));
    } catch (const std::exception&) {
        throw std::runtime_error("invalid numeric value for " + flag_name + ": " + value);
    }
}

int parse_int(const char* value, const std::string& flag_name) {
    try {
        return std::stoi(value);
    } catch (const std::exception&) {
        throw std::runtime_error("invalid integer value for " + flag_name + ": " + value);
    }
}

double parse_double(const char* value, const std::string& flag_name) {
    try {
        return std::stod(value);
    } catch (const std::exception&) {
        throw std::runtime_error("invalid floating-point value for " + flag_name + ": " + value);
    }
}

}  // namespace

KMeansOptions parse_args(int argc, char** argv, const std::string& implementation_name) {
    KMeansOptions options;
    options.label = implementation_name;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0], implementation_name);
            std::exit(0);
        }
        if (arg == "--csv") {
            options.csv = true;
            continue;
        }
        if (arg == "--points" && i + 1 < argc) {
            options.points = parse_u64(argv[++i], "--points");
            continue;
        }
        if (arg == "--dims" && i + 1 < argc) {
            options.dims = parse_int(argv[++i], "--dims");
            continue;
        }
        if (arg == "--clusters" && i + 1 < argc) {
            options.clusters = parse_int(argv[++i], "--clusters");
            continue;
        }
        if (arg == "--max-iters" && i + 1 < argc) {
            options.max_iterations = parse_int(argv[++i], "--max-iters");
            continue;
        }
        if (arg == "--tol" && i + 1 < argc) {
            options.tolerance = parse_double(argv[++i], "--tol");
            continue;
        }
        if (arg == "--seed" && i + 1 < argc) {
            options.seed = parse_u64(argv[++i], "--seed");
            continue;
        }
        if (arg == "--label" && i + 1 < argc) {
            options.label = argv[++i];
            continue;
        }
        if (arg == "--dataset" && i + 1 < argc) {
            options.dataset_mode = argv[++i];
            continue;
        }
        if (arg == "--input" && i + 1 < argc) {
            options.input_path = argv[++i];
            continue;
        }
        if (arg == "--init" && i + 1 < argc) {
            options.init_mode = argv[++i];
            continue;
        }
        if (arg == "--blob-stddev" && i + 1 < argc) {
            options.blob_stddev = parse_double(argv[++i], "--blob-stddev");
            continue;
        }

        if (arg == "--threads" && i + 1 < argc) {
            options.threads = parse_int(argv[++i], "--threads");
            continue;
        }
        if (arg == "--omp-schedule" && i + 1 < argc) {
            options.omp_schedule = argv[++i];
            continue;
        }
        if (arg == "--omp-chunk-size" && i + 1 < argc) {
            options.omp_chunk_size = parse_int(argv[++i], "--omp-chunk-size");
            continue;
        }

        if (arg == "--partition-mode" && i + 1 < argc) {
            options.partition_mode = argv[++i];
            continue;
        }
        if (arg == "--mpi-sync" && i + 1 < argc) {
            options.mpi_sync = argv[++i];
            continue;
        }

        if (arg == "--block-size" && i + 1 < argc) {
            options.block_size = parse_int(argv[++i], "--block-size");
            continue;
        }
        if (arg == "--points-per-thread" && i + 1 < argc) {
            options.points_per_thread = parse_int(argv[++i], "--points-per-thread");
            continue;
        }
        if (arg == "--auto-block-size") {
            options.auto_block_size = true;
            continue;
        }
        if (arg == "--centroid-cache" && i + 1 < argc) {
            options.centroid_cache = argv[++i];
            continue;
        }

        throw std::runtime_error("unknown or incomplete argument: " + arg);
    }

    if (options.points == 0 && options.dataset_mode != "file") {
        throw std::runtime_error("--points must be greater than zero");
    }
    if (options.dims <= 0) {
        throw std::runtime_error("--dims must be greater than zero");
    }
    if (options.clusters <= 0) {
        throw std::runtime_error("--clusters must be greater than zero");
    }
    if (options.max_iterations <= 0) {
        throw std::runtime_error("--max-iters must be greater than zero");
    }
    if (options.tolerance < 0.0) {
        throw std::runtime_error("--tol must be zero or greater");
    }
    if (options.blob_stddev <= 0.0) {
        throw std::runtime_error("--blob-stddev must be greater than zero");
    }
    if (options.threads < 0) {
        throw std::runtime_error("--threads must be zero or greater");
    }
    if (options.omp_chunk_size < 0) {
        throw std::runtime_error("--omp-chunk-size must be zero or greater");
    }
    if (options.block_size <= 0) {
        throw std::runtime_error("--block-size must be greater than zero");
    }
    if (options.points_per_thread <= 0) {
        throw std::runtime_error("--points-per-thread must be greater than zero");
    }
    if (options.dataset_mode != "synthetic" && options.dataset_mode != "file") {
        throw std::runtime_error("--dataset must be synthetic or file");
    }
    if (options.dataset_mode == "file" && options.input_path.empty()) {
        throw std::runtime_error("--input PATH is required when --dataset file is used");
    }
    if (options.init_mode != "random" && options.init_mode != "kmeans++") {
        throw std::runtime_error("--init must be random or kmeans++");
    }
    if (options.omp_schedule != "static" &&
        options.omp_schedule != "dynamic" &&
        options.omp_schedule != "guided") {
        throw std::runtime_error("--omp-schedule must be static, dynamic, or guided");
    }
    if (options.partition_mode != "contiguous" && options.partition_mode != "cyclic") {
        throw std::runtime_error("--partition-mode must be contiguous or cyclic");
    }
    if (options.mpi_sync != "allreduce" && options.mpi_sync != "reduce-bcast") {
        throw std::runtime_error("--mpi-sync must be allreduce or reduce-bcast");
    }
    if (options.centroid_cache != "shared" && options.centroid_cache != "global") {
        throw std::runtime_error("--centroid-cache must be shared or global");
    }

    return options;
}

void print_usage(const std::string& executable_name, const std::string& implementation_name) {
    std::cout
        << "Usage: " << executable_name << " [options]\n"
        << "Implementation: " << implementation_name << "\n\n"
        << "Core options:\n"
        << "  --points N              Number of points for synthetic data (default: 100000)\n"
        << "  --dims D                Point dimensionality (default: 2)\n"
        << "  --clusters K            Number of clusters (default: 8)\n"
        << "  --max-iters N           Maximum Lloyd iterations (default: 50)\n"
        << "  --tol X                 Convergence tolerance on centroid shift (default: 1e-4)\n"
        << "  --seed N                Base RNG seed (default: 12345)\n"
        << "  --dataset MODE          synthetic|file (default: synthetic)\n"
        << "  --input PATH            CSV file path when --dataset file is used\n"
        << "  --init MODE             random|kmeans++ (default: kmeans++)\n"
        << "  --blob-stddev X         Synthetic blob standard deviation (default: 0.60)\n"
        << "  --label TEXT            Optional run label in output\n"
        << "  --csv                   Print one CSV row instead of text\n"
        << "  --help, -h              Show this help message\n\n"
        << "OpenMP options:\n"
        << "  --threads N             Requested CPU threads (default: runtime default)\n"
        << "  --omp-schedule TYPE     static|dynamic|guided (default: static)\n"
        << "  --omp-chunk-size N      OpenMP chunk size; 0 uses runtime default\n\n"
        << "MPI options:\n"
        << "  --partition-mode MODE   contiguous|cyclic (default: contiguous)\n"
        << "  --mpi-sync MODE         allreduce|reduce-bcast (default: allreduce)\n\n"
        << "CUDA options:\n"
        << "  --block-size N          Threads per block (default: 256)\n"
        << "  --points-per-thread N   Points handled by each GPU thread (default: 4)\n"
        << "  --auto-block-size       Query occupancy API for block size suggestion\n"
        << "  --centroid-cache MODE   shared|global (default: shared)\n";
}

}  // namespace kmeans
