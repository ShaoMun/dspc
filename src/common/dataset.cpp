#include "kmeans/dataset.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

namespace kmeans {
namespace {

std::string trim_copy(const std::string& text) {
    std::size_t first = 0;
    while (first < text.size() && std::isspace(static_cast<unsigned char>(text[first])) != 0) {
        ++first;
    }
    std::size_t last = text.size();
    while (last > first && std::isspace(static_cast<unsigned char>(text[last - 1])) != 0) {
        --last;
    }
    return text.substr(first, last - first);
}

bool parse_csv_line(const std::string& line, std::vector<double>& values) {
    values.clear();

    std::stringstream stream(line);
    std::string token;
    while (std::getline(stream, token, ',')) {
        token = trim_copy(token);
        if (token.empty()) {
            throw std::runtime_error("empty CSV field encountered");
        }
        try {
            values.push_back(std::stod(token));
        } catch (const std::exception&) {
            values.clear();
            return false;
        }
    }

    return !values.empty();
}

}  // namespace

Dataset generate_synthetic_dataset(const KMeansOptions& options) {
    Dataset dataset;
    dataset.points = options.points;
    dataset.dims = options.dims;
    dataset.values.resize(static_cast<std::size_t>(dataset.points) * static_cast<std::size_t>(dataset.dims));

    std::mt19937_64 rng(options.seed);
    std::uniform_real_distribution<double> center_dist(-20.0, 20.0);
    std::uniform_int_distribution<int> cluster_dist(0, options.clusters - 1);
    std::normal_distribution<double> noise_dist(0.0, options.blob_stddev);

    std::vector<double> centers(static_cast<std::size_t>(options.clusters) * static_cast<std::size_t>(options.dims));
    for (int cluster = 0; cluster < options.clusters; ++cluster) {
        for (int dim = 0; dim < options.dims; ++dim) {
            const double offset = (cluster == dim % options.clusters) ? static_cast<double>(cluster) * 3.0 : 0.0;
            centers[static_cast<std::size_t>(cluster) * static_cast<std::size_t>(options.dims) +
                    static_cast<std::size_t>(dim)] = center_dist(rng) + offset;
        }
    }

    for (std::uint64_t point_index = 0; point_index < dataset.points; ++point_index) {
        const int cluster = cluster_dist(rng);
        double* point = dataset.point(point_index);
        for (int dim = 0; dim < dataset.dims; ++dim) {
            point[dim] = centers[static_cast<std::size_t>(cluster) * static_cast<std::size_t>(dataset.dims) +
                                 static_cast<std::size_t>(dim)] + noise_dist(rng);
        }
    }

    return dataset;
}

Dataset load_csv_dataset(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("unable to open dataset file: " + path);
    }

    Dataset dataset;
    std::string line;
    std::vector<double> row_values;
    bool skipped_header = false;

    while (std::getline(input, line)) {
        line = trim_copy(line);
        if (line.empty()) {
            continue;
        }

        const bool parsed = parse_csv_line(line, row_values);
        if (!parsed) {
            if (dataset.points == 0 && !skipped_header) {
                skipped_header = true;
                continue;
            }
            throw std::runtime_error("non-numeric CSV row encountered in dataset file");
        }

        if (dataset.dims == 0) {
            dataset.dims = static_cast<int>(row_values.size());
        } else if (static_cast<int>(row_values.size()) != dataset.dims) {
            throw std::runtime_error("inconsistent row width in dataset file");
        }

        dataset.values.insert(dataset.values.end(), row_values.begin(), row_values.end());
        ++dataset.points;
    }

    if (dataset.points == 0 || dataset.dims == 0) {
        throw std::runtime_error("dataset file did not contain any numeric rows");
    }

    return dataset;
}

Dataset load_or_generate_dataset(const KMeansOptions& options) {
    return options.dataset_mode == "file"
        ? load_csv_dataset(options.input_path)
        : generate_synthetic_dataset(options);
}

}  // namespace kmeans
