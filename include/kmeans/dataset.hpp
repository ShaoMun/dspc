#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "kmeans/config.hpp"

namespace kmeans {

struct Dataset {
    std::uint64_t points = 0;
    int dims = 0;
    std::vector<double> values;

    const double* point(std::uint64_t index) const {
        return values.data() + static_cast<std::size_t>(index) * static_cast<std::size_t>(dims);
    }

    double* point(std::uint64_t index) {
        return values.data() + static_cast<std::size_t>(index) * static_cast<std::size_t>(dims);
    }
};

Dataset generate_synthetic_dataset(const KMeansOptions& options);
Dataset load_csv_dataset(const std::string& path);
Dataset load_or_generate_dataset(const KMeansOptions& options);

}  // namespace kmeans
