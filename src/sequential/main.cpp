#include <exception>
#include <iostream>

#include "kmeans/cli.hpp"
#include "kmeans/kmeans.hpp"
#include "kmeans/reporting.hpp"

int main(int argc, char** argv) {
    try {
        const kmeans::KMeansOptions options = kmeans::parse_args(argc, argv, "sequential");
        const kmeans::KMeansResult result = kmeans::run_sequential(options);
        kmeans::print_result(result, options.csv);
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << '\n';
        return 1;
    }
}
