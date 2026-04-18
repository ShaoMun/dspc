#pragma once

#include <string>

#include "kmeans/config.hpp"

namespace kmeans {

KMeansOptions parse_args(int argc, char** argv, const std::string& implementation_name);
void print_usage(const std::string& executable_name, const std::string& implementation_name);

}  // namespace kmeans
