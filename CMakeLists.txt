cmake_minimum_required(VERSION 3.20)

project(distributed_kmeans VERSION 1.0.0 LANGUAGES CXX)

include(CheckLanguage)
include(CTest)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ENABLE_OPENMP "Build the OpenMP implementation when available" ON)
option(ENABLE_MPI "Build the MPI implementation when available" ON)
option(ENABLE_CUDA "Build the CUDA implementation when available" ON)

add_library(kmeans_common
    src/common/cli.cpp
    src/common/dataset.cpp
    src/common/kmeans.cpp
    src/common/reporting.cpp
)

target_include_directories(kmeans_common
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(kmeans_common PUBLIC cxx_std_17)

add_executable(kmeans_sequential src/sequential/main.cpp)
target_link_libraries(kmeans_sequential PRIVATE kmeans_common)

add_executable(kmeans_smoke_test tests/smoke_test.cpp)
target_link_libraries(kmeans_smoke_test PRIVATE kmeans_common)

if(BUILD_TESTING)
    add_test(NAME kmeans_smoke_test COMMAND kmeans_smoke_test)
endif()

if(ENABLE_OPENMP)
    find_package(OpenMP QUIET COMPONENTS CXX)
    if(OpenMP_CXX_FOUND)
        add_executable(kmeans_openmp src/openmp/main.cpp)
        target_link_libraries(kmeans_openmp PRIVATE kmeans_common OpenMP::OpenMP_CXX)
    else()
        message(STATUS "OpenMP not found: kmeans_openmp target will not be built.")
    endif()
endif()

if(ENABLE_MPI)
    find_package(MPI QUIET COMPONENTS CXX)
    if(MPI_CXX_FOUND)
        add_executable(kmeans_mpi src/mpi/main.cpp)
        target_link_libraries(kmeans_mpi PRIVATE kmeans_common MPI::MPI_CXX)
        target_compile_definitions(kmeans_mpi PRIVATE KMEANS_HAS_MPI=1)
    else()
        message(STATUS "MPI not found: kmeans_mpi target will not be built.")
    endif()
endif()

if(ENABLE_CUDA)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        add_executable(kmeans_cuda src/cuda/main.cu)
        target_include_directories(kmeans_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_link_libraries(kmeans_cuda PRIVATE kmeans_common)
        target_compile_features(kmeans_cuda PRIVATE cxx_std_17)
        set_target_properties(kmeans_cuda PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON
            CUDA_SEPARABLE_COMPILATION ON
        )
    else()
        message(STATUS "CUDA compiler not found: kmeans_cuda target will not be built.")
    endif()
endif()
