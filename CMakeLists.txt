cmake_minimum_required(VERSION 3.20)
project(mpi_project CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(MPI REQUIRED)

# ── Dependencies ──────────────────────────────────────────────────────────────
include(FetchContent)

FetchContent_Declare(
    mpl
    GIT_REPOSITORY https://github.com/rabauke/mpl.git
    GIT_TAG        v0.3.0
    GIT_SHALLOW    TRUE
)

FetchContent_Declare(
    Eigen3
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG        3.4.0
    GIT_SHALLOW    TRUE
)

# Suppress Eigen's own tests and install targets
set(EIGEN_BUILD_DOC     OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING       OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_PKGCONFIG OFF CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(mpl Eigen3)

# ── Helper: creates an MPI executable linked against MPL + Eigen ──────────────
function(add_mpi_example name source)
    add_executable(${name} ${source})
    target_include_directories(${name} PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_link_libraries(${name} PRIVATE MPI::MPI_CXX mpl::mpl Eigen3::Eigen)
    target_compile_options(${name} PRIVATE -Wall -Wextra)
endfunction()

# ── Targets ───────────────────────────────────────────────────────────────────
add_mpi_example(mpi_hello       examples/hello.cpp)
add_mpi_example(send_recv       examples/send_recv.cpp)
add_mpi_example(broadcast       examples/broadcast.cpp)
add_mpi_example(non_blocking    examples/non_blocking.cpp)
add_mpi_example(communicators   examples/communicators.cpp)
