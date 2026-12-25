cmake_minimum_required(VERSION 3.25)
project(meringue_native LANGUAGES CXX)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(ARMA_DONT_USE_WRAPPER ON)
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

# Armadillo is used header-only (no BLAS/LAPACK).  Prefer an explicit
# ARMADILLO_INCLUDE_DIR override; otherwise use the vendored copy shipped in
# third_party/armadillo (Apache-2.0), so a source build needs only a C++17
# compiler.  Never bake a site-specific path into the source distribution.
if(DEFINED ENV{ARMADILLO_INCLUDE_DIR} AND EXISTS "$ENV{ARMADILLO_INCLUDE_DIR}/armadillo")
  set(ARMADILLO_INCLUDE_DIR "$ENV{ARMADILLO_INCLUDE_DIR}")
else()
  set(ARMADILLO_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/armadillo/include")
endif()
if(NOT EXISTS "${ARMADILLO_INCLUDE_DIR}/armadillo")
  message(FATAL_ERROR "Armadillo headers not found in ${ARMADILLO_INCLUDE_DIR}; set ARMADILLO_INCLUDE_DIR to a directory containing <armadillo>")
endif()
message(STATUS "Using Armadillo headers from ${ARMADILLO_INCLUDE_DIR}")

set(ANN_VENDOR_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../_compat/_ann_vendor")
pybind11_add_module(_native kernels.cpp ann_bridge.cpp)
target_include_directories(_native PRIVATE
  ${ARMADILLO_INCLUDE_DIR}
  ${ANN_VENDOR_DIR}
  ${ANN_VENDOR_DIR}/vendor/ann)
target_compile_features(_native PRIVATE cxx_std_17)
# Header-only: disable every optional external backend so that a system/conda
# Armadillo whose config.hpp enables SuperLU or ARPACK still builds portably.
target_compile_definitions(_native PRIVATE ARMA_DONT_USE_WRAPPER ARMA_DONT_USE_BLAS
  ARMA_DONT_USE_LAPACK ARMA_DONT_USE_SUPERLU ARMA_DONT_USE_ARPACK)
install(TARGETS _native LIBRARY DESTINATION meringue)
