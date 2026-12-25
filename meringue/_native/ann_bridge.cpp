// Pybind11 binding for the vendored RANN 2.6.2 / ANN 1.1.2 kd-tree.
// The numerical bridge is shared with the package build and has no R runtime.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <mutex>
#include <stdexcept>
#include <utility>

#include "../_compat/_ann_vendor/bridge.cpp"

namespace py = pybind11;

namespace {
std::mutex ann_search_mutex;
}

std::pair<py::array_t<int>, py::array_t<double>> meringue_ann_nn2_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> data,
    py::array_t<double, py::array::c_style | py::array::forcecast> query,
    int k) {
  auto d = data.request();
  auto q = query.request();
  if (d.ndim != 2 || q.ndim != 2) {
    throw std::invalid_argument("ANN inputs must be two-dimensional");
  }
  if (d.shape[1] != q.shape[1]) {
    throw std::invalid_argument("Query and data tables must have same dimensions");
  }
  if (k <= 0 || k > d.shape[0]) {
    throw std::invalid_argument("invalid ANN neighbor count");
  }
  py::array_t<int> indices(
      {static_cast<py::ssize_t>(q.shape[0]), static_cast<py::ssize_t>(k)});
  py::array_t<double> distances(
      {static_cast<py::ssize_t>(q.shape[0]), static_cast<py::ssize_t>(k)});
  int status = 0;
  {
    std::lock_guard<std::mutex> lock(ann_search_mutex);
    py::gil_scoped_release release;
    status = meringue_ann_nn2(
        static_cast<const double*>(d.ptr), static_cast<const double*>(q.ptr),
        static_cast<int>(d.shape[1]), static_cast<int>(d.shape[0]),
        static_cast<int>(q.shape[0]), k,
        static_cast<int*>(indices.mutable_data()),
        static_cast<double*>(distances.mutable_data()));
  }
  if (status != 0) {
    throw std::runtime_error("ANN nearest-neighbor search failed");
  }
  return {std::move(indices), std::move(distances)};
}
