// Standalone numerical kernels ported from MERINGUE's src/functions.cpp.

#include <armadillo>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/functional.h>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace py = pybind11;

std::pair<py::array_t<int>, py::array_t<double>> meringue_ann_nn2_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> data,
    py::array_t<double, py::array::c_style | py::array::forcecast> query,
    int k);
namespace {

arma::mat as_matrix(const py::array_t<double, py::array::c_style | py::array::forcecast>& a) {
    auto b = a.request();
    if (b.ndim != 2) throw std::invalid_argument("expected a two-dimensional array");
    // Explicit transpose: Python is row-major while Armadillo is column-major.
    arma::mat out(b.shape[0], b.shape[1]);
    const double* data = static_cast<const double*>(b.ptr);
    for (py::ssize_t i = 0; i < b.shape[0]; ++i)
        for (py::ssize_t j = 0; j < b.shape[1]; ++j)
            out(i, j) = data[i * b.shape[1] + j];
    return out;
}

arma::vec as_vector(const py::array_t<double, py::array::c_style | py::array::forcecast>& a) {
    auto b = a.request();
    if (b.ndim != 1) throw std::invalid_argument("expected a one-dimensional array");
    if (b.shape[0] == 0) return arma::vec();
    return arma::vec(static_cast<double*>(b.ptr), b.shape[0], false, true);
}

py::array_t<double> matrix_output(const arma::mat& m) {
    py::array_t<double> out({static_cast<py::ssize_t>(m.n_rows),
                             static_cast<py::ssize_t>(m.n_cols)});
    auto p = out.mutable_data();
    for (arma::uword i = 0; i < m.n_rows; ++i)
        for (arma::uword j = 0; j < m.n_cols; ++j)
            p[i * m.n_cols + j] = m(i, j);
    return out;
}

py::array_t<double> vector_output(const arma::vec& v) {
    py::array_t<double> out({static_cast<py::ssize_t>(v.n_elem)});
    std::copy(v.memptr(), v.memptr() + v.n_elem, out.mutable_data());
    return out;
}

arma::mat unitize(arma::mat weight) {
    int n = weight.n_cols;
    arma::vec rs = arma::sum(weight, 1);
    for (int i = 0; i < n; ++i) if (rs.at(i) == 0) rs.at(i) = 1;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) weight.at(i, j) /= rs.at(i);
    return weight;
}

double spatial_cross_cor(arma::vec x, arma::vec y, arma::mat weight) {
    int n = weight.n_cols;
    if (x.n_elem == 0 || y.n_elem == 0) throw std::domain_error("mean() of empty vector");
    weight = unitize(weight);
    double w = arma::sum(arma::sum(weight));
    arma::vec dx = x - arma::mean(x), dy = y - arma::mean(y);
    double cv = arma::sum(arma::sum(weight % (dx * dy.t() + dy * dx.t())));
    double v = std::sqrt(arma::dot(dx, dx) * arma::dot(dy, dy));
    return (n / w) * (cv / v) * 0.5;
}

arma::mat spatial_cross_cor_matrix(const arma::mat& sig, const arma::mat& weight) {
  // Algebraically identical to ordered scalar calls, but unitization and
  // centering are invariant across pairs and are hoisted here.  This changes
  // only floating-point summation order (validated against the R oracle).
  int n = sig.n_rows;
  if (n > 0 && sig.n_cols == 0) throw std::domain_error("mean() of empty vector");
  arma::mat out(n, n);
  if (n == 0) return out;
  arma::mat w = unitize(weight);
  double total = arma::accu(w);
  double cells = sig.n_cols;
  arma::mat centered(n, sig.n_cols);
  arma::vec variance(n);
  for (int i = 0; i < n; ++i) {
    double mean = arma::mean(sig.row(i));
    centered.row(i) = sig.row(i) - mean;
    variance[i] = arma::dot(centered.row(i), centered.row(i));
  }
  arma::mat cross = centered * (w + w.t()) * centered.t();
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      out.at(i, j) = (cells / total) * (cross.at(i, j) / std::sqrt(variance[i] * variance[j])) * 0.5;
  return out;
}

arma::vec moran_test(arma::vec x, const arma::mat& weight) {
    if (x.n_elem == 0) throw std::domain_error("mean() of empty vector");
    double n = weight.n_rows;
    double ei = -1 / (n - 1);
    arma::mat w = unitize(weight);
    double W = arma::sum(arma::sum(w));
    arma::vec z = x - arma::mean(x);
    double cv = arma::sum(arma::sum(w % (z * z.t())));
    double v = arma::dot(z, z);
    double obs = (n / W) * (cv / v);
    double wsq = std::pow(W, 2), nsq = std::pow(n, 2);
    double s1 = 0.5 * arma::sum(arma::sum(arma::pow(w + w.t(), 2)));
    arma::vec rs = arma::conv_to<arma::vec>::from(arma::sum(w, 1));
    arma::vec cs = arma::conv_to<arma::vec>::from(arma::sum(w, 0));
    double s2 = arma::sum(arma::pow(rs + cs, 2));
    arma::vec z2 = z % z;
    double s3 = (arma::dot(z2, z2) / n) / std::pow(v / n, 2);
    double s4 = (nsq - 3 * n + 3) * s1 - n * s2 + 3 * wsq;
    double s5 = (nsq - n) * s1 - 2 * n * s2 + 6 * wsq;
    double ei2 = (n * s4 - s3 * s5) / ((n - 1) * (n - 2) * (n - 3) * wsq);
    arma::vec out(3);
    out[0] = obs; out[1] = ei; out[2] = std::sqrt(ei2 - std::pow(ei, 2));
    return out;
}

arma::mat get_spatial_patterns(const arma::mat& mat, const arma::mat& weight) {
    arma::mat out(mat.n_rows, 3);
    for (arma::uword i = 0; i < mat.n_rows; ++i)
        out.row(i) = moran_test(arma::conv_to<arma::vec>::from(mat.row(i)), weight).t();
    return out;
}

void check_square(const arma::mat& w) {
    if (w.n_rows != w.n_cols) throw std::invalid_argument("weight must be square");
}

}  // namespace

PYBIND11_MODULE(_native, m) {
    m.doc() = "R-free MERINGUE numerical kernels (R source: src/functions.cpp).";
    m.def("unitize_c", [](py::array_t<double, py::array::c_style | py::array::forcecast> weight) {
        auto w = as_matrix(weight); check_square(w);
        return matrix_output(unitize(w));
    }, py::arg("weight"));
    m.def("spatial_cross_cor_c", [](py::array_t<double, py::array::c_style | py::array::forcecast> x,
                                    py::array_t<double, py::array::c_style | py::array::forcecast> y,
                                    py::array_t<double, py::array::c_style | py::array::forcecast> weight) {
        auto w = as_matrix(weight); check_square(w);
        auto xv = as_vector(x); auto yv = as_vector(y);
        if (xv.n_elem != w.n_rows || yv.n_elem != w.n_rows)
            throw std::invalid_argument("incompatible native input dimensions");
        return spatial_cross_cor(xv, yv, w);
    }, py::arg("x"), py::arg("y"), py::arg("weight"));
    m.def("spatial_cross_cor_matrix_c", [](py::array_t<double, py::array::c_style | py::array::forcecast> sig,
                                           py::array_t<double, py::array::c_style | py::array::forcecast> weight,
                                           py::object progress) {
        auto mat = as_matrix(sig); auto w = as_matrix(weight); check_square(w);
        if (mat.n_cols != w.n_rows) throw std::invalid_argument("incompatible native input dimensions");
        arma::mat out;
        if (!progress.is_none()) {
            py::gil_scoped_release release;
            py::gil_scoped_acquire acquire;
            out = spatial_cross_cor_matrix(mat, w);
            py::function callback = progress.cast<py::function>();
            for (py::ssize_t i = 0; i < mat.n_rows * mat.n_rows; ++i) callback(i);
        } else {
            py::gil_scoped_release release;
            out = spatial_cross_cor_matrix(mat, w);
        }
        return matrix_output(out);
    }, py::arg("sig"), py::arg("weight"), py::arg("progress") = py::none());
    m.def("moran_test_c", [](py::array_t<double, py::array::c_style | py::array::forcecast> x,
                             py::array_t<double, py::array::c_style | py::array::forcecast> weight) {
        auto w = as_matrix(weight); check_square(w); auto xv = as_vector(x);
        if (xv.n_elem != w.n_rows) throw std::invalid_argument("incompatible native input dimensions");
        return vector_output(moran_test(xv, w));
    }, py::arg("x"), py::arg("weight"));
    m.def("get_spatial_patterns_c", [](py::array_t<double, py::array::c_style | py::array::forcecast> mat,
                                       py::array_t<double, py::array::c_style | py::array::forcecast> weight,
                                       py::object progress) {
        auto a = as_matrix(mat); auto w = as_matrix(weight); check_square(w);
        if (a.n_cols != w.n_rows) throw std::invalid_argument("incompatible native input dimensions");
        arma::mat out;
        if (!progress.is_none()) {
            py::gil_scoped_release release;
            py::gil_scoped_acquire acquire;
            out = get_spatial_patterns(a, w);
            py::function callback = progress.cast<py::function>();
            for (py::ssize_t i = 0; i < a.n_rows; ++i) callback(i);
        } else {
            py::gil_scoped_release release;
            out = get_spatial_patterns(a, w);
        }
        return matrix_output(out);
    }, py::arg("mat"), py::arg("weight"), py::arg("progress") = py::none());
    m.def("ann_nn2", &meringue_ann_nn2_py, py::arg("data"), py::arg("query"),
          py::arg("k"));
}
