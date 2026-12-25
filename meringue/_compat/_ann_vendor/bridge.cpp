// Standalone C ABI for the vendored RANN 2.6.2 / ANN 1.1.2 kd-tree.
// Mirrors RANN src/NN.cc for treetype="kd", searchtype="standard", eps=0.
// Unlike NN.cc, NumPy supplies C-contiguous row-major arrays directly and no
// R runtime or column-major conversion is needed.
#include "ann2.cpp"
#include <exception>

extern "C" int meringue_ann_nn2(
    const double* data, const double* query, int dim, int ndata, int nquery,
    int k, int* nn_index, double* distances) {
  try {
    using namespace ann2;
    ANNpointArray data_pts = annAllocPts(ndata, dim);
    for (int i = 0; i < ndata; ++i) {
      for (int j = 0; j < dim; ++j) data_pts[i][j] = data[i * dim + j];
    }
    ANNkd_tree* tree = new ANNkd_tree(data_pts, ndata, dim);
    ANNpoint pq = annAllocPt(dim);
    ANNidxArray nn_idx = new ANNidx[k];
    ANNdistArray dists = new ANNdist[k];
    for (int i = 0; i < nquery; ++i) {
      for (int j = 0; j < dim; ++j) pq[j] = query[i * dim + j];
      tree->annkSearch(pq, k, nn_idx, dists, 0.0);
      for (int j = 0; j < k; ++j) {
        distances[i * k + j] = ANN_ROOT(dists[j]);
        nn_index[i * k + j] = nn_idx[j];
      }
    }
    delete[] nn_idx;
    delete[] dists;
    annDeallocPt(pq);
    annDeallocPts(data_pts);
    delete tree;
    return 0;
  } catch (const std::exception&) {
    return 1;
  } catch (...) {
    return 2;
  }
}
