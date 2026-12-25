"""RANN-compatible nearest-neighbor search backed by the built native module.

The vendored C++ tree under ``_ann_vendor`` is RANN 2.6.2's unmodified ANN
1.1.2 standard kd-tree implementation.  It is compiled with the package's
pybind11 extension, so installed wheels need neither a C++ compiler nor a
runtime shared-library cache.  A native mutex serializes searches because
ANN's kd-search implementation uses static traversal globals.

A bare :class:`scipy.spatial.cKDTree` is deliberately not used: its kd-tree
split, traversal, and equal-distance ordering differ from ANN, which changes
both tied neighbor sets and upstream clustering graphs.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from .. import _native

__all__ = ["ann_nn2"]


def _coerce_points(points: npt.ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional numeric matrix")
    array = np.ascontiguousarray(array)
    if not np.isfinite(array).all():
        raise ValueError("NA/NaN/Inf in foreign function call")
    return array


def ann_nn2(
    data: npt.ArrayLike,
    query: npt.ArrayLike | None = None,
    k: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ANN neighbor indices and distances with RANN's exact tie order.

    Parameters
    ----------
    data : array_like, shape (n_data, n_dimensions)
        Points searched by the standard ANN kd-tree.
    query : array_like, shape (n_query, n_dimensions), optional
        Query points.  Defaults to ``data``, matching ``RANN::nn2``.
    k : int, default: 10
        Number of neighbors, including self when ``query is data``.

    Returns
    -------
    indices : numpy.ndarray, shape (n_query, k)
        Zero-based row indices into ``data``.
    distances : numpy.ndarray, shape (n_query, k)
        Euclidean distances, sorted in nondecreasing order.

    Raises
    ------
    ValueError
        If dimensions differ, a point array is empty, or coordinates are
        nonfinite.  A request for more neighbors than data points also raises.

    Notes
    -----
    This intentionally mirrors only the arguments used by MERINGUE: kd-tree,
    standard search, and zero approximation error.  R's scalar-drop and
    matrix-column-dropping quirks belong to the public wrappers, not this
    array-level adapter.
    """
    data_array = _coerce_points(data, "data")
    if query is None:
        query_array = data_array
    else:
        query_array = _coerce_points(query, "query")
    if data_array.shape[1] != query_array.shape[1]:
        raise ValueError("Query and data tables must have same dimensions")
    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)):
        raise ValueError("k must be an integer")
    if k > data_array.shape[0]:
        raise ValueError("Cannot find more nearest neighbours than there are points")
    if k < 0:
        raise ValueError("k must be nonnegative")
    if data_array.shape[0] == 0:
        raise ValueError("no points in data!")
    if query_array.shape[0] == 0:
        raise ValueError("no points in query!")
    if k == 0:
        return (
            np.empty((query_array.shape[0], 0), dtype=np.int32),
            np.empty((query_array.shape[0], 0), dtype=np.float64),
        )
    return _native.ann_nn2(data_array, query_array, int(k))
