"""Spatial nearest-neighbor adjacency, ported from ``R/nearestNeighbor.R``.

All public results are dense, named :class:`pandas.DataFrame` adjacency
matrices.  ANN's kd-tree traversal is delegated to :mod:`._compat.ann` so tied
and duplicate coordinates retain RANN 2.6.2 neighbor ordering.  R's scalar-drop,
matrix-column-drop, directed background, and one-layer quirks are preserved
rather than silently repaired.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from ._compat.ann import ann_nn2

__all__ = [
    "get_knn",
    "get_mnn",
    "get_bnn",
    "get_cross_layer_neighbors",
    "get_inter_cell_type_weight",
]


def _position_array(pos: pd.DataFrame) -> np.ndarray:
    """Return a finite C-order numeric position matrix."""
    try:
        array = np.asarray(pos, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("positions must be numeric") from exc
    if array.ndim != 2:
        raise ValueError("positions must be a matrix")
    if not np.isfinite(array).all():
        raise ValueError("NA/NaN/Inf in foreign function call")
    return np.ascontiguousarray(array)


def _rann_points(pos: pd.DataFrame, names: Sequence[Any]) -> np.ndarray:
    """Subset positions with R's one-row vector-drop behavior.

    R's ``pos[names, ]`` returns a vector for one row and two dimensions.  ANN
    then interprets that vector's coordinates as one-dimensional points.  This
    is observable for singleton groups, so it must not be normalized away.
    """
    try:
        selected = pos.loc[list(names)]
    except KeyError as exc:
        raise KeyError("subscript out of bounds") from exc
    # RANN only receives selected rows; nonfinite coordinates elsewhere in
    # ``pos`` must not affect these searches.
    selected_array = _position_array(selected)
    if len(names) == 1:
        return np.ascontiguousarray(selected_array.ravel())
    return np.ascontiguousarray(selected_array)


def _rann_search(
    data: pd.DataFrame,
    data_names: Sequence[Any],
    query: pd.DataFrame,
    query_names: Sequence[Any],
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run ANN after reproducing RANN's scalar-dimension interpretation."""
    data_array = _rann_points(data, data_names)
    query_array = _rann_points(query, query_names)
    data_dim = 1 if data_array.ndim == 1 else data_array.shape[1]
    query_dim = 1 if query_array.ndim == 1 else query_array.shape[1]
    if data_dim != query_dim:
        raise ValueError("Query and data tables must have same dimensions")
    if data_array.ndim == 1:
        data_array = data_array.reshape(-1, 1)
    if query_array.ndim == 1:
        query_array = query_array.reshape(-1, 1)
    return ann_nn2(data_array, query_array, k=k)


def _r_points_xy(
    pos: pd.DataFrame, names: Sequence[Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Return coordinates with R ``points`` singleton-row dimension drop."""
    selected = np.asarray(pos.loc[list(names)], dtype=float)
    if len(names) == 1:
        # xy.coords() of a one-row data frame uses its first two columns as
        # scalar x/y, not the row index and a raveled coordinate vector.
        return selected[0, 0], selected[0, 1]
    return selected[:, 0], selected[:, 1]


def _empty_adjacency(pos: pd.DataFrame) -> pd.DataFrame:
    """Create an integer zero adjacency in full position order."""
    return pd.DataFrame(
        np.zeros((len(pos), len(pos)), dtype=np.int64),
        index=pos.index.copy(),
        columns=pos.index.copy(),
    )


def _validate_k(k: int) -> None:
    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)):
        raise ValueError("k must be an integer")
    if k < 0:
        raise ValueError("k must be nonnegative")


def get_knn(pos: pd.DataFrame, k: int) -> pd.DataFrame:
    """Find k directed spatial neighbors per cell, excluding the first ANN hit.

    Parameters
    ----------
    pos : pandas.DataFrame
        Cell-by-coordinate matrix with unique cell identifiers as its index.
    k : int
        Number of neighbors after dropping ANN's first column.  ANN searches
        for ``k + 1`` points.  Zero returns an all-zero matrix; one raises the
        upstream matrix-subscript error.

    Returns
    -------
    pandas.DataFrame
        Integer adjacency in ``pos`` row/column order.  A value of one marks a
        directed neighbor relationship; all other entries are zero.

    Raises
    ------
    ValueError
        For nonfinite positions, invalid ``k``, more than ``n_cells`` searched
        points, or the upstream ``k=1`` dimension error.
    """
    _validate_k(k)
    _position_array(pos)
    indices, _ = ann_nn2(pos, k=k + 1)
    if k == 0:
        return _empty_adjacency(pos)
    if k == 1:
        # R drops a one-column matrix to a vector before subscripting it.
        raise ValueError("incorrect number of dimensions")
    indices = indices[:, 1:]
    adjacency = np.zeros((len(pos), len(pos)), dtype=np.int64)
    adjacency[np.repeat(np.arange(len(pos)), k), indices.ravel()] = 1
    return pd.DataFrame(adjacency, index=pos.index.copy(), columns=pos.index.copy())


def get_mnn(
    ct_a: Sequence[Any], ct_b: Sequence[Any], pos: pd.DataFrame, k: int
) -> pd.DataFrame:
    """Find mutual spatial nearest neighbors between two cell groups.

    Parameters
    ----------
    ct_a : sequence of cell identifiers
        First group, in the order used for R's mutual-neighbor loop.
    ct_b : sequence of cell identifiers
        Second group.  Unequal group sizes and arbitrary interleaving in
        ``pos`` are supported.
    pos : pandas.DataFrame
        Cell-by-coordinate matrix.
    k : int
        Neighbors requested in each direction.  Unlike ``get_knn``, ``k=1``
        works for multi-cell groups.

    Returns
    -------
    pandas.DataFrame
        Symmetric integer adjacency in full ``pos`` order, with both
        directions assigned for every mutual pair.

    Raises
    ------
    ValueError
        If ANN cannot search the groups, coordinates are nonfinite, a
        singleton group triggers R's scalar-dimension mismatch, or ``pos``
        contains cells outside the selected union and R's final reorder fails.
    """
    _validate_k(k)
    a_names = list(ct_a)
    b_names = list(ct_b)
    if len(a_names) == len(b_names) == 1 and pos.shape[1] > 1:
        # R's dropped vectors create d query rows, but the named matrix is
        # constructed with one row per group member and fails on dimnames.
        raise ValueError("length of 'dimnames' [1] not equal to array extent")
    # knn_b[i] contains indices into A for B cell i; knn_a is the reverse.
    knn_b, _ = _rann_search(pos, a_names, pos, b_names, k)
    knn_a, _ = _rann_search(pos, b_names, pos, a_names, k)
    union_names = a_names + b_names
    adjacency = np.zeros((len(union_names), len(union_names)), dtype=np.int64)
    locations = {name: i for i, name in enumerate(union_names)}
    for i, a_name in enumerate(a_names):
        a_location = locations[a_name]
        for b_index in knn_a[i]:
            if i in knn_b[b_index]:
                b_location = locations[b_names[int(b_index)]]
                adjacency[a_location, b_location] = 1
                adjacency[b_location, a_location] = 1
    # R builds adjacency over only the selected union, then reorders by all
    # of ``pos``.  Extra/unmatched positions make that final subscript fail;
    # they are not silently expanded with NA rows/columns.
    if len(pos) != len(union_names) or set(pos.index) != set(union_names):
        raise ValueError("subscript out of bounds")
    result = pd.DataFrame(adjacency, index=union_names, columns=union_names).loc[
        pos.index, pos.index
    ]
    result.index = pos.index.copy()
    result.columns = pos.index.copy()
    return result


def get_bnn(
    cct: Sequence[Any], nct: Sequence[Any], pos: pd.DataFrame, k: int
) -> pd.DataFrame:
    """Find k background neighbors for each cell of interest.

    Parameters
    ----------
    cct : sequence of cell identifiers
        Cells of interest; these are the query points.
    nct : sequence of cell identifiers
        Background cells; these construct the ANN tree.
    pos : pandas.DataFrame
        Cell-by-coordinate matrix.
    k : int
        Number of background neighbors.  ``k=1`` is supported.

    Returns
    -------
    pandas.DataFrame
        Directed integer adjacency in full ``pos`` order.  Only rows for
        cells of interest can contain ones.
    """
    _validate_k(k)
    c_names = list(cct)
    n_names = list(nct)
    indices, _ = _rann_search(pos, n_names, pos, c_names, k)
    adjacency = np.zeros((len(pos), len(pos)), dtype=np.int64)
    locations = {name: i for i, name in enumerate(pos.index)}
    for i, c_name in enumerate(c_names):
        adjacency[
            locations[c_name], [locations[n_names[int(j)]] for j in indices[i]]
        ] = 1
    return pd.DataFrame(adjacency, index=pos.index.copy(), columns=pos.index.copy())


def get_cross_layer_neighbors(
    layers: Sequence[pd.DataFrame], k: int = 3
) -> pd.DataFrame:
    """Find mutual neighbors between each consecutive pair of layers.

    Parameters
    ----------
    layers : sequence of pandas.DataFrame
        Position matrices.  Their row identifiers are concatenated in list
        order; only consecutive layers are compared.
    k : int, default: 3
        Neighbors requested for each consecutive pair.

    Returns
    -------
    pandas.DataFrame
        Integer adjacency over concatenated layer identifiers.  Empty layers
        contribute no edges, matching R's ``NA`` assignment quirk.

    Raises
    ------
    ValueError
        If fewer than two layers are supplied, reproducing R's invalid
        ``1:(length(layers)-1)`` sequence.
    """
    _validate_k(k)
    if len(layers) < 2:
        raise ValueError("subscript out of bounds")
    n_columns = layers[0].shape[1]
    if any(layer.shape[1] != n_columns for layer in layers[1:]):
        raise ValueError("numbers of columns of arguments do not match")
    identifiers: list[Any] = []
    for layer in layers:
        identifiers.extend(layer.index)
    result = pd.DataFrame(
        np.zeros((len(identifiers), len(identifiers)), dtype=np.int64),
        index=identifiers,
        columns=identifiers,
    )
    offset = 0
    for layer_a, layer_b in zip(layers[:-1], layers[1:], strict=True):
        if len(layer_a) and len(layer_b):
            # R's rbind combines coordinates by position and uses the first
            # layer's column names; pandas.concat would instead align labels.
            combined = pd.DataFrame(
                np.concatenate(
                    [layer_a.to_numpy(), layer_b.to_numpy()], axis=0
                ),
                index=layer_a.index.append(layer_b.index),
                columns=layer_a.columns,
            )
            mutual = get_mnn(layer_a.index, layer_b.index, combined, k)
            rows = list(range(offset, offset + len(layer_a)))
            cols = list(range(offset + len(layer_a), offset + len(layer_a) + len(layer_b)))
            block = rows + cols
            values = mutual.to_numpy()
            for i, row in enumerate(block):
                for j, col in enumerate(block):
                    result.iat[row, col] = values[i, j]
        offset += len(layer_a)
    return result


def get_inter_cell_type_weight(
    cct: Sequence[Any],
    nct: Sequence[Any],
    weight: pd.DataFrame,
    pos: pd.DataFrame | None = None,
    plot: bool = False,
    **plot_kwargs: Any,
) -> pd.DataFrame:
    """Subset adjacency to two groups and remove within-group relationships.

    Parameters
    ----------
    cct : sequence of cell identifiers
        First cell group, placed first in the result.
    nct : sequence of cell identifiers
        Second cell group, placed after ``cct``.
    weight : pandas.DataFrame
        Named dense adjacency matrix.  Missing names raise an indexing error;
        missing values in cross-group entries are retained.
    pos : pandas.DataFrame, optional
        Positions used only by the plot branch.
    plot : bool, default: False
        Draw the filtered network with :func:`meringue.plotting.plot_network`,
        then overlay green first-group and blue second-group points.
    **plot_kwargs : Any
        Additional keyword arguments forwarded to ``plot_network``.

    Returns
    -------
    pandas.DataFrame
        Adjacency indexed and columned by ``cct`` followed by ``nct``.  Both
        diagonal within-group blocks are set to zero, including NA entries.
    """
    names = list(cct) + list(nct)
    try:
        row_locations = [weight.index.get_loc(name) for name in names]
        col_locations = [weight.columns.get_loc(name) for name in names]
    except KeyError as exc:
        raise KeyError("subscript out of bounds") from exc
    if any(not isinstance(i, (int, np.integer)) for i in row_locations + col_locations):
        raise KeyError("subscript out of bounds")
    values = weight.iloc[row_locations, col_locations].to_numpy(copy=True)
    n_locations = np.arange(len(cct), len(names), dtype=int)
    values[np.ix_(n_locations, n_locations)] = 0
    a_locations = np.arange(len(cct), dtype=int)
    values[np.ix_(a_locations, a_locations)] = 0
    filtered = pd.DataFrame(
        values,
        index=pd.Index(names, name=weight.index.name),
        columns=pd.Index(names, name=weight.columns.name),
    )
    if plot:
        if pos is None:
            raise ValueError("positions are required when plot=True")
        # Lazy import keeps numerical neighbor use independent of Matplotlib.
        from .plotting import plot_network

        ax = plot_network(pos, filtered, **plot_kwargs)
        n_x, n_y = _r_points_xy(pos, nct)
        ax.scatter(
            n_x,
            n_y,
            color="blue",
            marker="o",
        )
        c_x, c_y = _r_points_xy(pos, cct)
        ax.scatter(
            c_x,
            c_y,
            color="green",
            marker="o",
        )
    return filtered
