"""Transcriptional and spatially informed graph clustering.

Ported from ``R/cluster.R``.  ANN supplies the same tied neighbor graph as
RANN; python-igraph supplies shortest paths, Louvain communities, and
modularity.  Cluster labels are categorical and may differ by permutation
between igraph versions.  The upstream ``details=TRUE, verbose=FALSE`` error is
retained because ``mod`` is only defined inside the verbose branch.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from ._compat.ann import ann_nn2
from ._compat.graph import (
    community_membership,
    graph_from_adjacency,
    graph_from_knn,
    graph_modularity,
    louvain as _louvain,
)

__all__ = ["get_clusters", "get_spatially_informed_clusters"]

ClusteringMethod = Callable[[Any], Any]


def _validate_k(k: int) -> None:
    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)):
        raise ValueError("k must be an integer")
    if k < 0:
        raise ValueError("k must be nonnegative")


def _cluster(
    pcs: pd.DataFrame,
    graph: Any,
    *,
    method: ClusteringMethod,
    verbose: bool,
    details: bool,
) -> pd.Series | dict[str, Any]:
    """Apply a community method and reproduce R's factor/details behavior."""
    if verbose:
        print("calculating clustering ...")
    result = method(graph)
    membership = community_membership(result, graph.vcount())
    if method is _louvain:
        # R igraph communities are one-based; custom methods retain labels.
        membership = membership + 1
    modularity: float | None = None
    if verbose:
        # R's igraph::modularity(km) dispatches on the communities object and
        # uses its stored score (including non-default resolutions).
        stored_modularity = getattr(result, "modularity", None)
        modularity = (
            float(stored_modularity)
            if stored_modularity is not None
            else graph_modularity(graph, membership)
        )
        if modularity < 0.3:
            print("WARNING")
        print(f"graph modularity: {modularity}")
    if verbose:
        print("identifying cluster membership ...")
        levels, counts = np.unique(membership, return_counts=True)
        print(pd.Series(counts, index=levels).to_string())
        print("Name: count, dtype: int64")
    categories = np.unique(membership).tolist()
    com = pd.Series(
        pd.Categorical(membership, categories=categories, ordered=False),
        index=pcs.index.copy(),
    )
    if details:
        if modularity is None:
            raise RuntimeError("object 'mod' not found")
        return {"com": com, "mod": modularity, "g": graph}
    return com


def _nearest_neighbors(pcs: pd.DataFrame, k: int, verbose: bool) -> tuple[np.ndarray, np.ndarray]:
    """Run ANN with R's nonfinite rejection and verbatim progress messages."""
    if verbose:
        print("finding approximate nearest neighbors ...")
    return ann_nn2(pcs, k=k)


def get_clusters(
    pcs: pd.DataFrame,
    k: int,
    *,
    method: ClusteringMethod = _louvain,
    weight: bool = False,
    verbose: bool = False,
    details: bool = False,
) -> pd.Series | dict[str, Any]:
    """Cluster cells using an ANN nearest-neighbor graph in PC space.

    Parameters
    ----------
    pcs : pandas.DataFrame
        Cell-by-principal-component numeric matrix.  Row identifiers label the
        returned communities.
    k : int
        Number of ANN neighbors, including each cell itself.
    method : callable, optional
        Function accepting a python-igraph graph and returning a communities
        object or a membership sequence.  Defaults to multilevel Louvain.
    weight : bool, default: False
        Weight each input edge by ``1 / (1 + distance)``.  Otherwise edges
        enter the graph with weight one; reciprocal edges are summed.
    verbose : bool, default: False
        Print progress and compute modularity.
    details : bool, default: False
        Return ``{'com': com, 'mod': mod, 'g': g}`` instead of only ``com``.
        Upstream requires ``verbose=True`` in this mode because otherwise
        ``mod`` is undefined.

    Returns
    -------
    pandas.Series or dict
        Categorical memberships in PC row order, or the detailed dictionary.
        Labels are compared up to permutation across igraph backends.

    Raises
    ------
    RuntimeError
        If details are requested without verbose mode.
    ValueError
        If ANN rejects the input (empty, nonfinite, or ``k > n_cells``).
    """
    _validate_k(k)
    indices, distances = _nearest_neighbors(pcs, k, verbose)
    if verbose:
        print("using transcriptional distance weighting" if weight else "using equal weighting")
    if k == 0 and not weight and len(pcs):
        # R recycles a length-n weight vector into a zero-row data.frame.
        raise ValueError(f"arguments imply differing number of rows: 0, {len(pcs)}")
    graph = graph_from_knn(indices, distances, weighted=weight)
    return _cluster(pcs, graph, method=method, verbose=verbose, details=details)


def get_spatially_informed_clusters(
    pcs: pd.DataFrame,
    w: pd.DataFrame,
    k: int,
    *,
    alpha: float = 1,
    beta: float = 1,
    method: ClusteringMethod = _louvain,
    verbose: bool = False,
    details: bool = False,
) -> pd.Series | dict[str, Any]:
    """Cluster PC-space neighbors using shortest spatial-path edge weights.

    Parameters
    ----------
    pcs : pandas.DataFrame
        Cell-by-principal-component numeric matrix.
    w : pandas.DataFrame
        Named dense spatial adjacency.  As in ``igraph``'s R constructor,
        positive integer-valued entries are directed edge counts, fractional
        values below one create no edge, and no magnitude weight is retained.
        Disconnected vertices have infinite distance.
    k : int
        Number of ANN neighbors, including self.
    alpha : float, default: 1
        Pseudocount added to spatial distance in ``1 / (alpha + distance)``.
    beta : float, default: 1
        Constant added to each transformed distance.
    method : callable, optional
        Community-detection function; defaults to multilevel Louvain.
    verbose : bool, default: False
        Print progress and compute modularity.
    details : bool, default: False
        Return ``{'com': com, 'mod': mod, 'g': g}``.  As upstream, this
        requires ``verbose=True``.

    Returns
    -------
    pandas.Series or dict
        Categorical memberships in PC row order, or detailed results.  Edge
        weights use shortest-path distance with mode ``'all'``.  Spatial
        adjacency magnitudes do not weight paths.

    Raises
    ------
    RuntimeError
        If details are requested without verbose mode.
    ValueError
        For invalid ANN inputs, missing adjacency values, incompatible graph
        dimensions, or nonfinite self-edge weights rejected by igraph.
    """
    _validate_k(k)
    indices, _ = _nearest_neighbors(pcs, k, verbose)
    if k == 0:
        raise ValueError("subscript out of bounds")
    if verbose:
        print("using spatial weights ...")
    spatial_graph = graph_from_adjacency(w)
    n = len(pcs)
    distances: npt.NDArray[np.float64] = np.asarray(
        spatial_graph.distances(mode="all"), dtype=np.float64
    )
    # R addresses endpoints by W's row and column labels, not by their
    # positions in the adjacency matrix.  Resolve those labels to vertices.
    vertex_by_name: dict[str, int] = {}
    for vertex in spatial_graph.vs:
        vertex_by_name.setdefault(vertex["name"], vertex.index)
    row_labels = [str(name) for name in w.index]
    column_labels = [str(name) for name in w.columns]
    if (
        len(w) < n
        or np.any(indices < 0)
        or np.any(indices >= len(w))
        or any(name not in vertex_by_name for name in row_labels)
        or any(name not in vertex_by_name for name in column_labels)
    ):
        raise ValueError("invalid vertex names")
    source_vertices = np.asarray([vertex_by_name[name] for name in row_labels[:n]], dtype=np.int64)
    target_vertices = np.asarray([vertex_by_name[name] for name in column_labels], dtype=np.int64)
    neighbor_vertices = target_vertices[indices]
    pair_distances = distances[source_vertices[:, None], neighbor_vertices]
    # R explicitly returns zero for i == j before looking up the labels.
    pair_distances[indices == np.arange(n)[:, None]] = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        edge_weights = 1.0 / (alpha + pair_distances) + beta
    if verbose:
        print(f"calculating weights with alpha:{alpha} and beta:{beta}")
    graph = graph_from_knn(
        indices, pair_distances.astype(np.float64), weighted=False, edge_weights=edge_weights
    )
    return _cluster(pcs, graph, method=method, verbose=verbose, details=details)
